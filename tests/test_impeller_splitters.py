"""Exact shortened blade families with inherited camber and rebuilt noses."""

from copy import deepcopy
from pathlib import Path

import numpy as np
from numpy.testing import assert_allclose, assert_array_equal
import pytest
from scipy.integrate import quad

from turbodash.geometry.impeller import build_impeller, load_config, normalize_config
from turbodash.geometry.impeller.config import config_fingerprint
from turbodash.geometry.impeller.output import blade_surface


@pytest.fixture(scope="module")
def base():
    config = load_config(
        Path(__file__).parents[1]
        / "development/impeller/examples/reversible_impeller_zero_rake.yaml"
    )
    config["numerics"].update(
        streamwise_points=41, spanwise_points=5, integration_points=501
    )
    return config


def enabled(base, *, fraction=0.7, angle="turning", thickness="impeller"):
    config = deepcopy(base)
    config["construction"].update(splitters=True, splitter_length_fraction=fraction)
    for section in config["sections"]:
        section["camberline"]["family"] = angle
        section["thickness"]["family"] = thickness
    return config


def test_disabled_splitters_preserve_existing_identity_and_main_geometry(base):
    source = deepcopy(base)
    result = build_impeller(base)
    assert result.splitter is None
    assert base == source
    assert normalize_config(base) == base
    assert "splitter_length_fraction" not in result.config["construction"]
    assert result.fingerprint == config_fingerprint(source)
    explicit = deepcopy(base)
    explicit["construction"]["splitter_length_fraction"] = 0.4
    changed = build_impeller(explicit)
    assert changed.splitter is None
    assert_array_equal(result.plus, changed.plus)
    assert_array_equal(result.minus, changed.minus)


def test_enabling_uses_default_fraction_and_preserves_source(base):
    config = deepcopy(base)
    config["construction"]["splitters"] = True
    source = deepcopy(config)
    result = build_impeller(config)
    assert config == source
    assert result.config["construction"]["splitter_length_fraction"] == 0.7
    assert result.diagnostics["splitters"] is True
    assert result.splitter.blade_count == result.blade_count


@pytest.mark.parametrize("value", [0, -0.1, 1.01, True, None, float("nan")])
def test_fraction_domain_excludes_zero_length_and_nonfinite_values(base, value):
    with pytest.raises(ValueError, match="splitter_length_fraction"):
        normalize_config(enabled(base, fraction=value))


@pytest.mark.parametrize("span", [0.0, 0.23, 0.57, 1.0])
def test_fraction_is_actual_meridional_arclength_at_each_span(base, span):
    geometry = build_impeller(enabled(base, fraction=0.63))
    original = geometry.mapping.section(span)
    shortened = geometry.splitter.mapping.section(span)
    # Independent geometric quadrature, rather than comparing stored lengths.
    original_length = quad(
        lambda u: np.linalg.norm(original.derivative(u)), 0, 1, epsabs=1e-10
    )[0]
    shortened_length = quad(
        lambda u: np.linalg.norm(shortened.derivative(u)), 0, 1, epsabs=1e-10
    )[0]
    assert_allclose(shortened_length / original_length, 0.63, rtol=3e-6)
    assert_allclose(shortened.point(1), original.point(1), atol=1e-15)
    assert_allclose(shortened.physical_distance(0), 0, atol=1e-12)
    assert_allclose(shortened.physical_distance(1), shortened.length_m, atol=1e-12)
    assert_allclose(shortened.from_prime(0), shortened.point(0), atol=1e-15)
    assert_allclose(
        shortened.from_prime(shortened.prime_length), original.point(1), atol=1e-15
    )


@pytest.mark.parametrize("angle", ["turning", "cubic_bezier", "quartic_bezier"])
@pytest.mark.parametrize("thickness", ["denton", "naca", "impeller"])
def test_all_laws_keep_downstream_camber_half_pitch_and_regenerate_leading_edge(
    base, angle, thickness
):
    geometry = build_impeller(enabled(base, angle=angle, thickness=thickness))
    u = np.linspace(0, 1, 33)
    splitter = geometry.splitter.sample_section(0.37, u)
    original = geometry.sample_section(
        0.37,
        (splitter.mapping.main_prime_start + splitter.prime)
        / geometry.mapping.section(0.37).prime_length,
    )
    assert_allclose(splitter.beta, original.beta, atol=1e-14)
    assert_allclose(
        splitter.theta, original.theta + np.pi / geometry.blade_count, atol=1e-14
    )
    assert_allclose(splitter.camber[:, 2], original.camber[:, 2], atol=2e-7)
    assert_allclose(
        np.linalg.norm(splitter.camber[:, :2], axis=1), original.radius, atol=2e-7
    )
    assert_allclose(splitter.plus[0], splitter.minus[0], atol=1e-15)
    assert splitter.target_thickness_m[0] == 0
    assert original.target_thickness_m[0] > 0
    if thickness != "denton":
        assert_allclose(
            splitter.plus_chart[-1, 0], splitter.mapping.prime_length, atol=1e-15
        )
        assert_allclose(
            splitter.minus_chart[-1, 0], splitter.mapping.prime_length, atol=1e-15
        )
    mesh = blade_surface(geometry.splitter)
    assert mesh.validate(closed=True, positive_volume=True)["closed"]


@pytest.mark.parametrize("mode", ["free", "trailing_edge"])
def test_splitter_trailing_edge_retains_main_rake_and_reference(base, mode):
    config = enabled(base)
    config["rake"].update(mode=mode, angle_deg=12 if mode == "trailing_edge" else 0)
    geometry = build_impeller(config)
    phase = np.pi / geometry.blade_count
    for span in (0, 0.19, 0.76, 1):
        main, splitter = geometry.section(span), geometry.splitter.section(span)
        assert_allclose(splitter.theta[-1], main.theta[-1] + phase, atol=1e-15)


def test_full_length_splitter_is_rotated_main_blade(base):
    geometry = build_impeller(enabled(base, fraction=1))
    phase = np.pi / geometry.blade_count
    rotation = np.array(
        [
            [np.cos(phase), -np.sin(phase), 0],
            [np.sin(phase), np.cos(phase), 0],
            [0, 0, 1],
        ]
    )
    assert_allclose(geometry.splitter.plus, geometry.plus @ rotation.T, atol=1e-14)
    assert_allclose(geometry.splitter.minus, geometry.minus @ rotation.T, atol=1e-14)


@pytest.mark.parametrize("specification", ["dimensional", "normalized"])
def test_splitter_thickness_units_use_own_meridional_length(base, specification):
    config = enabled(base, fraction=0.6)
    for section in config["sections"]:
        section["thickness"] = dict(
            family="impeller",
            specification=specification,
            maximum_thickness_location=0.4,
            **(
                {
                    "maximum_thickness_m": 0.004,
                    "leading_edge_radius_m": 0.0002,
                    "trailing_edge_thickness_m": 0.0008,
                }
                if specification == "dimensional"
                else {
                    "maximum_thickness_ratio": 0.04,
                    "leading_edge_radius_ratio": 0.002,
                    "trailing_edge_thickness_ratio": 0.008,
                }
            ),
        )
    geometry = build_impeller(config)
    for span in (0, 0.47, 1):
        grid = np.array([0, 0.4, 1])
        main = geometry.sample_section(span, grid)
        splitter = geometry.splitter.sample_section(span, grid)
        scale = 1 if specification == "dimensional" else 0.6
        assert_allclose(
            splitter.target_thickness_m[1],
            scale * main.target_thickness_m[1],
            rtol=1e-12,
        )


def test_mixed_span_families_support_splitter_sampling(base):
    config = enabled(base)
    config["sections"][0]["camberline"]["family"] = "quartic_bezier"
    config["sections"][-1]["thickness"]["family"] = "naca"
    geometry = build_impeller(config)
    for span in (0, 0.3, 0.81, 1):
        section = geometry.splitter.sample_section(span, np.linspace(0, 1, 71))
        assert np.isfinite(section.plus).all()
        assert np.isfinite(section.minus).all()
        assert_allclose(
            section.theta[-1],
            geometry.section(span).theta[-1] + np.pi / geometry.blade_count,
            atol=1e-14,
        )


def test_splitter_snapshot_rejects_mutation_and_new_designs_are_independent(base):
    first = build_impeller(enabled(base))
    second = build_impeller(enabled(base))
    first.splitter.mapping.section(0.3).parent._endpoints[0, 0] += 0.01
    assert not np.array_equal(
        first.splitter.mapping.section(0.3).parent._endpoints,
        second.splitter.mapping.section(0.3).parent._endpoints,
    )
    first.config["construction"]["splitter_length_fraction"] = 0.2
    with pytest.raises(ValueError, match="changed after evaluation"):
        first.splitter.section(0.3)
