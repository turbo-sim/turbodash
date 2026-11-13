"""Rounded NACA bodies, cap continuity, and authoritative section geometry."""

from copy import deepcopy
from pathlib import Path

import numpy as np
from numpy.testing import assert_allclose, assert_array_equal
import pytest

from turbodash.geometry.blade_parametrization.naca import modified_naca_coefficients
from turbodash.geometry.blade_parametrization.thickness_models import (
    FAMILIES,
    full_thickness,
    rounded_edge_data,
    rounded_cap_samples,
    thickness_curve,
    sampling_grid,
    thickness_distribution,
    trailing_edge_is_rounded,
)
from turbodash.geometry.impeller import build_impeller, load_config, normalize_config
from turbodash.geometry.impeller.geometry import thickness_context


@pytest.fixture
def parameters():
    return dict(
        family="naca",
        leading_edge_radius_m=0.0002,
        maximum_thickness_m=0.006,
        maximum_thickness_location=0.35,
        trailing_edge_thickness_m=0.001,
        trailing_edge_wedge_angle_deg=8.0,
        trailing_edge_shape="rounded",
    )


@pytest.fixture
def config(parameters):
    result = load_config(
        Path(__file__).parents[1]
        / "development/impeller/examples/reversible_impeller_zero_rake.yaml"
    )
    result["blade_count"] = 4
    result["numerics"].update(
        streamwise_points=41, spanwise_points=5, integration_points=501
    )
    for control in result["sections"]:
        control["thickness"] = deepcopy(parameters)
    return result


def test_only_two_laws_remain_and_omitted_naca_shape_is_exact_cut_off(parameters):
    assert set(FAMILIES) == {"naca", "denton"}
    p = parameters | {"trailing_edge_shape": "cut_off"}
    omitted = {key: value for key, value in p.items() if key != "trailing_edge_shape"}
    x = np.linspace(0, 1, 501)
    assert_array_equal(full_thickness(x, p, 0.2), full_thickness(x, omitted, 0.2))
    assert full_thickness(1, omitted, 0.2) == p["trailing_edge_thickness_m"]
    assert not trailing_edge_is_rounded(omitted)


def test_rounded_naca_preserves_radius_peak_and_exact_junction_width(parameters):
    length, leading, trailing = 0.2, 0.24, 0.3
    cap = rounded_edge_data(parameters, length, leading, trailing)
    j = cap["junction_location"]
    assert j == 1
    assert cap["cap_fraction"] > 0
    body, full = thickness_distribution(
        [0, parameters["maximum_thickness_location"], j],
        parameters,
        length,
        leading,
        trailing,
    )
    assert_array_equal(full, [0, 0.006, 0.001])
    assert_array_equal(body, full)
    x = 1e-16
    h = full_thickness(x, parameters, length, leading, trailing) / 2
    assert h**2 / (2 * leading * x) == pytest.approx(
        parameters["leading_edge_radius_m"], rel=2e-6
    )


def test_cap_and_body_share_the_prescribed_junction_tangent(parameters):
    cap = rounded_edge_data(parameters, 0.2, 0.24, 0.3)
    j, delta, slope = (
        cap["junction_location"],
        cap["cap_fraction"],
        cap["junction_slope_m"],
    )
    coeff = modified_naca_coefficients(
        0.35, 0.006, 0.001, np.sqrt(2 * 0.0002 * 0.24), slope, trailing_location=j
    )
    a, b, c, d, e = coeff
    assert a / (
        2 * np.sqrt(j)
    ) + b + 2 * c * j + 3 * d * j**2 + 4 * e * j**3 == pytest.approx(
        slope, abs=2e-16
    )
    step = 1e-7
    f = lambda x: 0.5 * full_thickness(x, parameters, 0.2, 0.24, 0.3)
    assert (f(j) - f(j - step)) / step == pytest.approx(slope, rel=2e-4, abs=2e-7)
    cap_points = rounded_cap_samples(
        parameters, 0.2, 0.24, 0.3, progress=np.array([0, 1e-6, 1])
    )
    ds, dh = np.diff(cap_points[:2], axis=0)[0]
    assert dh / ds == pytest.approx(slope / 0.3, rel=2e-5)
    alpha = np.deg2rad(parameters["trailing_edge_wedge_angle_deg"] / 2)
    radius = 0.0005 / np.cos(alpha)
    points = rounded_cap_samples(parameters, 0.2, 0.24, 0.3, count=101)
    assert_allclose(
        (points[:, 0] + radius * np.sin(alpha)) ** 2 + points[:, 1] ** 2,
        radius**2,
        rtol=2e-15,
        atol=1e-22,
    )


def test_rounded_grid_resolves_the_actual_metric_specific_cap(parameters):
    context = dict(length_m=0.2, leading_metric_m=0.24, trailing_metric_m=0.3)
    cap = rounded_edge_data(parameters, **context)
    grid = sampling_grid(parameters, 21, **context)
    assert cap["junction_location"] in grid
    assert_array_equal(grid[[0, -1]], [0, 1])
    assert np.all(np.diff(grid) > 0)
    curve = thickness_curve(parameters, 101, **context)
    assert np.count_nonzero(curve[:, 0] > 1) >= 39
    assert curve[-1, 0] == pytest.approx(1 + cap["cap_fraction"])
    assert curve[-1, 1] == 0


def test_normalized_rounding_scales_on_its_own_meridional_length(parameters):
    p = parameters | dict(
        specification="normalized",
        leading_edge_radius_ratio=0.001,
        maximum_thickness_ratio=0.03,
        trailing_edge_thickness_ratio=0.005,
    )
    x = sampling_grid(
        p, 101, length_m=0.2, leading_metric_m=0.24, trailing_metric_m=0.3
    )
    assert_allclose(
        full_thickness(x, p, 0.4, 0.48, 0.6),
        2 * full_thickness(x, p, 0.2, 0.24, 0.3),
        rtol=0,
        atol=2e-17,
    )
    assert (
        rounded_edge_data(p, 0.2, 0.24, 0.3)["junction_location"]
        == rounded_edge_data(p, 0.4, 0.48, 0.6)["junction_location"]
    )


@pytest.mark.parametrize(
    "trailing,wedge", [(0, 0), (-0.003, 8), (0.1, 140), (100, -120)]
)
def test_signed_oversized_and_folded_caps_remain_evaluable(parameters, trailing, wedge):
    p = parameters | dict(
        trailing_edge_thickness_m=trailing, trailing_edge_wedge_angle_deg=wedge
    )
    cap = rounded_edge_data(p, 0.2, 0.24, 0.3)
    x = sampling_grid(
        p, 101, length_m=0.2, leading_metric_m=0.24, trailing_metric_m=0.3
    )
    values = full_thickness(x, p, 0.2, 0.24, 0.3)
    assert np.isfinite(values).all()
    assert values[-1] == trailing
    assert full_thickness(cap["junction_location"], p, 0.2, 0.24, 0.3) == trailing
    arc = rounded_cap_samples(p, 0.2, 0.24, 0.3)
    assert np.isfinite(arc).all()
    assert arc[-1, 1] == 0


@pytest.mark.parametrize("wedge", [0, 8])
def test_sections_and_splitters_append_original_circular_arc_in_conformal_chart(
    config,
    wedge,
):
    for control in config["sections"]:
        control["thickness"]["trailing_edge_wedge_angle_deg"] = wedge
    config["construction"].update(splitters=True, splitter_length_fraction=0.55)
    geometry = build_impeller(config)
    for family in (geometry, geometry.splitter):
        for span in (0, 0.37, 1):
            section = family.section(span)
            assert_array_equal(section.plus[-1], section.minus[-1])
            body_end = np.flatnonzero(section.sample_u == 1)[0]
            origin = np.array([section.mapping.prime_length, section.theta[body_end]])
            angle = section.beta[body_end]
            tangent = np.array([np.cos(angle), np.sin(angle)])
            end_radius = section.mapping.from_prime(section.mapping.prime_length)[1]
            alpha = np.deg2rad(wedge / 2)
            radius = 0.0005 / (end_radius * np.cos(alpha))
            center = origin - radius * np.sin(alpha) * tangent
            for side in (section.plus_chart, section.minus_chart):
                assert_allclose(
                    np.linalg.norm(side[body_end:] - center, axis=1),
                    radius,
                    rtol=2e-12,
                    atol=2e-16,
                )
            assert_allclose(
                section.plus_chart[-1], center + radius * tangent, atol=2e-16
            )
            assert section.plus_chart[-1, 0] > section.mapping.prime_length
            assert section.sample_u[-1] == 2
            assert section.u[-1] == section.prime[-1] / section.mapping.prime_length
            assert section.u[-1] != section.sample_u[-1]
            assert section.target_thickness_m[-1] == 0
            assert section.diagnostics["trailing_edge"] == "rounded_cap"
            cap = rounded_edge_data(
                section.parameters["thickness"],
                **thickness_context(section.mapping, section.parameters)
            )
            assert section.diagnostics["rounded_trailing_edge"] == cap


def test_zero_width_rounding_keeps_numerically_closed_sharp_tip(config):
    from turbodash.geometry.impeller.output import blade_surface

    for control in config["sections"]:
        control["thickness"]["trailing_edge_thickness_m"] = 0.0
    geometry = build_impeller(config)
    assert geometry.u[-1] == 1
    assert_array_equal(geometry.plus[:, -1], geometry.minus[:, -1])
    assert blade_surface(geometry).quality()["closed"]


def test_independent_hub_shroud_edge_shapes_blend_evaluated_distributions(config):
    config["sections"][-1]["thickness"]["trailing_edge_shape"] = "cut_off"
    geometry = build_impeller(config)
    assert geometry._section_interpolator.mixed["thickness"]
    assert trailing_edge_is_rounded(geometry.sections[0].parameters["thickness"])
    assert not trailing_edge_is_rounded(geometry.sections[-1].parameters["thickness"])
    section = geometry.section(0.4)
    p = section.parameters["thickness"]
    context = thickness_context(section.mapping, section.parameters)
    x = np.array([0, 0.2, 0.7, 0.999, 1])
    expected = sum(
        item["weight"] * full_thickness(x, item["parameters"], **context)
        for item in p["_blend"]
    )
    assert_allclose(full_thickness(x, p, **context), expected, rtol=0, atol=1e-17)
    assert full_thickness(1, p, **context) > 0
    assert np.isfinite(section.plus).all()


def test_trailing_shape_enum_is_validated_without_changing_omitted_configs(config):
    for control in config["sections"]:
        control["thickness"].pop("trailing_edge_shape")
    normalized = normalize_config(config)
    assert "trailing_edge_shape" not in normalized["sections"][0]["thickness"]
    config["sections"][0]["thickness"]["trailing_edge_shape"] = "invalid"
    with pytest.raises(ValueError, match="trailing_edge_shape"):
        normalize_config(config)


def test_physical_camber_metric_is_a_magnitude_for_folded_angle_directions(config):
    geometry = build_impeller(config)
    section = geometry.sections[0]
    control = deepcopy(section.parameters)
    control["camberline"].update(inlet_metal_angle_deg=120, outlet_metal_angle_deg=-135)
    context = thickness_context(section.mapping, control)
    radii = section.mapping.from_prime([0, section.mapping.prime_length])[:, 1]
    expected = (
        section.mapping.prime_length * radii / np.abs(np.cos(np.deg2rad([120, -135])))
    )
    assert_allclose(
        [context["leading_metric_m"], context["trailing_metric_m"]], expected
    )
    assert context["leading_metric_m"] > 0
    assert context["trailing_metric_m"] > 0
