"""Physical thickness families, constant-conformal cuts and closed blade topology."""

from copy import deepcopy
from pathlib import Path

import numpy as np
from numpy.testing import assert_allclose, assert_array_equal
import pytest

from turbodash.geometry.impeller import build_impeller, load_config, normalize_config
from turbodash.geometry.impeller.config import _section_thickness, config_fingerprint
from turbodash.geometry.impeller.geometry import _build_section, thickness_context
from turbodash.geometry.impeller.output import blade_surface, row_surface
from turbodash.geometry.blade_parametrization.geometry import denton_thickness
from turbodash.geometry.blade_parametrization.edges import square_trailing_edge
from turbodash.geometry.blade_parametrization.thickness_models import full_thickness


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


def case(base, family):
    config = deepcopy(base)
    for section in config["sections"]:
        section["thickness"]["family"] = family
    return config


def test_omitted_denton_family_keeps_identity_and_exact_existing_shape(base):
    original = deepcopy(base)
    first, explicit = build_impeller(base), build_impeller(case(base, "denton"))
    assert base == original and normalize_config(base) == base
    assert "family" not in first.config["sections"][0]["thickness"]
    assert config_fingerprint(first.config) == config_fingerprint(original)
    assert_array_equal(first.plus, explicit.plus)
    assert_array_equal(first.minus, explicit.minus)
    for section in first.sections:
        legacy = (
            section.mapping.length_m
            * denton_thickness(
                section.u,
                _section_thickness(section.parameters, section.mapping.length_m),
            )[1]
        )
        assert_array_equal(section.target_thickness_m, legacy)


@pytest.mark.parametrize("family", ["naca"])
def test_minimal_new_laws_do_not_require_inactive_denton_inputs(base, family):
    config = deepcopy(base)
    for section in config["sections"]:
        section["thickness"] = {"family": family, "maximum_thickness_m": 0.004}
    original = deepcopy(config)
    geometry = build_impeller(config)
    assert config == original
    normalized = geometry.config["sections"][0]["thickness"]
    assert "leading_edge_fraction" not in normalized
    assert "leading_edge_thickness_m" not in normalized
    assert np.isfinite(geometry.plus).all()
    assert normalized["leading_edge_radius_m"] == 0.0002


@pytest.mark.parametrize("family", ["naca"])
def test_cut_is_constant_conformal_and_normal_measurement_stays_independent(
    base, family
):
    geometry = build_impeller(case(base, family))
    for section in geometry.sections:
        assert section.plus_chart[-1, 0] == section.mapping.prime_length
        assert section.minus_chart[-1, 0] == section.mapping.prime_length
        assert section.plus_chart[-1, 1] != section.minus_chart[-1, 1]
        assert_array_equal(section.plus_chart[0], section.minus_chart[0])
        normal_te = full_thickness(
            1.0,
            section.parameters["thickness"],
            **thickness_context(section.mapping, section.parameters)
        )
        expected_face = abs(normal_te / np.cos(section.beta[-1]))
        assert section.diagnostics["trailing_edge_cut_width_m"] == pytest.approx(
            expected_face, rel=0.004
        )
        assert section.diagnostics["maximum_relative_thickness_error"] < 0.001
        assert "source normal-offset" in section.diagnostics["thickness_measurement"]
        assert np.isclose(
            section.diagnostics["trailing_edge_cut_chord_m"],
            np.linalg.norm(section.plus[-1] - section.minus[-1]),
        )
    assert geometry.diagnostics["warnings"] == []


@pytest.mark.parametrize("family", ["naca"])
def test_cut_geometry_is_independent_of_output_sampling_and_preserves_leading_samples(
    base, family
):
    geometry = build_impeller(case(base, family))
    control = geometry._section_interpolator(0.0)
    endpoints = []
    for count in (31, 83, 181):
        stations = np.unique(np.r_[np.linspace(0, 1, count), 1e-9, 1e-8, 0.1])
        section = _build_section(
            geometry.mapping, control, stations, 501, rake=geometry.rake_control
        )
        endpoints.append([section.plus_chart[-1], section.minus_chart[-1]])
        leading = stations <= 0.1
        assert_array_equal(
            section.side_source_u[:, leading],
            np.broadcast_to(stations[leading], (2, np.count_nonzero(leading))),
        )
    assert_allclose(
        endpoints,
        np.broadcast_to(endpoints[0], np.shape(endpoints)),
        rtol=0,
        atol=2e-12,
    )


def test_naca_leading_radius_uses_actual_local_camber_metric(base):
    config = case(base, "naca")
    for section in config["sections"]:
        section["thickness"]["leading_edge_radius_m"] = 0.0003
    geometry = build_impeller(config)
    control = geometry._section_interpolator(0.0)
    stations = np.array([0, 1e-9, 1e-8, 0.1, 0.3, 1.0])
    section = _build_section(
        geometry.mapping, control, stations, 501, rake=geometry.rake_control
    )
    context = thickness_context(section.mapping, control)
    radius = section.radius[0]
    assert context["leading_metric_m"] == pytest.approx(
        radius * section.mapping.prime_length / np.cos(section.beta[0])
    )
    chart = section.plus_chart[1] - section.plus_chart[0]
    tangent = np.array([np.cos(section.beta[0]), np.sin(section.beta[0])])
    normal = np.array([-tangent[1], tangent[0]])
    x, y = radius * chart @ tangent, radius * chart @ normal
    assert y * y / (2 * x) == pytest.approx(0.0003, rel=0.003)


@pytest.mark.parametrize("family", ["naca"])
def test_finite_edge_blade_and_row_are_closed_and_nondegenerate(base, family):
    geometry = build_impeller(case(base, family))
    mesh, regions = blade_surface(geometry, cap_samples=4, return_regions=True)
    quality = mesh.validate(closed=True, positive_volume=True)
    assert (
        quality["boundary_edges"]
        == quality["nonmanifold_edges"]
        == quality["orientation_conflicts"]
        == quality["degenerate_triangles"]
        == 0
    )
    assert len(regions) == len(mesh.faces)
    assert set(regions) == {0, 1, 2, 3}
    repeated = row_surface(geometry, blade=mesh)
    assert repeated.signed_volume == pytest.approx(
        geometry.blade_count * mesh.signed_volume
    )
    assert repeated.quality()["closed"]


def test_zero_trailing_width_at_one_span_welds_without_degenerate_triangles(base):
    config = case(base, "naca")
    config["sections"][0]["thickness"]["trailing_edge_thickness_m"] = 0.0
    geometry = build_impeller(config)
    mesh = blade_surface(geometry, cap_samples=4)
    assert mesh.validate(closed=True, positive_volume=True)["degenerate_triangles"] == 0


def test_square_cut_helper_preserves_source_and_uses_its_actual_end_tangent():
    def source(sign, x):
        return np.column_stack(
            (x + sign * 0.1 * x * x, sign * (0.2 * x + 0.04 * x * x))
        )

    stations = np.array([0, 0.1, 0.3, 0.5, 0.8, 1.0])
    charts, parameters, treatment = square_trailing_edge(source, stations, 1.0)
    assert_allclose(charts[:, -1, 0], 1, atol=0, rtol=0)
    assert_array_equal(parameters[:, :3], np.broadcast_to(stations[:3], (2, 3)))
    assert treatment == ["trimmed source side", "side tangent continuation"]
    expected_parameter = 1 + 0.1 / 0.8
    assert parameters[1, -1] == pytest.approx(expected_parameter, abs=2e-10)
    assert charts[1, -1, 1] == pytest.approx(
        -0.24 - 0.28 * (expected_parameter - 1), abs=2e-10
    )


@pytest.mark.parametrize("family", ["naca"])
def test_permissive_live_preview_accepts_signed_or_overshooting_thickness(base, family):
    from turbodash.apps.app_impeller import model, viewer

    config = case(base, family)
    for section in config["sections"]:
        if family == "naca":
            section["thickness"]["maximum_thickness_m"] = -0.006
        else:
            section["thickness"].update(
                leading_edge_radius_m=0.02, trailing_edge_thickness_m=-0.003
            )
    result = model.evaluate(config, 21)
    assert result["valid"], result.get("error")
    assert result["viewer"]["fingerprint"] == result["fingerprint"]
    geometry = model.validate_config(config)
    data = viewer.payload(geometry)
    assert np.isfinite(data["blade"]["vertices"]).all()
    assert geometry.diagnostics["warnings"] == []


@pytest.mark.parametrize(
    "wall,angle,thickness",
    [
        ("quintic_bezier", "quartic_bezier", "naca"),
        ("cubic_bezier", "quartic_bezier", "naca"),
    ],
)
def test_cross_family_build_preserves_angle_endpoints_and_closed_cut(
    base, wall, angle, thickness
):
    config = case(base, thickness)
    config["meridional_family"] = wall
    for section in config["sections"]:
        section["camberline"]["family"] = angle
        if angle == "cubic_bezier":
            section["camberline"].update(
                inlet_slope_deg=12,
                outlet_slope_deg=-8,
                inlet_tangent_fraction=0.23,
                outlet_tangent_fraction=0.31,
            )
    geometry = build_impeller(config)
    mesh = blade_surface(geometry, cap_samples=3)
    assert mesh.validate(closed=True, positive_volume=True)["boundary_edges"] == 0
    for section in geometry.sections:
        endpoints = np.deg2rad(
            [
                section.parameters["camberline"]["inlet_metal_angle_deg"],
                section.parameters["camberline"]["outlet_metal_angle_deg"],
            ]
        )
        assert_allclose(section.beta[[0, -1]], endpoints, atol=1e-14)
        assert (
            section.plus_chart[-1, 0]
            == section.minus_chart[-1, 0]
            == section.mapping.prime_length
        )
    assert geometry.diagnostics["rake"]["max_abs_rake_error_deg"] < 1e-9


def test_independent_thickness_controls_interpolate_through_an_intermediate_span(base):
    config = case(base, "naca")
    config["sections"][0]["thickness"].update(
        maximum_thickness_m=0.004,
        maximum_thickness_location=0.25,
        leading_edge_radius_m=0.00015,
        trailing_edge_thickness_m=0.0006,
    )
    config["sections"][-1]["thickness"].update(
        maximum_thickness_m=0.008,
        maximum_thickness_location=0.45,
        leading_edge_radius_m=0.00045,
        trailing_edge_thickness_m=0.0012,
    )
    middle = deepcopy(config["sections"][0])
    middle["v"] = 0.4
    middle["thickness"].update(
        maximum_thickness_m=0.007,
        maximum_thickness_location=0.35,
        leading_edge_radius_m=0.00025,
        trailing_edge_thickness_m=0.0009,
    )
    config["sections"].insert(1, middle)
    geometry = build_impeller(config)
    for eta in [0.2, 0.4, 0.7]:
        section = geometry.section(eta)
        for name in [
            "maximum_thickness_m",
            "maximum_thickness_location",
            "leading_edge_radius_m",
            "trailing_edge_thickness_m",
        ]:
            expected = np.interp(
                eta,
                [0, 0.4, 1],
                [control["thickness"][name] for control in config["sections"]],
            )
            assert section.parameters["thickness"][name] == pytest.approx(expected)
        assert np.isfinite(section.plus).all()
        assert section.plus_chart[-1, 0] == section.minus_chart[-1, 0]


@pytest.mark.parametrize("family", ["naca"])
def test_printable_buried_root_retains_finite_edge_family(base, family):
    from turbodash.geometry.impeller.printing import _root_extension

    geometry = build_impeller(case(base, family))
    mesh = _root_extension(geometry, 0.0003)
    assert mesh.validate(closed=True, positive_volume=True)["degenerate_triangles"] == 0


def test_cad_adapter_does_not_treat_a_zero_width_new_te_as_denton_rounding(base):
    from turbodash.geometry.impeller.meshing import _profile

    config = case(base, "naca")
    for control in config["sections"]:
        control["thickness"]["trailing_edge_thickness_m"] = 0.0
    geometry = build_impeller(config)
    section = geometry.sections[0]
    radius = 100.0
    profile = _profile(section, radius, 2 * np.pi * radius / geometry.blade_count)
    assert len(profile["boundary_splines"]) == 2
    tangent = profile["boundary_splines"][0].derivative()(1.0)
    expected = -radius * np.diff(section.plus_chart[-2:, ::-1], axis=0)[0]
    assert (
        abs(
            np.dot(tangent, expected)
            / (np.linalg.norm(tangent) * np.linalg.norm(expected))
        )
        > 0.999
    )


def test_removed_simple_selection_is_canonicalized_to_naca(base):
    migrated = normalize_config(case(base, "impeller"))
    assert all(s["thickness"]["family"] == "naca" for s in migrated["sections"])
    expected = normalize_config(case(base, "naca"))
    assert migrated == expected
    assert_array_equal(build_impeller(migrated).plus, build_impeller(expected).plus)
