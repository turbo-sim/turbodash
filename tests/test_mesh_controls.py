"""Resolution-family and confined-passage checks for experimental controls."""

import math

import numpy as np
import pytest

from turbodash.meshing.controls import (
    curvature_limited_growth, geometric_profile, resolve_controls,
)


def circle_passage(radius=1.0, clearance=10.0):
    angle = np.linspace(0, 2 * np.pi, 1001)
    points = radius * np.column_stack((np.cos(angle), np.sin(angle)))
    blade = {"blade_curve": {"x": points[:, 0], "y": points[:, 1]},
             "trailing_edge": {"x": [], "y": []}}
    extent = radius + clearance
    curves = {"periodic_left": np.array([[-extent, -extent], [-extent, extent]]),
              "periodic_right": np.array([[extent, -extent], [extent, extent]]),
              "inlet": np.array([[-extent, extent], [extent, extent]]),
              "outlet": np.array([[-extent, -extent], [extent, -extent]])}
    return blade, curves


def test_layer_sequence_reaches_exact_target_without_an_extra_layer():
    profile = geometric_profile(.01, 1.2, target_last_height=.01 * 1.2**4)
    assert profile["layers"] == 5
    assert profile["target_reached"]
    assert profile["last_height"] == pytest.approx(.01 * 1.2**4)
    assert profile["stack_thickness"] == pytest.approx(sum(.01 * 1.2**i for i in range(5)))


def test_thickness_allowance_shortens_stack_without_altering_first_height():
    profile = geometric_profile(.01, 1.2, target_last_height=.1, maximum_thickness=.024)
    assert profile["layers"] == 2
    assert profile["stack_thickness"] == pytest.approx(.022)
    assert profile["first_height"] == .01
    assert not profile["target_reached"]
    below_first = geometric_profile(.01, 1.2, target_last_height=.1, maximum_thickness=.001)
    assert below_first["layers"] == 1
    assert below_first["first_height_exceeds_allowance"]


def test_first_height_does_not_set_tangential_resolution():
    blade, curves = circle_passage()
    original = resolve_controls(blade, curves, target_size=.4, first_height=.001, curvature_elements=0)
    finer_normal = resolve_controls(blade, curves, target_size=.4, first_height=.0001, curvature_elements=0)
    assert original["numerics"]["blade_size"] == finer_normal["numerics"]["blade_size"]
    assert finer_normal["diagnostics"]["nominal_profile"]["layers"] > original["diagnostics"]["nominal_profile"]["layers"]
    assert finer_normal["diagnostics"]["first_layer_aspect_ratio_estimate"]["median"] == pytest.approx(
        10 * original["diagnostics"]["first_layer_aspect_ratio_estimate"]["median"])


def test_unconfined_14_refinement_family_scales_all_resolved_sizes():
    blade, curves = circle_passage()
    coarse = resolve_controls(blade, curves, target_size=.4, first_height=.001, curvature_elements=0)
    fine = resolve_controls(blade, curves, target_size=.4 / 1.4, first_height=.001 / 1.4, curvature_elements=0)
    for key in ("blade_size", "domain_size"):
        assert coarse["numerics"][key] / fine["numerics"][key] == pytest.approx(1.4)
    a, b = coarse["diagnostics"]["nominal_profile"], fine["diagnostics"]["nominal_profile"]
    assert a["layers"] == b["layers"]
    assert a["stack_thickness"] / b["stack_thickness"] == pytest.approx(1.4)
    assert a["last_height"] / b["last_height"] == pytest.approx(1.4)


def test_passage_clearance_caps_thickness_and_exposes_unmatched_outer_spacing():
    blade, curves = circle_passage(clearance=.1)
    resolved = resolve_controls(blade, curves, target_size=.4, first_height=.001, curvature_elements=0)
    info = resolved["diagnostics"]
    profile = info["nominal_profile"]
    assert info["sampled_minimum_passage_clearance"] == pytest.approx(.1)
    assert profile["stack_thickness"] <= .045
    assert not profile["target_reached"]
    assert info["last_layer_aspect_ratio_estimate"]["median"] > 1


def test_curvature_refines_circle_and_scales_automatically_with_overall_resolution():
    blade, curves = circle_passage()
    resolved = resolve_controls(blade, curves, target_size=1, first_height=.001, curvature_elements=100)
    assert resolved["diagnostics"]["tangential_spacing_estimate"]["median"] == pytest.approx(2 * np.pi / 100, rel=1e-6)
    coarse = resolve_controls(blade, curves, target_size=.4, first_height=.001)
    fine = resolve_controls(blade, curves, target_size=.4 / 1.4, first_height=.001)
    assert fine["numerics"]["curvature_elements"] == math.ceil(50 * 2 / (8 * (.4 / 1.4)))
    assert fine["numerics"]["curvature_elements"] > coarse["numerics"]["curvature_elements"]


@pytest.mark.parametrize("key,value", [("target_size", 0), ("first_height", float("nan")),
    ("growth_ratio", 1), ("target_size", True), ("surface_size_factor", 2),
    ("clearance_fraction", 0), ("curvature_elements", 2.5)])
def test_invalid_numerical_inputs_fail_without_invoking_gmsh(key, value):
    blade, curves = circle_passage()
    inputs = {"target_size": .4, "first_height": .001, key: value}
    with pytest.raises(ValueError):
        resolve_controls(blade, curves, **inputs)


def test_intersecting_sampled_geometry_is_not_a_new_editing_gate():
    blade = {"blade_curve": {"x": [-1, 1, -1, 1, -1], "y": [-1, 1, 1, -1, -1]}}
    _, curves = circle_passage(clearance=10)
    resolved = resolve_controls(blade, curves, target_size=.4, first_height=.001)
    assert resolved["numerics"]["inflation_layers"]["first_height"] == .001


def test_convex_front_metric_matches_circular_offset_and_removes_tiny_wall_bias():
    pytest.importorskip("gmsh")
    from turbodash.meshing.kernel.meshing.mesh_2d import (
        core_mesh_size, inflation_front_spacing,
    )
    radius, thickness, angle = .075, 1.3, .2
    wall_spacing = radius * angle
    front_spacing = inflation_front_spacing(wall_spacing, 1 / radius, thickness)
    assert front_spacing == pytest.approx((radius + thickness) * angle)
    # A convex-cap fan expands tiny wall edges substantially. Core sizing
    # must account for those expanded edges rather than refine back to the
    # wall's tiny tangential scale outside a large final inflation cell.
    profile = {"enabled": True, "last_height": .23, "stack_thickness": thickness}
    wall_core = core_mesh_size(thickness, wall_spacing, profile, 2)
    front_core = core_mesh_size(thickness, front_spacing, profile, 2)
    assert front_core > 3 * wall_core
    assert front_core <= 1.2 * profile["last_height"]
    np.testing.assert_allclose(inflation_front_spacing([.1, .2], [0, -2], thickness), [.1, .2])


def test_resolver_uses_front_metric_and_cushion_keeps_complete_layer_count():
    pytest.importorskip("gmsh")
    from turbodash.meshing.kernel.meshing.mesh_2d import calculate_inflation_profile
    blade, curves = circle_passage()
    resolved = resolve_controls(blade, curves, target_size=.4, first_height=.001, curvature_elements=0)
    assert resolved["numerics"]["core_transition_basis"] == "inflation_front"
    assert resolved["diagnostics"]["thickness_cushion"] > 0
    computed = calculate_inflation_profile(resolved["numerics"]["inflation_layers"])
    assert computed["layers"] == resolved["diagnostics"]["nominal_profile"]["layers"]


def test_cad_front_metric_is_independent_of_closed_contour_orientation():
    gmsh = pytest.importorskip("gmsh")
    from turbodash.meshing.kernel.meshing.mesh_2d import configure_core_transition

    measured = []
    for orientation in (1, -1):
        gmsh.initialize(["front_metric_test", "-v", "0"], readConfigFiles=False)
        try:
            gmsh.model.add("circle")
            radius = .075
            center = gmsh.model.occ.addPoint(0, 0, 0)
            points = [gmsh.model.occ.addPoint(radius * np.cos(t), radius * np.sin(t), 0, .015)
                      for t in orientation * np.arange(4) * np.pi / 2]
            curves = [gmsh.model.occ.addCircleArc(points[i], center, points[(i + 1) % 4])
                      for i in range(4)]
            gmsh.model.occ.synchronize()
            gmsh.model.mesh.generate(1)
            profile = {"enabled": True, "stack_thickness": 1.3, "last_height": .23}
            values = configure_core_transition(curves, {
                "blade_size": .015, "domain_size": 2, "curvature_elements": 30,
                "recombine": True, "core_transition_basis": "inflation_front",
            }, profile, use_mesh=True)
            ratio = values["nominal_front_spacing_min_mm"] / values["tangential_spacing_min_mm"]
            assert ratio == pytest.approx(1 + 1.3 / radius, rel=1e-6)
            measured.append(values["core_start_size_min_mm"])
        finally:
            gmsh.finalize()
    assert measured[0] == pytest.approx(measured[1], rel=1e-6)


def test_curvature_growth_cap_limits_rounded_fan_without_exceeding_requested_growth():
    turning = 2 * np.pi / 140
    effective = curvature_limited_growth(1.2, 140, 8)
    assert effective == pytest.approx(1 / (1 - 1.5 * turning))
    assert (effective - 1) / (effective * turning) == pytest.approx(1.5)
    assert curvature_limited_growth(1.04, 140, 8) == 1.04
    assert curvature_limited_growth(1.2, 30, 8) == 1.2


def test_growth_is_preserved_for_thin_offsets_or_disabled_curvature():
    assert curvature_limited_growth(1.2, 140, .99) == 1.2
    assert curvature_limited_growth(1.2, 0, 100) == 1.2
    assert curvature_limited_growth(1.001, 1_000_000, 100) == 1.001
    assert curvature_limited_growth(1.2, 1_000_000, 100) == 1.01


def test_cap_changes_layer_distribution_while_preserving_first_height_size_and_extent():
    radius = .075
    angle = np.linspace(np.pi / 2, -np.pi / 2, 201)
    right = np.column_stack((2 + radius * np.cos(angle), radius * np.sin(angle)))
    left = np.column_stack((-2 - radius * np.cos(angle), -radius * np.sin(angle)))
    top = np.column_stack((np.linspace(-2, 2, 201), np.full(201, radius)))
    bottom = np.column_stack((np.linspace(2, -2, 201), np.full(201, -radius)))
    points = np.vstack((top, right[1:], bottom[1:], left[1:]))
    blade = {"blade_curve": {"x": points[:, 0], "y": points[:, 1]},
             "trailing_edge": {"x": [], "y": []}}
    _, curves = circle_passage(clearance=20)
    inputs = dict(target_size=.4, first_height=.001, growth_ratio=1.2, curvature_elements=100)
    original_extent = resolve_controls(blade, curves, **inputs, outer_normal_aspect_limit=100)
    capped = resolve_controls(blade, curves, **inputs)
    a = original_extent["numerics"]
    b = capped["numerics"]
    assert a["domain_size"] == b["domain_size"] == .4
    assert a["blade_size"] == b["blade_size"] == .1
    assert a["inflation_layers"]["first_height"] == b["inflation_layers"]["first_height"] == .001
    assert a["inflation_layers"]["thickness"] == b["inflation_layers"]["thickness"]
    assert b["inflation_layers"]["growth_ratio"] < a["inflation_layers"]["growth_ratio"] == 1.2
    info = capped["diagnostics"]
    assert info["requested_growth_ratio"] == 1.2
    assert info["effective_growth_ratio"] == b["inflation_layers"]["growth_ratio"]
    assert info["growth_cap"]["active"]
    assert info["nominal_profile"]["layers"] > info["extent_profile_before_growth_cap"]["layers"]
    assert info["nominal_profile"]["last_height"] < info["extent_profile_before_growth_cap"]["last_height"]
    assert b["core_quality_optimization"]
