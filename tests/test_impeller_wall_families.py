"""Exact Python wall families share one physical-coordinate mapping protocol."""

from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest
from scipy.interpolate import BSpline

from turbodash.geometry.impeller import (
    build_impeller,
    clear_geometry_cache,
    geometry_cache_info,
    load_config,
    normalize_config,
)
from turbodash.geometry.impeller.config import config_fingerprint
from turbodash.geometry.impeller.meridional import (
    CubicWallCurve,
    EllipseWallCurve,
    QuinticWallCurve,
    MeanlineDimensions,
    MeridionalChannel,
    WallCurve,
    WallShape,
    apply_displacements,
)


@pytest.fixture(scope="module")
def config():
    result = load_config(
        Path(__file__).parents[1]
        / "development/impeller/examples/reversible_impeller_zero_rake.yaml"
    )
    result["numerics"].update(
        streamwise_points=61, spanwise_points=5, integration_points=501
    )
    return result


def test_legacy_family_is_implicit_and_unchanged(config):
    canonical = normalize_config(config)
    assert "meridional_family" not in canonical
    dimensions = MeanlineDimensions(**canonical["dimensions"])
    implicit = MeridionalChannel(dimensions)
    explicit = MeridionalChannel(dimensions, family="smooth_bezier")
    u = np.linspace(0, 1, 101)
    np.testing.assert_array_equal(implicit.hub.point(u), explicit.hub.point(u))
    np.testing.assert_array_equal(implicit.shroud.point(u), explicit.shroud.point(u))
    assert normalize_config(canonical) == canonical


@pytest.mark.parametrize("family", ["unknown", None, 1, {}])
def test_unknown_wall_family_is_rejected_as_an_input_error(config, family):
    with pytest.raises(ValueError, match="meridional_family"):
        normalize_config(dict(config, meridional_family=family))


def test_quarter_ellipse_uses_only_meanline_endpoints_and_station_directions():
    start, end = np.array([0.0, 0.1]), np.array([0.2, 0.4])
    shape = WallShape(37, 145, 1.7, 0.1, 0.8)
    wall = EllipseWallCurve(start, end, shape)
    u = np.linspace(0, 1, 101)
    angle = 0.5 * np.pi * u
    expected = np.column_stack((0.2 * np.sin(angle), 0.4 - 0.3 * np.cos(angle)))
    np.testing.assert_allclose(wall.point(u), expected, atol=2e-16)
    np.testing.assert_array_equal(wall.point(0), start)
    np.testing.assert_array_equal(wall.point(1), end)
    other = EllipseWallCurve(start, end, WallShape(-50, 120, 0.05, 2.0, -2))
    np.testing.assert_array_equal(wall.point(u), other.point(u))


def test_equal_semiaxes_produce_an_exact_circle():
    wall = EllipseWallCurve([0, 0.1], [0.2, 0.3])
    radii = np.linalg.norm(wall.point(np.linspace(0, 1, 251)) - [0, 0.3], axis=1)
    np.testing.assert_allclose(radii, 0.2, rtol=0, atol=9e-17)


def test_inclined_ellipse_matches_station_tangent_lines_and_exact_rational_export():
    wall = EllipseWallCurve(
        [0.01, 0.1], [0.2, 0.4], inlet_angle_deg=15, outlet_angle_deg=70
    )
    for u, angle in ((0, 15), (1, 70)):
        tangent = wall.derivative(u)
        direction = np.array([np.cos(np.deg2rad(angle)), np.sin(np.deg2rad(angle))])
        assert np.linalg.det(np.stack([tangent, direction])) == pytest.approx(
            0, abs=1e-15
        )
    spec = wall.as_nurbs()
    assert spec["degree"] == 2
    np.testing.assert_array_equal(spec["weights"], [1, np.sqrt(0.5), 1])
    homogeneous = np.column_stack(
        (spec["control_points"] * spec["weights"][:, None], spec["weights"])
    )
    evaluated = BSpline(spec["knots"], homogeneous, spec["degree"])(
        np.linspace(0, 1, 251)
    )
    points = evaluated[:, :2] / evaluated[:, 2, None]
    axes = np.column_stack((wall._axis0, wall._axis1))
    coordinates = np.linalg.solve(axes, (points - wall.start).T).T
    angle = np.arctan2(coordinates[:, 0], 1 - coordinates[:, 1])
    np.testing.assert_allclose(wall.point(2 * angle / np.pi), points, atol=3e-16)
    with pytest.raises(TypeError, match="rational weights"):
        wall.as_bspline()


def test_parallel_station_directions_use_endpoint_preserving_ellipse_fallback():
    wall = EllipseWallCurve(
        [0, 0.1], [0.2, 0.4], inlet_angle_deg=30, outlet_angle_deg=30
    )
    assert wall.tangent_fallback
    expected = EllipseWallCurve([0, 0.1], [0.2, 0.4])
    np.testing.assert_allclose(
        wall.point(np.linspace(0, 1, 51)),
        expected.point(np.linspace(0, 1, 51)),
        atol=2e-16,
    )


@pytest.mark.parametrize("curve_type", [WallCurve, CubicWallCurve, QuinticWallCurve])
def test_angle_changes_preserve_independent_tangent_proportion_inputs(curve_type):
    shape = WallShape(0, 90, 0.65, 0.7, 0.02)
    original = curve_type([0, 0.1], [0.2, 0.4], shape)
    rotated = curve_type(
        [0, 0.1], [0.2, 0.4], replace(shape, inlet_angle_deg=23, outlet_angle_deg=79)
    )
    assert (
        rotated.shape.inlet_tangent_fraction
        == original.shape.inlet_tangent_fraction
        == 0.65
    )
    assert (
        rotated.shape.outlet_tangent_fraction
        == original.shape.outlet_tangent_fraction
        == 0.7
    )
    assert not np.array_equal(original.point(0.3), rotated.point(0.3))


def test_cubic_has_four_points_and_exact_specified_tangent_reaches():
    shape = WallShape(12, 78, 0.4, 0.6, 0.8)
    wall = CubicWallCurve([0, 0.1], [0.2, 0.4], shape)
    spec = wall.as_nurbs()
    assert spec["degree"] == 3 and spec["control_points"].shape == (4, 2)
    np.testing.assert_array_equal(spec["weights"], np.ones(4))
    for u, fraction, angle in ((0, 0.4, 12), (1, 0.6, 78)):
        direction = np.array([np.cos(np.deg2rad(angle)), np.sin(np.deg2rad(angle))])
        expected = 3 * fraction * np.dot(wall.end - wall.start, direction) * direction
        np.testing.assert_allclose(wall.derivative(u), expected, atol=3e-16)
    no_bow = CubicWallCurve(wall.start, wall.end, replace(shape, bow=0))
    np.testing.assert_array_equal(
        wall.point(np.linspace(0, 1, 101)), no_bow.point(np.linspace(0, 1, 101))
    )
    np.testing.assert_allclose(wall.as_bspline()(0.3), wall.point(0.3), atol=2e-16)



def test_quintic_has_six_exact_coefficients_and_zero_endpoint_curvature():
    shape = WallShape(
        inlet_angle_deg=12,
        outlet_angle_deg=78,
        inlet_tangent_length_m=0.04,
        outlet_tangent_length_m=0.06,
        bow=0.8,
    )
    wall = QuinticWallCurve([0, 0.1], [0.2, 0.4], shape)
    spec = wall.as_nurbs()
    assert spec["degree"] == 5 and spec["control_points"].shape == (6, 2)
    np.testing.assert_array_equal(spec["weights"], np.ones(6))
    controls = spec["control_points"]
    np.testing.assert_allclose(controls[2], 2 * controls[1] - controls[0])
    np.testing.assert_allclose(controls[3], 2 * controls[4] - controls[5])
    for u, length, angle in ((0, 0.04, 12), (1, 0.06, 78)):
        direction = np.array([np.cos(np.deg2rad(angle)), np.sin(np.deg2rad(angle))])
        np.testing.assert_allclose(wall.derivative(u), 5 * length * direction)
        np.testing.assert_allclose(wall.derivative(u, order=2), 0, atol=3e-15)
        assert wall.curvature(u) == pytest.approx(0, abs=2e-13)
    no_bow = QuinticWallCurve(wall.start, wall.end, replace(shape, bow=0))
    u = np.linspace(0, 1, 101)
    np.testing.assert_array_equal(wall.point(u), no_bow.point(u))
    spline = wall.as_bspline()
    for order in (0, 1, 2):
        expected = wall.point(u) if order == 0 else wall.derivative(u, order=order)
        np.testing.assert_allclose(spline(u, nu=order), expected, atol=4e-15)


def test_quintic_and_bow_baseline_match_at_equal_endpoint_derivatives():
    shape = WallShape(
        inlet_tangent_length_m=0.04,
        outlet_tangent_length_m=0.06,
        bow=0,
    )
    quintic = QuinticWallCurve([0, 0.1], [0.2, 0.4], shape)
    elevated = WallCurve(
        quintic.start,
        quintic.end,
        replace(
            shape,
            inlet_tangent_length_m=5 / 6 * shape.inlet_tangent_length_m,
            outlet_tangent_length_m=5 / 6 * shape.outlet_tangent_length_m,
        ),
    )
    u = np.linspace(0, 1, 101)
    np.testing.assert_allclose(quintic.point(u), elevated.point(u), atol=2e-16)
    np.testing.assert_allclose(quintic.derivative(u), elevated.derivative(u), atol=5e-16)


@pytest.mark.parametrize("family", ["ellipse", "cubic_bezier", "quintic_bezier", "smooth_bezier"])
def test_all_families_sample_without_building_arclength(family, monkeypatch):
    channel = MeridionalChannel(MeanlineDimensions.from_ratios(), family=family)

    def forbidden(*args, **kwargs):
        raise AssertionError("Raw preview must not prepare physical arclength")

    monkeypatch.setattr(WallCurve, "_build_arclength_map", forbidden)
    for wall in (channel.hub, channel.shroud):
        assert not wall._arclength_ready
        assert np.isfinite(wall.point(np.linspace(0, 1, 121))).all()
        assert np.isfinite(wall.derivative([0, 0.3, 1])).all()
        assert np.isfinite(wall.as_nurbs()["control_points"]).all()
        assert not wall._arclength_ready


def test_inactive_legacy_offsets_are_kept_but_only_smooth_family_applies_them():
    dimensions = MeanlineDimensions.from_ratios()
    offsets = {"hub": {3: [0.1, -0.1]}}
    u = np.linspace(0, 1, 101)
    for family in ("ellipse", "cubic_bezier", "quintic_bezier"):
        baseline = MeridionalChannel(dimensions, family=family)
        stored = MeridionalChannel(
            dimensions, family=family, control_point_displacements=offsets
        )
        assert stored.control_point_displacements == offsets
        np.testing.assert_array_equal(stored.hub.point(u), baseline.hub.point(u))
    baseline = MeridionalChannel(dimensions)
    changed = MeridionalChannel(dimensions, control_point_displacements=offsets)
    assert not np.array_equal(changed.hub.point(u), baseline.hub.point(u))


def test_family_identity_and_prepared_cache_include_curve_selection(config):
    clear_geometry_cache()
    results = {}
    fingerprints = set()
    for family in ("ellipse", "cubic_bezier", "quintic_bezier", "smooth_bezier"):
        candidate = normalize_config(dict(config, meridional_family=family))
        result = build_impeller(candidate)
        assert result.channel.family == family
        assert np.isfinite(result.plus).all()
        assert result.config["meridional_family"] == family
        results[family] = result
        fingerprints.add(config_fingerprint(candidate))
    assert len(fingerprints) == 4
    assert geometry_cache_info().misses == 4
    for family, result in results.items():
        repeated = build_impeller(dict(config, meridional_family=family))
        np.testing.assert_array_equal(repeated.plus, result.plus)
    assert geometry_cache_info().hits == 4
    assert not np.allclose(results["ellipse"].plus, results["cubic_bezier"].plus)
    assert not np.allclose(results["cubic_bezier"].plus, results["smooth_bezier"].plus)


@pytest.mark.parametrize("curve_type", [EllipseWallCurve, CubicWallCurve, QuinticWallCurve])
def test_standalone_free_point_edit_reports_unsupported_family(curve_type):
    wall = curve_type([0, 0.1], [0.2, 0.4])
    assert apply_displacements(wall, {}) is wall
    with pytest.raises(ValueError, match="supported only for smooth_bezier"):
        apply_displacements(wall, {3: [0.01, -0.01]})
