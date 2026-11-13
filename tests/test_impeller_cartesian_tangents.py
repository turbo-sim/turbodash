"""Cartesian tangent lengths are independent endpoint-to-control-point distances."""

from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

from turbodash.geometry.impeller import load_config, normalize_config
from turbodash.geometry.impeller.config import config_fingerprint
from turbodash.geometry.impeller.meridional import (
    CubicWallCurve, QuinticWallCurve, WallCurve, WallShape,
)


@pytest.mark.parametrize("curve_type", [CubicWallCurve, QuinticWallCurve, WallCurve])
@pytest.mark.parametrize("angles", [(0.0, 90.0), (21.0, 132.0), (-150.0, 201.0)])
def test_explicit_lengths_are_actual_adjacent_control_point_distances(
    curve_type, angles
):
    shape = WallShape(
        inlet_angle_deg=angles[0],
        outlet_angle_deg=angles[1],
        inlet_tangent_length_m=0.04321,
        outlet_tangent_length_m=0.06789,
        bow=0.0123,
    )
    wall = curve_type([0.03, 0.1], [0.25, 0.42], shape)
    points = wall.as_nurbs()["control_points"]
    vectors = np.array([points[1] - points[0], points[-1] - points[-2]])
    np.testing.assert_allclose(
        np.linalg.norm(vectors, axis=1), [0.04321, 0.06789], atol=7e-17
    )
    directions = np.column_stack(
        (np.cos(np.radians(angles)), np.sin(np.radians(angles)))
    )
    np.testing.assert_allclose(
        vectors, np.array([0.04321, 0.06789])[:, None] * directions, atol=7e-17
    )
    assert wall.shape is shape
    assert not wall._arclength_ready


@pytest.mark.parametrize("curve_type", [CubicWallCurve, QuinticWallCurve, WallCurve])
def test_rotation_and_endpoint_motion_do_not_change_cartesian_lengths(curve_type):
    shape = WallShape(inlet_tangent_length_m=0.04, outlet_tangent_length_m=0.06)
    reference = curve_type([0.0, 0.1], [0.2, 0.4], shape)
    rotated = curve_type(
        [0.0, 0.1],
        [0.2, 0.4],
        replace(shape, inlet_angle_deg=71.0, outlet_angle_deg=167.0),
    )
    stretched = curve_type([-0.2, 0.05], [0.7, 0.8], rotated.shape)
    for wall in (reference, rotated, stretched):
        points = wall.as_nurbs()["control_points"]
        np.testing.assert_allclose(
            np.linalg.norm(points[1] - points[0]), 0.04, atol=7e-17
        )
        np.testing.assert_allclose(
            np.linalg.norm(points[-1] - points[-2]), 0.06, atol=7e-17
        )


@pytest.mark.parametrize(
    "curve_type,coefficient", [(CubicWallCurve, 1.0), (QuinticWallCurve, 0.5), (WallCurve, 5 / 12)]
)
def test_one_explicit_endpoint_does_not_reinterpret_the_other_legacy_endpoint(
    curve_type, coefficient
):
    shape = WallShape(inlet_tangent_length_m=0.04, outlet_tangent_fraction=0.6)
    wall = curve_type([0.0, 0.1], [0.2, 0.4], shape)
    points = wall.as_nurbs()["control_points"]
    assert np.linalg.norm(points[1] - points[0]) == pytest.approx(0.04)
    assert np.linalg.norm(points[-1] - points[-2]) == pytest.approx(
        coefficient * 0.6 * 0.3
    )


@pytest.mark.parametrize("value", [-0.01, np.nan, np.inf])
@pytest.mark.parametrize("name", ["inlet_tangent_length_m", "outlet_tangent_length_m"])
def test_explicit_lengths_require_nonnegative_finite_numbers(name, value):
    with pytest.raises(ValueError, match=name):
        WallShape(**{name: value})


def test_legacy_normalization_and_identity_omit_unused_length_fields():
    path = (
        Path(__file__).parents[1]
        / "development/impeller/examples/reversible_impeller_zero_rake.yaml"
    )
    legacy = load_config(path)
    original_fingerprint = config_fingerprint(legacy)
    supplied_none = dict(legacy)
    supplied_none["hub"] = dict(
        legacy["hub"], inlet_tangent_length_m=None, outlet_tangent_length_m=None
    )
    assert normalize_config(supplied_none) == legacy
    assert config_fingerprint(normalize_config(supplied_none)) == original_fingerprint
    for name in ("hub", "shroud"):
        assert "inlet_tangent_length_m" not in legacy[name]
        assert "outlet_tangent_length_m" not in legacy[name]
    explicit = dict(legacy)
    explicit["hub"] = dict(
        legacy["hub"], inlet_tangent_length_m=0.04, outlet_tangent_length_m=0.06
    )
    canonical = normalize_config(explicit)
    assert canonical["hub"]["inlet_tangent_length_m"] == 0.04
    assert canonical["hub"]["outlet_tangent_length_m"] == 0.06
    assert normalize_config(canonical) == canonical
    assert config_fingerprint(canonical) != original_fingerprint


@pytest.mark.parametrize("curve_type", [CubicWallCurve, QuinticWallCurve, WallCurve])
def test_zero_explicit_lengths_remain_available_for_raw_polynomial_preview(curve_type):
    wall = curve_type(
        [0.0, 0.1],
        [0.2, 0.4],
        WallShape(inlet_tangent_length_m=0.0, outlet_tangent_length_m=0.0),
    )
    points = wall.as_nurbs()["control_points"]
    np.testing.assert_array_equal(points[0], points[1])
    np.testing.assert_array_equal(points[-1], points[-2])
    assert np.isfinite(wall.point(np.linspace(0, 1, 121))).all()
    assert not wall._arclength_ready
