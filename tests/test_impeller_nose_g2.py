"""Analytical endpoint jets and actual disk/channel attachment, independent of UI."""

from copy import deepcopy
from pathlib import Path

import numpy as np
from numpy.testing import assert_allclose, assert_array_equal
import pytest

from turbodash.geometry.impeller import build_impeller, load_config, normalize_config
from turbodash.geometry.impeller.config import config_fingerprint
from turbodash.geometry.impeller.disk import build_disk
from turbodash.geometry.impeller.meridional import (
    CubicWallCurve,
    EllipseWallCurve,
    QuinticWallCurve,
    WallCurve,
    WallShape,
)
from turbodash.geometry.impeller.nose import (
    bezier_points,
    default_nose_tip_radius,
    hub_continuation,
    nose_profile,
    nose_tip_radius_from_handle,
)


def endpoint_jet(controls, u):
    first = bezier_points(controls, u, order=1)
    second = bezier_points(controls, u, order=2)
    speed = np.linalg.norm(first)
    curvature = (first[0] * second[1] - first[1] * second[0]) / speed**3
    return first / speed, curvature


@pytest.mark.parametrize("wall_type", [CubicWallCurve, EllipseWallCurve, QuinticWallCurve, WallCurve])
def test_nose_matches_each_wall_actual_position_tangent_and_curvature(wall_type):
    wall = wall_type([0, 0.095], [0.14, 0.2], WallShape(bow=0.15))
    tangent = wall.derivative(0)
    curvature = float(wall.curvature(0))
    points, controls, meta = nose_profile(wall.start, tangent, curvature, 0.035, 0.06)
    assert controls.shape == (6, 2)
    assert_allclose(points[[0, -1]], [[-0.035, 0], wall.start], atol=1e-16)
    tip_tangent, tip_curvature = endpoint_jet(controls, 0)
    join_tangent, join_curvature = endpoint_jet(controls, 1)
    assert_allclose(tip_tangent, [0, 1], atol=1e-14)
    assert tip_curvature == pytest.approx(-1 / 0.06, rel=2e-13)
    assert_allclose(join_tangent, tangent / np.linalg.norm(tangent), atol=1e-14)
    assert join_curvature == pytest.approx(curvature, abs=2e-11)
    assert meta["nose_tip_radius_m"] == 0.06


def test_nose_length_and_physical_tip_radius_are_independent_and_handle_inverts():
    join, tangent = [0.01, 0.095], [1, 0]
    for length in [0.01, 0.035, 0.12]:
        previous_handle = 0
        for radius in [0.001, 0.02, 0.06, 0.25, 2]:
            points, controls, meta = nose_profile(join, tangent, 8, length, radius)
            assert points[0, 0] == pytest.approx(join[0] - length)
            assert meta["nose_tip_radius_m"] == radius
            assert endpoint_jet(controls, 0)[1] == pytest.approx(-1 / radius, rel=1e-12)
            assert endpoint_jet(controls, 1)[1] == pytest.approx(8, abs=1e-10)
            assert previous_handle < controls[1, 1]
            previous_handle = controls[1, 1]
            assert nose_tip_radius_from_handle(
                join, length, controls[1]
            ) == pytest.approx(radius, rel=5e-13)


@pytest.mark.parametrize("multiple", [0.5, 1.0, 2.0, 10.0, 100.0])
def test_tip_radius_handle_remains_invertible_above_the_hub_radius(multiple):
    join, length = np.array([0.01, 0.095]), 0.09
    distance = multiple * join[1]
    radius = nose_tip_radius_from_handle(join, length, [join[0] - length, distance])
    points, controls, metadata = nose_profile(join, [1, 0], 8, length, radius)
    assert radius == pytest.approx(16 * distance**2 / length)
    assert controls[1, 1] == pytest.approx(distance)
    assert np.isfinite(points).all()
    assert metadata["nose_tip_radius_m"] == pytest.approx(radius)
    assert endpoint_jet(controls, 0)[1] == pytest.approx(-1 / radius, rel=1e-12)
    assert endpoint_jet(controls, 1)[1] == pytest.approx(8, abs=1e-10)


@pytest.mark.parametrize("distance", [0, -0.01, np.nan, np.inf])
def test_radius_handle_still_requires_a_finite_positive_distance(distance):
    with pytest.raises(ValueError, match="Nose radius handle"):
        nose_tip_radius_from_handle([0, 0.095], 0.09, [-0.09, distance])


def test_zero_length_retains_exact_join_context_and_finite_automatic_radius():
    points, controls, meta = nose_profile([0.01, 0.095], [2, 1], 12, 0)
    assert_array_equal(points, [[0.01, 0], [0.01, 0.095]])
    assert controls is None
    assert meta["nose_tip_radius_m"] == 0.095
    assert_allclose(meta["nose_join_tangent"], np.array([2, 1]) / np.sqrt(5))
    assert meta["nose_join_curvature_per_m"] == 12


def test_auto_radius_matches_old_cubic_local_pole_curvature():
    radius, length = 0.095, 0.035
    factor = 4 * (np.sqrt(2) - 1) / 3
    expected = 3 * factor**2 * radius**2 / (2 * (1 - factor) * length)
    assert default_nose_tip_radius([0, radius], length) == pytest.approx(expected)


@pytest.mark.parametrize("angle", [0, 27, 90])
def test_upstream_bridge_matches_zero_and_actual_hub_curvature(angle):
    tangent = np.array([np.cos(np.deg2rad(angle)), np.sin(np.deg2rad(angle))])
    end = np.array([0.01, 0.095])
    start = end - 0.005 * tangent
    points, controls = hub_continuation(start, end, tangent, 15)
    assert_allclose(points[[0, -1]], [start, end], atol=1e-16)
    for u, expected_curvature in [(0, 0), (1, 15)]:
        direction, curvature = endpoint_jet(controls, u)
        assert_allclose(direction, tangent, atol=3e-14)
        assert curvature == pytest.approx(expected_curvature, abs=3e-9)


@pytest.fixture(scope="module")
def base_config():
    cfg = load_config(
        Path(__file__).parents[1]
        / "development/impeller/examples/reversible_impeller_zero_rake.yaml"
    )
    cfg["numerics"].update(
        streamwise_points=41, spanwise_points=3, integration_points=401
    )
    return cfg


@pytest.mark.parametrize("family", ["ellipse", "cubic_bezier", "quintic_bezier", "smooth_bezier"])
def test_disk_matches_actual_hub_through_upstream_root_extension(base_config, family):
    cfg = deepcopy(base_config)
    cfg["meridional_family"] = family
    geometry = build_impeller(cfg)
    original_blades = geometry.plus.copy()
    flat = build_disk(geometry, bore_radius_m=0, nose_length_m=0, angular_samples=32)
    disk = build_disk(
        geometry,
        bore_radius_m=0,
        nose_length_m=0.035,
        nose_tip_radius_m=0.06,
        angular_samples=32,
    )
    meta = disk.metadata
    controls = np.asarray(meta["nose_control_points_zr_m"])
    bridge = np.asarray(meta["hub_continuation_control_points_zr_m"])
    assert meta["hub_continuation_active"] is True
    assert meta["hub_continuation_length_m"] > 0
    assert flat.metadata["hub_continuation_active"] is False
    assert_allclose(
        flat.metadata["nose_join_point_zr_m"], meta["nose_join_point_zr_m"], atol=1e-16
    )
    assert_allclose(
        flat.metadata["nose_join_tangent"], meta["nose_join_tangent"], atol=1e-16
    )
    assert flat.metadata["nose_join_curvature_per_m"] == 0
    assert_allclose(controls[-1], bridge[0], atol=1e-16)
    assert_allclose(bridge[-1], geometry.channel.hub.start, atol=1e-16)
    direction_n, curvature_n = endpoint_jet(controls, 1)
    direction_b, curvature_b = endpoint_jet(bridge, 0)
    assert_allclose(direction_n, direction_b, atol=2e-13)
    assert curvature_n == pytest.approx(curvature_b, abs=2e-7)
    direction_b, curvature_b = endpoint_jet(bridge, 1)
    hub_tangent = geometry.channel.hub.derivative(0)
    assert_allclose(direction_b, hub_tangent / np.linalg.norm(hub_tangent), atol=2e-12)
    assert curvature_b == pytest.approx(
        float(geometry.channel.hub.curvature(0)), abs=4e-6
    )
    assert meta["hub_conformal_bounds"] == flat.metadata["hub_conformal_bounds"]
    assert meta["surface_quality"]["closed"]
    assert disk.mesh.signed_volume > 0
    assert_array_equal(geometry.plus, original_blades)


def test_explicit_tip_radius_serializes_without_changing_other_input_defaults(
    base_config,
):
    cfg = deepcopy(base_config)
    cfg["disk"] = {"bore_radius_m": 0, "nose_length_m": 0.035}
    old = normalize_config(cfg)
    automatic = normalize_config(
        dict(cfg, disk=dict(cfg["disk"], nose_tip_radius_m=None))
    )
    assert old == automatic
    assert "nose_tip_radius_m" not in automatic["disk"]
    assert config_fingerprint(old) == config_fingerprint(automatic)
    cfg["disk"]["nose_tip_radius_m"] = 0.06
    assert normalize_config(cfg)["disk"]["nose_tip_radius_m"] == 0.06


@pytest.mark.parametrize("radius", [0, -0.01, np.nan, np.inf, True, "0.06"])
def test_invalid_tip_radius_is_rejected_at_configuration_boundary(base_config, radius):
    cfg = deepcopy(base_config)
    cfg["disk"] = {"nose_tip_radius_m": radius}
    with pytest.raises(ValueError, match="disk.nose_tip_radius_m"):
        normalize_config(cfg)
