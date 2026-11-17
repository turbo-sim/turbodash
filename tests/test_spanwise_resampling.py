"""Physical resampling must not introduce polynomial overshoot or lose periodicity."""

import numpy as np
import pytest
from scipy.interpolate import CubicSpline

from turbodash.meshing.spanwise import redistribute


def _minimum_hex_corner_determinant(xyz):
    """Corner Jacobians for a single quadrilateral column, in source ordering."""
    points = np.concatenate((xyz[:-1], xyz[1:]), axis=1)
    a = points[:, [1, 1, 2, 2, 5, 5, 6, 6]] - points[:, [0, 0, 3, 3, 4, 4, 7, 7]]
    b = points[:, [3, 2, 2, 3, 7, 6, 6, 7]] - points[:, [0, 1, 1, 0, 4, 5, 5, 4]]
    c = points[:, [4, 5, 6, 7, 4, 5, 6, 7]] - points[:, [0, 1, 2, 3, 0, 1, 2, 3]]
    return float(np.min(np.linalg.det(np.stack((a, b, c), axis=-1))))


def test_valid_source_sections_do_not_acquire_cubic_overshoot_inversions():
    eta = np.linspace(0, 1, 4)
    width = np.array([1.0, 0.01, 0.01, 1.0])
    xyz = np.zeros((len(eta), 4, 3))
    xyz[:, :, 0] = width[:, None] * np.array([0, 1, 1, 0])[None]
    xyz[:, :, 1] = [0, 0, 1, 1]
    xyz[:, :, 2] = 10 * eta[:, None]
    cells = {3: np.array([[0, 1, 2, 3]])}

    assert _minimum_hex_corner_determinant(xyz) > 0
    # The old interpolant crosses the opposite side despite valid source cells.
    assert CubicSpline(eta, width)(np.linspace(0, 1, 301)).min() < 0
    result, _, report = redistribute(
        xyz,
        eta,
        cells,
        dict(first_height_hub_mm=0.02, first_height_shroud_mm=0.03),
    )

    assert _minimum_hex_corner_determinant(result) > 0
    np.testing.assert_array_equal(result[0], xyz[0])
    np.testing.assert_array_equal(result[-1], xyz[-1])
    assert "Piecewise-linear" in report["geometry_interpolation"]


def test_curved_periodic_columns_preserve_rotation_and_physical_wall_heights():
    eta = np.linspace(0, 1, 17)
    angle = 0.4
    radius = np.array([10, 10, 20, 20])[None] + 0.3 * eta[:, None] ** 2
    theta = np.array([0, angle, angle, 0])[None] + 0.1 * eta[:, None] ** 2
    xyz = np.stack(
        (
            radius * np.cos(theta),
            radius * np.sin(theta),
            np.broadcast_to(10 * eta[:, None], radius.shape),
        ),
        axis=2,
    )
    transform = np.eye(4)
    transform[:2, :2] = [
        [np.cos(angle), -np.sin(angle)],
        [np.sin(angle), np.cos(angle)],
    ]
    master, slave = np.array([0, 3]), np.array([1, 2])
    result, local, report = redistribute(
        xyz,
        eta,
        {3: np.array([[0, 1, 2, 3]])},
        dict(first_height_hub_mm=0.02, first_height_shroud_mm=0.03),
        slave=slave,
        master=master,
        periodic_transform=transform,
    )

    np.testing.assert_allclose(
        result[:, slave], result[:, master] @ transform[:3, :3].T, atol=1e-13
    )
    np.testing.assert_array_equal(local[:, slave], local[:, master])
    np.testing.assert_array_equal(result[0], xyz[0])
    np.testing.assert_array_equal(result[-1], xyz[-1])
    for side, target in (("hub", 0.02), ("shroud", 0.03)):
        for value in report["first_normal_height_mm"][side].values():
            assert value == pytest.approx(target, rel=1e-7)
    assert report["maximum_mesh_edge_height_ratio"] <= 1.2 * (1 + 1e-8)
