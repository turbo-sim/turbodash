"""The shaped disk is consistent in app previews, files, and printable solids."""

from copy import deepcopy
import json

import numpy as np
from numpy.testing import assert_allclose
import pytest

from turbodash.apps.app_impeller import model, viewer
from turbodash.geometry.impeller import build_impeller
from turbodash.geometry.impeller.backface import backface_scene
from turbodash.geometry.impeller.disk import build_disk
from turbodash.geometry.impeller.output import export_geometry


@pytest.fixture(scope="module")
def geometry():
    config = model.default_config()
    config["blade_count"] = 4
    config["numerics"].update(
        streamwise_points=41, spanwise_points=5, integration_points=301
    )
    return model.validate_config(config)


def test_default_backface_dimensions_are_explicit_and_blade_is_unchanged(geometry):
    config = geometry.config
    diameter = 2 * config["dimensions"]["outlet_radius"]
    assert config["disk"]["back_thickness_m"] == pytest.approx(0.015 * diameter)
    assert config["disk"]["backface_center_depth_m"] == pytest.approx(0.055 * diameter)
    assert config["disk"]["backface_transition_radius_m"] == pytest.approx(
        0.25 * diameter
    )
    changed = deepcopy(config)
    changed["disk"]["backface_center_depth_m"] *= 1.8
    changed["disk"]["backface_transition_radius_m"] *= 0.7
    other = build_impeller(changed)
    assert_allclose(other.plus, geometry.plus, rtol=0, atol=0)
    assert_allclose(other.minus, geometry.minus, rtol=0, atol=0)


def test_threejs_disk_keeps_curved_backface_and_bounded_sampling(geometry):
    disk = geometry._app_disk
    mesh, regions, hub_count = viewer._display_disk(disk)
    assert hub_count <= 41 and len(mesh.faces) < 6500
    mesh.validate(closed=True, positive_volume=True)
    assert set(regions) == {0, 1, 2}
    expected = backface_scene(
        geometry.config["disk"], disk.metadata["backface_context"], samples=13
    )
    for z, radius in expected["backface_profile_zr_m"]:
        target = np.array([radius, 0, z])
        assert np.linalg.norm(mesh.vertices - target, axis=1).min() < 1e-13
    assert np.ptp(np.asarray(expected["backface_profile_zr_m"])[:, 0]) > 0.02


def test_geometry_export_records_and_revolves_the_actual_backface(geometry, tmp_path):
    manifest = export_geometry(
        geometry, tmp_path, write_html=False, disk_options={"angular_samples": 48}
    )
    stored = json.loads((tmp_path / manifest["files"]["diagnostics"]).read_text())
    # The disk report contains the shape definition, independently of plot data.
    assert "quintic_smoothstep" in json.dumps(stored)
    full = build_disk(geometry, angular_samples=48)
    assert_allclose(
        full.metadata["backface_center_depth_m"],
        geometry.config["disk"]["backface_center_depth_m"],
    )
    assert full.mesh.quality()["closed"]


def test_printable_solid_includes_the_shaped_rear_surface(geometry):
    pytest.importorskip("manifold3d")
    from turbodash.geometry.impeller.printing import build_printable_impeller

    printed = build_printable_impeller(geometry)
    assert printed.metadata["surface_quality"]["connected_components"] == 1
    assert printed.metadata["surface_quality"]["closed"]
    # Boolean simplification can remove the axis vertex while retaining its
    # surface. Intersect the axis with triangles instead of testing vertices.
    triangles = printed.mesh.vertices[printed.mesh.faces]
    origin = triangles[:, 0]
    a, b = triangles[:, 1] - origin, triangles[:, 2] - origin
    determinant = a[:, 0] * b[:, 1] - b[:, 0] * a[:, 1]
    active = np.abs(determinant) > 1e-20
    origin, a, b, determinant = (
        origin[active],
        a[active],
        b[active],
        determinant[active],
    )
    weight_a = (-origin[:, 0] * b[:, 1] + origin[:, 1] * b[:, 0]) / determinant
    weight_b = (-a[:, 0] * origin[:, 1] + a[:, 1] * origin[:, 0]) / determinant
    inside = (
        (weight_a >= -1e-10) & (weight_b >= -1e-10) & (weight_a + weight_b <= 1 + 1e-10)
    )
    intersections = origin[:, 2] + weight_a * a[:, 2] + weight_b * b[:, 2]
    expected = geometry._app_disk.metadata["backface_center_z_m"]
    assert intersections[inside].max() == pytest.approx(expected, abs=2e-6)
