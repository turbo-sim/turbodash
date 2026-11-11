"""Blade display boundaries and sample overlays preserve the welded geometry."""

from pathlib import Path

import numpy as np
from numpy.testing import assert_allclose, assert_array_equal
import pytest

from turbodash.apps.app_impeller import viewer
from turbodash.geometry.impeller import build_impeller, load_config
from turbodash.geometry.impeller.output import SurfaceMesh, blade_surface


@pytest.fixture(scope="module")
def preview():
    config = load_config(
        Path(__file__).parents[1]
        / "development/impeller/examples/reversible_impeller_zero_rake.yaml"
    )
    config["numerics"].update(
        streamwise_points=41, spanwise_points=5, integration_points=301
    )
    geometry = build_impeller(config)
    return viewer._display_geometry(geometry), viewer.payload(geometry)


def test_sharp_cap_normal_regions_preserve_the_welded_closed_mesh(preview):
    display, packet = preview
    blade = packet["blade"]
    vertices, faces = np.asarray(blade["vertices"]), np.asarray(blade["faces"])
    reference = blade_surface(display, cap_samples=3)
    assert_array_equal(vertices, reference.vertices)
    assert_array_equal(faces, reference.faces)
    SurfaceMesh(vertices, faces).validate(closed=True, positive_volume=True)
    regions = np.asarray(blade["face_regions"])
    assert len(regions) == len(faces)
    assert set(regions) == {0, 1, 2}

    # The tip boundary is still welded to both patches. Display normals must be
    # averaged within each region rather than across this geometric crease.
    side_vertices = np.unique(faces[regions == 0])
    tip_vertices = np.unique(faces[regions == 2])
    boundary = np.intersect1d(side_vertices, tip_vertices)
    ring_size = blade["sample_grid"]["ring_size"]
    expected_tip = np.arange(
        (len(display.v) - 1) * ring_size, len(display.v) * ring_size
    )
    assert_array_equal(boundary, expected_tip)
    assert_array_equal(
        np.intersect1d(side_vertices, np.unique(faces[regions == 1])),
        np.arange(ring_size),
    )

    def region_normals(region):
        triangles = faces[regions == region]
        points = vertices[triangles]
        normal = np.cross(points[:, 1] - points[:, 0], points[:, 2] - points[:, 0])
        summed = np.zeros_like(vertices)
        for corner in range(3):
            np.add.at(summed, triangles[:, corner], normal)
        norm = np.linalg.norm(summed, axis=1)
        return summed / np.maximum(norm[:, None], np.finfo(float).tiny)

    side, tip = region_normals(0), region_normals(2)
    cosine = np.einsum("ij,ij->i", side[boundary], tip[boundary])
    assert np.median(np.abs(cosine)) < 0.5


def test_sample_grid_and_tip_outline_use_actual_display_section_points(preview):
    display, packet = preview
    grid = packet["blade"]["sample_grid"]
    nv, nu = len(display.v), len(display.u)
    assert grid == {
        "spanwise_samples": nv,
        "streamwise_samples": nu,
        "ring_size": 2 * nu - 2,
    }
    rings = np.concatenate((display.plus, display.minus[:, -2:0:-1]), axis=1)
    vertices = np.asarray(packet["blade"]["vertices"])
    assert_array_equal(
        vertices[: rings.shape[0] * rings.shape[1]], rings.reshape(-1, 3)
    )
    for key, row in (("hub", 0), ("tip", -1)):
        outline = np.asarray(packet["edges"][key])
        assert_array_equal(outline[:-1], rings[row])
        assert_array_equal(outline[-1], outline[0])
    assert_allclose(np.asarray(packet["edges"]["tip"])[0], display.plus[-1, 0])
