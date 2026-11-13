"""Splitter views and exports preserve both independent blade families."""

import csv
from copy import deepcopy
import json
import struct
from types import SimpleNamespace

import numpy as np
from numpy.testing import assert_allclose
import pytest

from turbodash.apps.app_impeller import model, plots, viewer, walls
from turbodash.geometry.impeller.output import (
    blade_surface,
    export_geometry,
    row_surface,
)


@pytest.fixture(scope="module")
def geometry():
    config = model.default_config()
    config["blade_count"] = 4
    config["construction"].update(splitters=True, splitter_length_fraction=0.65)
    config["numerics"].update(
        streamwise_points=41, spanwise_points=5, integration_points=501
    )
    return model.validate_config(config)


@pytest.mark.parametrize("span", [0.0, 0.37, 1.0])
def test_selected_span_places_splitter_relative_to_main_leading_edge(geometry, span):
    packet = plots.profile_section_data(geometry, span)
    main = geometry.section(span)
    short = geometry.splitter.section(span)
    assert set(packet["curves"]) == {"section", "splitter"}
    assert packet["blade_count"] == 8
    assert packet["main_blade_count"] == 4
    curve = packet["curves"]["splitter"]
    conformal = np.asarray(curve["conformal"])
    local = np.asarray(curve["local_circumference"])
    xyz = np.asarray(curve["cartesian"]) / 1000
    assert_allclose(xyz[0], short.plus[0], atol=2e-14)
    assert_allclose(conformal[0, 0], short.mapping.main_prime_start, atol=2e-14)
    assert_allclose(conformal[0, 1], short.theta[0] - main.theta[0], atol=2e-14)
    assert_allclose(local[0, 0], 1000 * 0.35 * main.mapping.length_m, atol=2e-11)
    assert_allclose(local[:, 1], local[:, 2] * conformal[:, 1], atol=2e-11)
    assert_allclose(conformal[0], conformal[-1], atol=0)
    trailing = np.isclose(
        conformal[:, 0], main.mapping.prime_length, atol=1e-14, rtol=0
    )
    assert trailing.sum() == 2
    assert_allclose(xyz[trailing], [short.plus[-1], short.minus[-1]], atol=2e-14)


@pytest.mark.parametrize("view,axes", [("xy", (0, 1)), ("yz", (1, 2)), ("zx", (2, 0))])
def test_each_displayed_instance_has_exact_projected_bounds(geometry, view, axes):
    packet = plots.profile_section_data(geometry, 0.42)
    instances = packet["instances"]
    assert [item["family"] for item in instances[:3]] == [
        "section",
        "splitter",
        "section",
    ]
    assert_allclose([item["offset"] for item in instances[:3]], [0, 0, np.pi / 2])
    low, high = np.array([np.inf, np.inf]), np.array([-np.inf, -np.inf])
    for index, item in enumerate(instances):
        vertices = np.asarray(packet["curves"][item["family"]]["cartesian"])
        matrix = np.asarray(item["matrix"]).reshape((4, 4), order="F")
        projected = (vertices @ matrix[:3, :3].T)[:, axes]
        low, high = np.minimum(low, projected.min(axis=0)), np.maximum(
            high, projected.max(axis=0)
        )
        assert_allclose(packet["bounds_by_count"][view][index], [low, high], atol=1e-12)


def test_three_dimensional_payload_has_bounded_splitter_surface_and_passive_edge(
    geometry,
):
    packet = viewer.payload(geometry, disk=geometry._app_disk)
    assert packet["blade_count"] == 4
    assert packet["splitter_count"] == 4
    assert packet["total_blade_count"] == 8
    assert set(packet["splitter"]["edges"]) == {"leading", "trailing", "hub", "tip"}
    mesh = packet["splitter"]
    assert len(mesh["vertices"]) < 3000
    assert len(mesh["faces"]) < 5000
    assert_allclose(mesh["edges"]["leading"], geometry.splitter.camber[:, 0], atol=0)
    overlay = walls.overlay_data(geometry, geometry._app_disk, 3)
    line = next(
        item for item in overlay["lines"] if item["name"] == "Splitter leading edge"
    )
    spans = np.linspace(0, 1, 33)
    expected = [geometry.splitter.mapping.section(float(v)).point(0) for v in spans]
    assert_allclose(line["points"], 1000 * np.asarray(expected), atol=0)


def test_full_row_includes_both_closed_families(geometry):
    main, splitter = blade_surface(geometry), blade_surface(geometry.splitter)
    row = row_surface(geometry, blade=main, splitter=splitter)
    assert len(row.vertices) == 4 * (len(main.vertices) + len(splitter.vertices))
    assert len(row.faces) == 4 * (len(main.faces) + len(splitter.faces))
    assert row.quality()["closed"]
    assert row.signed_volume == pytest.approx(
        4 * (main.signed_volume + splitter.signed_volume), rel=1e-12
    )


def test_dense_splitter_preview_remaps_concentrated_main_turning_station(geometry):
    config = deepcopy(geometry.config)
    for control in config["sections"]:
        control["camberline"].update(turning_location=0.75, turning_concentration=2000)
    changed = model.validate_config(config)
    short = changed.splitter
    control = short._section_interpolator(0.43)
    displayed = plots._profile_section(short, SimpleNamespace(parameters=control), 601)
    mapper = displayed.mapping
    expected = (
        0.75 * mapper.parent.prime_length - mapper.main_prime_start
    ) / mapper.prime_length
    assert 0 < expected < 1
    assert np.min(np.abs(displayed.prime / mapper.prime_length - expected)) < 1e-12


def test_geometry_export_retains_splitter_arrays_sections_and_surface(
    geometry, tmp_path
):
    manifest = export_geometry(
        geometry, tmp_path, write_html=False, disk_options={"angular_samples": 48}
    )
    assert manifest["blade_count"] == manifest["splitter_count"] == 4
    assert manifest["total_blade_count"] == 8
    assert manifest["splitter_length_fraction"] == 0.65
    assert manifest["reference_passage_includes_splitters"] is False
    files = manifest["files"]
    arrays = np.load(tmp_path / files["surface_arrays"])
    assert_allclose(arrays["splitter_plus"], geometry.splitter.plus, atol=0)
    assert_allclose(arrays["splitter_minus"], geometry.splitter.minus, atol=0)
    assert_allclose(arrays["splitter_camber"], geometry.splitter.camber, atol=0)
    with (tmp_path / files["splitter_sections"]).open(newline="") as stream:
        records = list(csv.DictReader(stream))
    assert len(records) == len(geometry.v) * len(geometry.u)
    assert float(records[0]["camber_x_m"]) == geometry.splitter.camber[0, 0, 0]
    stored = (tmp_path / files["splitter_surface"]).read_bytes()
    triangles = struct.unpack("<I", stored[80:84])[0]
    assert triangles == len(arrays["splitter_faces"])
    assert len(stored) == 84 + 50 * triangles
    diagnostics = json.loads((tmp_path / files["diagnostics"]).read_text())
    assert diagnostics["splitter_surface"]["closed"]


def test_printable_export_fuses_splitter_skins_with_disk(geometry):
    pytest.importorskip("manifold3d")
    from scipy.spatial import cKDTree
    from turbodash.geometry.impeller.output import _rotate
    from turbodash.geometry.impeller.printing import build_printable_impeller

    printed = build_printable_impeller(geometry)
    assert printed.metadata["total_blade_count"] == 8
    assert printed.metadata["splitter_count"] == 4
    assert printed.metadata["surface_quality"]["connected_components"] == 1
    assert printed.metadata["surface_quality"]["closed"]
    # Exposed shroud-edge points must appear on each actual splitter. A row
    # containing only main blades cannot satisfy these independent probes.
    source = geometry.splitter.plus[-1, len(geometry.u) // 2]
    probes = [_rotate(source, 2 * np.pi * index / 4) for index in range(4)]
    distances, _ = cKDTree(printed.mesh.vertices).query(probes)
    assert np.max(distances) < 1e-5


def test_offline_report_includes_splitter_mesh_and_length(
    geometry, tmp_path, monkeypatch
):
    from turbodash.geometry.impeller import report
    from turbodash.visualization import impeller_assets

    monkeypatch.setattr(
        impeller_assets, "inline_viewer_assets", lambda: "<!-- renderer -->"
    )
    monkeypatch.setattr(
        report,
        "_diagnostic_figures",
        lambda *_: {
            name: "<svg/>" for name in ("channel", "angles", "thickness", "stacking")
        },
    )
    destination = tmp_path / "splitters.html"
    report.write_report(
        geometry, destination, blade=blade_surface(geometry), disk=geometry._app_disk
    )
    html = destination.read_text(encoding="utf-8")
    encoded = html.split('<script id="impeller-data" type="application/json">')[
        1
    ].split("</script>")[0]
    packet = json.loads(encoded)
    assert packet["splitter_count"] == 4
    assert packet["total_blade_count"] == 8
    assert_allclose(
        packet["splitter"]["edges"]["leading"], geometry.splitter.camber[:, 0]
    )
    assert len(packet["splitter"]["vertices"]) == len(
        blade_surface(geometry.splitter).vertices
    )
    assert "Splitter blades" in html
    assert "65% length" in html
