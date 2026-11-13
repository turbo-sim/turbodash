"""Exports and offline reports describe the evaluated geometry without ambiguity."""

import csv

import numpy as np
from numpy.testing import assert_allclose
import pytest

from turbodash.apps.app_impeller import model
from turbodash.geometry.impeller import build_impeller
from turbodash.geometry.impeller.disk import build_disk
from turbodash.geometry.impeller.output import blade_surface, export_geometry
from turbodash.geometry.impeller import report


def config():
    result = model.default_config()
    result["blade_count"] = 3
    result["numerics"].update(
        streamwise_points=41, spanwise_points=3, integration_points=501
    )
    return result


@pytest.mark.parametrize("hub_finish", ["cut_off", "rounded"])
def test_generic_mixed_edge_export_marks_missing_source_parameters(
    hub_finish, tmp_path
):
    settings = config()
    other = "rounded" if hub_finish == "cut_off" else "cut_off"
    settings["sections"][0]["thickness"]["trailing_edge_shape"] = hub_finish
    settings["sections"][-1]["thickness"]["trailing_edge_shape"] = other
    geometry = build_impeller(settings)
    available = np.array([s.side_source_u is not None for s in geometry.sections])
    assert available.any() and not available.all()
    manifest = export_geometry(geometry, tmp_path, write_html=False)
    assert (
        manifest["thickness_sampling"]["source_parameters_available_by_span"]
        == available.tolist()
    )
    with (tmp_path / manifest["files"]["sections"]).open(
        newline="", encoding="utf-8"
    ) as stream:
        rows = list(csv.DictReader(stream))
    count = len(geometry.u)
    for index, section in enumerate(geometry.sections):
        row = rows[index * count]
        if available[index]:
            assert float(row["plus_source_u"]) == section.side_source_u[0, 0]
        else:
            assert row["plus_source_u"] == row["minus_source_u"] == ""
    with np.load(tmp_path / manifest["files"]["surface_arrays"]) as arrays:
        assert_allclose(arrays["side_source_u_available"], available)
        assert np.isnan(arrays["side_source_u"][~available]).all()
        for index in np.flatnonzero(available):
            assert_allclose(
                arrays["side_source_u"][index], geometry.sections[index].side_source_u
            )


def test_rounded_npz_keeps_the_same_thickness_measurements_as_csv(tmp_path):
    settings = config()
    for section in settings["sections"]:
        section["thickness"]["trailing_edge_shape"] = "rounded"
    geometry = build_impeller(settings)
    manifest = export_geometry(geometry, tmp_path, write_html=False)
    with np.load(tmp_path / manifest["files"]["surface_arrays"]) as arrays:
        assert_allclose(
            arrays["target_thickness_m"],
            [s.target_thickness_m for s in geometry.sections],
        )
        assert_allclose(
            arrays["measured_thickness_m"],
            [s.measured_thickness_m for s in geometry.sections],
        )
        assert "side_source_u" not in arrays


@pytest.mark.parametrize("shaped", [False, True])
def test_offline_report_names_actual_backface_parameters(shaped, tmp_path, monkeypatch):
    from turbodash.visualization import impeller_assets

    settings = config()
    settings["disk"]["back_thickness_m"] = 0.006
    if shaped:
        settings["disk"].update(
            backface_center_depth_m=0.034, backface_transition_radius_m=0.087
        )
    else:
        settings["disk"].pop("backface_center_depth_m", None)
        settings["disk"].pop("backface_transition_radius_m", None)
    geometry = build_impeller(settings)
    disk = build_disk(geometry)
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
    destination = tmp_path / "report.html"
    report.write_report(geometry, destination, blade=blade_surface(geometry), disk=disk)
    document = destination.read_text(encoding="utf-8")
    assert "Rim thickness 6.00 mm" in document
    assert "Back thickness" not in document
    assert "Leading-edge azimuth [" in document
    if shaped:
        assert "Central backface depth 34.00 mm" in document
        assert "Transition radius 87.00 mm" in document
        assert "smooth quintic transition" in document
        assert "flat back face" not in document
    else:
        assert "flat back face" in document
        assert "Central backface depth" not in document
