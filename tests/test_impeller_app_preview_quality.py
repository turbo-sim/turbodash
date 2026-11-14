"""Accurate independent graph sampling and bounded display-only meshes."""

from copy import deepcopy

import numpy as np
from numpy.testing import assert_allclose, assert_array_equal
import pytest

from turbodash.apps.app_impeller import model, plots, thickness_controls, viewer
from turbodash.geometry.blade_parametrization.geometry import (
    denton_thickness,
    turning_angle,
)
from turbodash.geometry.impeller import build_impeller
from turbodash.geometry.impeller.config import _section_thickness
from turbodash.geometry.impeller.disk import build_disk
from turbodash.geometry.impeller.output import SurfaceMesh


@pytest.fixture
def config():
    value = model.default_config()
    value["numerics"].update(
        streamwise_points=61, spanwise_points=5, integration_points=501
    )
    return value


def test_graph_packet_does_not_construct_or_transport_the_viewer(config, monkeypatch):
    def unexpected(*args, **kwargs):
        raise AssertionError("Graph callback must not construct 3-D payload.")

    monkeypatch.setattr(viewer, "payload", unexpected)
    packet = model.evaluate(config, 7, include_viewer=False)
    assert packet["valid"], packet.get("error")
    assert "viewer" not in packet
    assert packet["config"] == config
    assert packet["revision"] == 7
    assert len(packet["plots"]["angles"]["curves"][0]["y"]) >= 601
    assert set(packet["plots"]["profiles"]["curves"]) == {"section"}
    assert len(packet["plots"]["profiles"]["offsets"]) == config["blade_count"]
    assert set(packet["plots"]) == {"angles", "thickness", "profiles", "maps"}
    assert "maps" not in packet["plots"]["angles"]
    assert "maps" not in packet["plots"]["thickness"]


def test_native_scene_uses_view_span_without_changing_design_or_rebuilding_mapping(
    config, monkeypatch
):
    from turbodash.apps.app_impeller import thickness_handles
    import plotly.graph_objects as go

    geometry = model.validate_config(config)
    original = deepcopy(geometry.config)

    def unexpected(*args, **kwargs):
        raise AssertionError("Native scene must reuse the accepted geometry directly.")

    monkeypatch.setattr(go, "Figure", unexpected)
    monkeypatch.setattr(thickness_handles, "section_thickness_context", unexpected)
    packet = model.evaluate(config, 8, include_viewer=False, scene_span=0.57)
    assert packet["valid"], packet.get("error")
    assert packet["plots"]["profiles"]["span"] == 0.57
    assert packet["fingerprint"] == geometry.fingerprint
    assert packet["config"] == original
    assert geometry.config == original


@pytest.mark.parametrize(
    "concentration,location", [(1.2, 0.5), (60.0, 0.381), (2000.0, 0.173)]
)
def test_dense_graph_lines_resolve_maintained_laws_without_spline_overshoot(
    config, concentration, location
):
    # This precision regression compares the maintained rounded Denton law.
    config = thickness_controls.select_family(config, "denton", "all")
    for section in config["sections"]:
        section["camberline"].update(
            turning_concentration=concentration, turning_location=location
        )
        section["thickness"].update(
            maximum_thickness_location=0.271,
            shape_exponent=3.7,
            leading_edge_rounding_exponent=2.2,
            trailing_edge_rounding_exponent=4.1,
        )
    geometry = build_impeller(config)
    scenes = plots.build_scenes(geometry)
    for i, section in enumerate((geometry.sections[0], geometry.sections[-1])):
        angle = scenes["angles"]["curves"][i]
        thickness = scenes["thickness"]["curves"][i]

        # Probe each displayed segment at quarter points as well as its midpoint.
        # This assesses the visible straight-line approximation, not just values
        # copied into the trace at its own sample positions.
        def probes(curve):
            x = np.asarray(curve["coordinates"]["m_prime_normalized"])
            return (
                x[:-1, None] + np.diff(x)[:, None] * np.array([0.25, 0.5, 0.75])
            ).ravel()

        aq = probes(angle)
        expected = np.degrees(
            turning_angle(
                aq,
                section.parameters["camberline"],
            )
        )
        actual = np.interp(aq, np.asarray(angle["coordinates"]["m_prime_normalized"]), np.asarray(angle["y"]))
        assert np.max(abs(actual - expected)) < 0.006
        tq = probes(thickness)
        parameters = _section_thickness(section.parameters, section.mapping.length_m)
        expected = 1000 * section.mapping.length_m * denton_thickness(tq, parameters)[1]
        actual = np.interp(tq, np.asarray(thickness["coordinates"]["m_prime_normalized"]), np.asarray(thickness["y"]))
        assert np.max(abs(actual - expected)) < 0.0011
        assert len(angle["y"]) <= 4000 and len(thickness["y"]) <= 4000
        assert_allclose(np.asarray(angle["y"])[[0, -1]], np.degrees(section.beta[[0, -1]]), atol=1e-12)


@pytest.mark.parametrize(
    "family,maximum_samples", [("denton", 108), ("naca", 120), ("impeller", 120)]
)
def test_display_mesh_is_bounded_closed_and_does_not_change_accepted_inputs(
    config, family, maximum_samples
):
    # Finite-edge laws retain their extra nose/cut sampling within a fixed budget.
    config = thickness_controls.select_family(config, family, "all")
    config["numerics"].update(streamwise_points=321, spanwise_points=33)
    config["sections"][-1]["thickness"].update(
        leading_edge_fraction=0.12, trailing_edge_fraction=0.11
    )
    original = deepcopy(config)
    geometry = model.validate_config(config)
    data = viewer.payload(geometry, disk=geometry._app_disk)
    assert config == original and geometry.config == original
    assert data["fingerprint"] == geometry.fingerprint
    assert data["preview"]["streamwise_samples"] <= maximum_samples
    assert data["preview"]["spanwise_samples"] == 9
    assert len(data["blade"]["faces"]) < 5000
    assert len(data["disk"]["faces"]) < 6500
    assert len(data["shroud"]["faces"]) == 1536
    assert data["disk"]["hub_profile_samples"] <= 41
    for name in ("blade", "disk"):
        mesh = SurfaceMesh(
            np.asarray(data[name]["vertices"]), np.asarray(data[name]["faces"])
        )
        mesh.validate(closed=True, positive_volume=True)
    assert_array_equal(data["edges"]["leading"], geometry.camber[:, 0])
    assert_array_equal(data["edges"]["trailing"], geometry.camber[:, -1])


def test_display_disk_omits_individual_root_stations_but_keeps_exact_extent(config):
    geometry = build_impeller(config)
    full = build_disk(geometry, stream_samples=41, angular_samples=16, nose_samples=25)
    explicit = build_disk(
        geometry,
        stream_samples=41,
        angular_samples=16,
        nose_samples=25,
        include_root_stations=True,
    )
    preview = build_disk(
        geometry,
        stream_samples=41,
        angular_samples=16,
        nose_samples=25,
        include_root_stations=False,
    )
    assert_array_equal(full.mesh.vertices, explicit.mesh.vertices)
    assert_array_equal(full.mesh.faces, explicit.mesh.faces)
    assert full.mesh.signed_volume == explicit.mesh.signed_volume
    assert preview.metadata["hub_profile_samples"] <= 43
    assert (
        preview.metadata["hub_conformal_bounds"]
        == full.metadata["hub_conformal_bounds"]
    )
    assert_array_equal(preview.hub_profile_zr[[0, -1]], full.hub_profile_zr[[0, -1]])


def test_preview_packet_keeps_revision_and_authoritative_fingerprint(config):
    graphs = model.evaluate(config, 11, include_viewer=False)
    packet = model.preview(graphs["config"], 11)
    assert packet["valid"], packet.get("error")
    assert packet["revision"] == 11
    assert packet["fingerprint"] == graphs["fingerprint"]
    assert packet["viewer"]["fingerprint"] == graphs["fingerprint"]
