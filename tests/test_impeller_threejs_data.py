"""Three.js packets contain real Python geometry, coordinate maps and controls."""

from copy import deepcopy
from types import SimpleNamespace

from flask import Flask
import numpy as np
from numpy.testing import assert_allclose
import pytest
from turbodash.geometry.blade_parametrization.thickness_models import (
    trailing_edge_is_rounded,
)
from turbodash.apps.app_impeller import (
    angle_handles,
    model,
    plots,
    profile_view,
    thickness_controls,
)


@pytest.fixture(scope="module")
def packets():
    config = model.default_config()
    config["numerics"].update(
        streamwise_points=41, spanwise_points=5, integration_points=501
    )
    config = angle_handles.select_family(config, "quartic_bezier", "hub")
    config = thickness_controls.select_family(config, "naca", "hub")
    config = thickness_controls.select_family(config, "denton", "shroud")
    config["sections"][0]["camberline"]["inlet_metal_angle_deg"] = -31.0
    config["sections"][-1]["camberline"]["inlet_metal_angle_deg"] = -61.0
    config["sections"][0]["thickness"]["maximum_thickness_m"] = 0.006
    config["sections"][-1]["thickness"]["maximum_thickness_m"] = 0.0048
    geometry = model.validate_config(config)
    figures = plots.build_figures(geometry, display_points=101, include_stacking=False)
    return geometry, {
        key: fig.layout.meta["geometry_plot"]
        for key, fig in figures.items()
        if "geometry_plot" in (fig.layout.meta or {})
    }


def test_shared_parametrizations_keep_independent_section_numbers(packets):
    geometry, data = packets
    assert data["angles"]["sections"]["hub"]["family"] == "quartic_bezier"
    assert data["angles"]["sections"]["shroud"]["family"] == "quartic_bezier"
    assert data["thickness"]["sections"]["hub"]["family"] == "naca"
    assert data["thickness"]["sections"]["shroud"]["family"] == "naca"
    assert [
        section["camberline"]["inlet_metal_angle_deg"]
        for section in geometry.config["sections"]
    ] == [-31.0, -61.0]
    assert [
        section["thickness"]["maximum_thickness_m"]
        for section in geometry.config["sections"]
    ] == [0.006, 0.0048]
    assert not np.array_equal(geometry.sections[0].beta, geometry.sections[-1].beta)
    assert len(data["thickness"]["sections"]["hub"]["handles"]) == 3
    assert data["thickness"]["sections"]["hub"]["handles"][-1][
        "alternate_path"
    ].endswith("trailing_edge_wedge_angle_deg")


def test_initial_blade_view_contains_only_the_hub_section(packets):
    geometry, data = packets
    packet = data["profiles"]
    assert set(packet["curves"]) == {"section"}
    assert packet["span"] == 0
    assert packet["fingerprint"] == geometry.fingerprint
    assert "mesh" not in packet
    assert packet["curves"]["section"]["label"] == "Blade section"


@pytest.mark.parametrize("span", [0.0, 0.35, 1.0])
def test_local_radius_chart_matches_the_actual_cartesian_profile(packets, span):
    geometry, _ = packets
    section = geometry.section(span)
    packet = plots.profile_section_data(geometry, span)
    assert set(packet["curves"]) == {"section"}
    curve = packet["curves"]["section"]
    xyz = np.asarray(curve["cartesian"]) / 1000
    conformal = np.asarray(curve["conformal"])
    local = np.asarray(curve["local_circumference"])
    radius = np.linalg.norm(xyz[:, :2], axis=1) * 1000
    assert_allclose(local[:, 2], radius, atol=2e-12)
    assert_allclose(local[:, 1], radius * conformal[:, 1], atol=2e-12)
    physical = section.mapping.physical_distance(
        section.mapping.u_from_prime(conformal[:, 0])
    )
    assert_allclose(local[:, 0], physical * 1000, atol=2e-12)
    assert_allclose(conformal[0], conformal[-1], atol=0)
    assert_allclose(xyz[0], section.plus[0], atol=1e-14)
    theta = np.unwrap(np.arctan2(xyz[:, 1], xyz[:, 0]))
    assert_allclose(conformal[:, 1], theta - section.theta[0], atol=2e-14)
    # A rounded endpoint closes once; a cut-off face retains both vertices.
    trailing = np.isclose(
        conformal[:, 0], section.mapping.prime_length, rtol=0, atol=1e-14
    )
    rounded = trailing_edge_is_rounded(section.parameters["thickness"])
    assert trailing.sum() == (1 if rounded else 2)
    expected = [section.plus[-1]] if rounded else [section.plus[-1], section.minus[-1]]
    assert_allclose(xyz[trailing], expected, atol=2e-14)
    assert packet["chord"]["conformal"] == section.mapping.prime_length
    assert packet["chord"]["meridional_mm"] == 1000 * section.mapping.length_m
    assert_allclose(
        packet["x_bounds"]["conformal"],
        np.array([-0.1, 1.1]) * section.mapping.prime_length,
    )
    assert_allclose(
        packet["x_bounds"]["local_circumference"],
        np.array([-0.1, 1.1]) * section.mapping.length_m * 1000,
    )


@pytest.mark.parametrize("span", [0.0, 0.5, 1.0])
@pytest.mark.parametrize("view,axes", [("xy", (0, 1)), ("yz", (1, 2)), ("zx", (2, 0))])
def test_cartesian_instance_bounds_include_only_the_selected_section(
    packets, span, view, axes
):
    geometry, _ = packets
    packet = plots.profile_section_data(geometry, span)
    assert "mesh" not in packet
    vertices = np.asarray(packet["curves"]["section"]["cartesian"])
    low = np.array([np.inf, np.inf])
    high = -low
    for index, values in enumerate(packet["matrices"]):
        matrix = np.asarray(values).reshape((4, 4), order="F")
        assert_allclose(matrix[:3, :3].T @ matrix[:3, :3], np.eye(3), atol=3e-16)
        points = (vertices @ matrix[:3, :3].T)[:, axes]
        low = np.minimum(low, points.min(axis=0))
        high = np.maximum(high, points.max(axis=0))
        assert_allclose(packet["bounds_by_count"][view][index], [low, high], atol=1e-12)
    assert len(packet["matrices"]) == geometry.blade_count
    assert len(packet["offsets"]) == geometry.blade_count
    assert packet["offsets"][0] == 0


@pytest.fixture(scope="module")
def section_client(packets):
    geometry, _ = packets
    # Register only the small view route; no Dash layout or startup build.
    server = Flask(__name__)
    app = SimpleNamespace(
        config=SimpleNamespace(routes_pathname_prefix="/design/"), server=server
    )
    profile_view.register(app)
    return server.test_client(), geometry


def _forbid_rebuild(monkeypatch):
    def forbidden(*args, **kwargs):
        raise AssertionError("Changing the displayed span must not rebuild geometry")

    for name in ("validate_config", "_build_config", "build_impeller", "build_disk"):
        monkeypatch.setattr(model, name, forbidden)


@pytest.mark.parametrize("span", [0.0, 0.5, 1.0])
def test_section_endpoint_uses_only_the_accepted_geometry_cache(
    section_client, monkeypatch, span
):
    client, geometry = section_client
    _forbid_rebuild(monkeypatch)
    response = client.post(
        "/design/_impeller_profiles/section",
        json=dict(config=geometry.config, span=span, fingerprint=geometry.fingerprint),
    )
    assert response.status_code == 200, response.json
    assert response.headers["Cache-Control"] == "no-store"
    packet = response.json
    assert packet["span"] == span
    assert packet["fingerprint"] == geometry.fingerprint
    assert packet["geometry_plot"]["span"] == span
    assert packet["geometry_plot"]["fingerprint"] == geometry.fingerprint
    assert set(packet["geometry_plot"]["curves"]) == {"section"}
    expected = geometry.section(span)
    actual = packet["geometry_plot"]["curves"]["section"]["cartesian"][0]
    assert_allclose(actual, expected.plus[0] * 1000, atol=2e-12)


@pytest.mark.parametrize("span", [None, True, -0.01, 1.01, "0.5", [0.5]])
def test_section_endpoint_rejects_invalid_view_coordinates_without_building(
    section_client, monkeypatch, span
):
    client, geometry = section_client
    _forbid_rebuild(monkeypatch)
    response = client.post(
        "/design/_impeller_profiles/section",
        json=dict(config=geometry.config, span=span),
    )
    assert response.status_code == 400
    assert "finite number from zero to one" in response.json["error"]


@pytest.mark.parametrize("stale", [False, True])
def test_section_endpoint_does_not_build_an_unaccepted_or_stale_design(
    section_client, monkeypatch, stale
):
    client, geometry = section_client
    config = deepcopy(geometry.config)
    fingerprint = geometry.fingerprint
    if stale:
        fingerprint = "stale-fingerprint"
    else:
        config["blade_count"] += 1
    _forbid_rebuild(monkeypatch)
    response = client.post(
        "/design/_impeller_profiles/section",
        json=dict(config=config, span=0.5, fingerprint=fingerprint),
    )
    assert response.status_code == 409
    assert response.json["error"]


def test_completed_cache_snapshots_remain_isolated(packets):
    geometry, _ = packets
    snapshot = model.cached_geometry(geometry.config, geometry.fingerprint)
    snapshot.config["blade_count"] += 1
    snapshot.sections[0].plus[0] += 100
    cached = model.cached_geometry(geometry.config, geometry.fingerprint)
    assert cached.config == geometry.config
    assert_allclose(cached.sections[0].plus, geometry.sections[0].plus, atol=0)
