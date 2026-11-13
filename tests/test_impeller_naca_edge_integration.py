"""Rounded NACA edges retain closed geometry, truthful handles and previews."""

from copy import deepcopy
import struct
from types import SimpleNamespace

import numpy as np
from numpy.testing import assert_allclose
import pytest

from turbodash.apps.app_impeller import model, plots, thickness_handles, viewer
from turbodash.geometry.blade_parametrization.thickness_models import (
    full_thickness,
    rounded_edge_data,
)
from turbodash.geometry.impeller import build_impeller
from turbodash.geometry.impeller.geometry import thickness_context
from turbodash.geometry.impeller.output import (
    blade_surface,
    export_geometry,
    row_surface,
)


@pytest.fixture
def config():
    config = model.default_config()
    config["blade_count"] = 4
    config["numerics"].update(
        streamwise_points=41, spanwise_points=5, integration_points=501
    )
    for section in config["sections"]:
        section["thickness"].update(
            family="naca",
            trailing_edge_shape="rounded",
            leading_edge_radius_m=0.0002,
            maximum_thickness_m=0.006,
            maximum_thickness_location=0.3,
            trailing_edge_thickness_m=0.001,
            trailing_edge_wedge_angle_deg=6.0,
            specification="dimensional",
        )
    return config


@pytest.mark.parametrize("shape", ["cut_off", "rounded"])
def test_both_naca_edges_produce_closed_surfaces_and_viewer_ring_topology(
    config, shape
):
    for section in config["sections"]:
        section["thickness"]["trailing_edge_shape"] = shape
    geometry = model.validate_config(config)
    mesh = blade_surface(geometry)
    quality = mesh.quality()
    assert quality["closed"]
    assert quality["orientation_conflicts"] == quality["degenerate_triangles"] == 0
    assert mesh.signed_volume > 0
    display = viewer._display_geometry(geometry)
    packet = viewer.payload(geometry, disk=geometry._app_disk)
    ring = 2 * len(display.u) - (2 if shape == "rounded" else 1)
    assert packet["blade"]["sample_grid"]["ring_size"] == ring
    assert np.asarray(packet["edges"]["hub"]).shape == (ring + 1, 3)
    if shape == "rounded":
        assert_allclose(geometry.plus[:, -1], geometry.minus[:, -1], atol=0)
    else:
        assert (
            np.linalg.norm(geometry.plus[:, -1] - geometry.minus[:, -1], axis=1).min()
            > 0
        )


def test_rounded_trailing_handle_edits_connection_thickness_in_python(config):
    descriptors = thickness_handles.descriptors(config)
    handle = next(
        item for item in descriptors["hub"]["handles"] if item["kind"] == "trailing"
    )
    context = descriptors["hub"]["context"]
    parameters = config["sections"][0]["thickness"]
    junction = rounded_edge_data(parameters, **context)["junction_location"]
    assert_allclose(handle["position"], [junction, 1.0], atol=1e-12)
    assert full_thickness(junction, parameters, **context) == pytest.approx(0.001)
    assert full_thickness(1.0, parameters, **context) == 0.001
    changed = thickness_handles.edit(config, "hub", handle["index"], [junction, 1.5])
    assert changed["sections"][0]["thickness"]["trailing_edge_thickness_m"] == 0.0015
    assert changed["sections"][-1] == config["sections"][-1]
    preview = thickness_handles.preview(changed)
    point = next(
        item
        for item in preview["sections"]["hub"]["handles"]
        if item["kind"] == "trailing"
    )
    curve = np.asarray(preview["curves"]["hub"])
    assert point["position"][0] == junction == 1
    assert_allclose(point["position"][1], 1.5, atol=1e-12)
    assert np.min(np.abs(curve[:, 0] - point["position"][0])) < 1e-12
    assert curve[-1, 1] == 0


def test_rounded_profile_keeps_shared_tip_and_splitter_surface(config):
    config["construction"].update(splitters=True, splitter_length_fraction=0.65)
    geometry = model.validate_config(config)
    packet = plots.profile_section_data(geometry, 0.37)
    assert packet["blade_count"] == 8
    for key, family in (("section", geometry), ("splitter", geometry.splitter)):
        control = family._section_interpolator(0.37)
        sampled = plots._profile_section(
            family, SimpleNamespace(parameters=control), 601
        )
        mapping = sampled.mapping
        junction = rounded_edge_data(
            control["thickness"], **thickness_context(mapping, control)
        )["junction_location"]
        assert np.min(np.abs(sampled.u - junction)) < 1e-12
        assert_allclose(sampled.plus[-1], sampled.minus[-1], atol=0)
        curve = np.asarray(packet["curves"][key]["cartesian"]) / 1000
        assert_allclose(curve[0], curve[-1], atol=0)
        # A closed round seam is represented once; no artificial cut-face edge.
        assert (
            np.count_nonzero(np.linalg.norm(curve - sampled.plus[-1], axis=1) < 1e-13)
            == 1
        )
        surface = blade_surface(family)
        assert surface.quality()["closed"]
    assert row_surface(geometry).quality()["closed"]
    payload = viewer.payload(geometry, disk=geometry._app_disk)
    short = viewer._display_geometry(geometry.splitter)
    assert payload["splitter"]["sample_grid"]["ring_size"] == 2 * len(short.u) - 2


@pytest.mark.parametrize("other", ["cut_off", "denton"])
def test_mixed_section_edges_remain_closed_and_truthful_in_viewer(config, other):
    if other == "denton":
        config["sections"][-1]["thickness"] = deepcopy(
            model.default_config(model.DEFAULT_CASE)["sections"][-1]["thickness"]
        )
    else:
        config["sections"][-1]["thickness"]["trailing_edge_shape"] = "cut_off"
    geometry = model.validate_config(config)
    assert np.isfinite(geometry.plus).all()
    surface = blade_surface(geometry)
    assert surface.quality()["closed"]
    assert surface.quality()["degenerate_triangles"] == 0
    display = viewer._display_geometry(geometry)
    payload = viewer.payload(geometry, disk=geometry._app_disk)
    # App ingress uses one shared family and trailing-edge treatment.
    ring = 2 * len(display.u) - 2
    assert payload["blade"]["sample_grid"]["ring_size"] == ring


def test_rounded_geometry_export_writes_the_actual_closed_surface(config, tmp_path):
    geometry = build_impeller(config)
    manifest = export_geometry(
        geometry, tmp_path, write_html=False, disk_options={"angular_samples": 48}
    )
    arrays = np.load(tmp_path / manifest["files"]["surface_arrays"])
    assert_allclose(arrays["plus"], geometry.plus, atol=0)
    assert_allclose(arrays["minus"], geometry.minus, atol=0)
    binary = (tmp_path / manifest["files"]["blade_surface"]).read_bytes()
    assert struct.unpack("<I", binary[80:84])[0] == len(blade_surface(geometry).faces)
    assert manifest["fluid_domain_watertight"] is False


def test_rounded_printable_rotor_includes_main_and_splitter_families(config):
    pytest.importorskip("manifold3d")
    from turbodash.geometry.impeller.printing import build_printable_impeller

    config["construction"].update(splitters=True, splitter_length_fraction=0.65)
    geometry = build_impeller(config)
    printable = build_printable_impeller(geometry)
    assert printable.metadata["total_blade_count"] == 8
    assert printable.metadata["surface_quality"]["closed"]
    assert printable.metadata["surface_quality"]["connected_components"] == 1


def test_free_angle_coefficients_use_display_extrapolation_without_extending_geometry(
    config,
):
    for section in config["sections"]:
        section["camberline"].update(
            family="quartic_bezier",
            control_1_location=-20.0,
            control_2_location=0.5,
            control_3_location=20.0,
        )
    geometry = model.validate_config(config)
    figures = plots.build_figures(geometry)
    editor = figures["angles"].layout.meta["angle_editor"]
    controls = [
        trace
        for trace in figures["angles"].data
        if (trace.meta or {}).get("kind") == "angle_controls"
    ]
    assert len(controls) == 2
    for trace, name in zip(controls, ("hub", "shroud")):
        table = editor["maps"][name]
        locations = np.asarray(trace.meta["coordinates"]["m_prime_normalized"])
        assert locations[1] == pytest.approx(-20, abs=1e-10)
        assert locations[-2] == pytest.approx(20, abs=1e-10)
        for key in ("m_prime", "m", "m_normalized"):
            expected = plots._control_coordinates(table, locations)[key]
            assert_allclose(trace.meta["coordinates"][key], expected, atol=0)
