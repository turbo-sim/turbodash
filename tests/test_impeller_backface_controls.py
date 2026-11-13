"""Backface handles change physical dimensions without a full drag rebuild."""

from copy import deepcopy

import numpy as np
from numpy.testing import assert_allclose
import pytest

from turbodash.apps.app_impeller import controls, model, wall_handles, walls
from turbodash.apps.app_impeller.app import create_app


@pytest.fixture(scope="module")
def geometry():
    config = model.default_config()
    radius = config["dimensions"]["outlet_radius"]
    config["disk"].update(
        back_thickness_m=0.03 * radius,
        backface_center_depth_m=0.11 * radius,
        backface_transition_radius_m=0.5 * radius,
    )
    config["numerics"].update(
        streamwise_points=41, spanwise_points=3, integration_points=301
    )
    return model.validate_config(config)


def test_accepted_backface_handles_match_the_physical_parameters(geometry):
    scene = wall_handles.backface_scene(geometry.config, geometry._app_disk)
    context = scene["backface_context"]
    handles = scene["backface_handles"]
    assert [item["path"] for item in handles] == [
        "disk.back_thickness_m",
        "disk.backface_center_depth_m",
        "disk.backface_transition_radius_m",
    ]
    assert [item["direction"] for item in handles] == [
        [1.0, 0.0],
        [1.0, 0.0],
        [0.0, 1.0],
    ]
    assert all(item["panel"] == "row" for item in handles)
    settings = geometry.config["disk"]
    anchor = context["hub_reference_z_m"]
    assert_allclose(
        handles[0]["position"],
        1000
        * np.array(
            [
                anchor + settings["back_thickness_m"],
                0.5
                * (
                    context["outer_radius_m"] + settings["backface_transition_radius_m"]
                ),
            ]
        ),
    )
    assert_allclose(
        handles[1]["position"],
        1000
        * np.array(
            [anchor + settings["backface_center_depth_m"], context["bore_radius_m"]]
        ),
    )
    assert_allclose(
        handles[2]["position"],
        1000
        * np.array(
            [
                anchor + settings["back_thickness_m"],
                settings["backface_transition_radius_m"],
            ]
        ),
    )


@pytest.mark.parametrize("index", [0, 1, 2])
def test_backface_drag_changes_only_its_dimension_and_preserves_the_front(
    geometry, index
):
    source = deepcopy(geometry.config)
    scene = wall_handles.backface_scene(source, geometry._app_disk)
    handle = scene["backface_handles"][index]
    position = np.asarray(handle["position"]) + np.array([7.0, 9.0])
    candidate, preview = wall_handles.backface_preview(
        source, position, index=index, context=scene["backface_context"]
    )
    changed = handle["path"].split(".")[1]
    expected = deepcopy(source)
    expected["disk"][changed] += 0.009 if index == 2 else 0.007
    assert candidate["disk"][changed] == pytest.approx(
        expected["disk"][changed], abs=1e-15
    )
    expected["disk"][changed] = candidate["disk"][changed]
    assert candidate == expected
    assert source == geometry.config
    front = np.asarray(scene["backface_context"]["front_boundary_zr_m"])
    assert_allclose(np.asarray(preview["profile"])[: len(front)], 1000 * front, atol=0)
    assert np.isfinite(preview["curve"]).all()
    assert preview["profile"] != scene["profile"]


def test_backend_drag_preview_reuses_context_without_building_blade_or_disk(
    geometry, monkeypatch
):
    app = create_app(geometry.config)
    overlay = walls.overlay_data(geometry, geometry._app_disk, 0)
    handle = overlay["backface_handles"][0]
    position = np.asarray(handle["position"]) + [5.0, 0.0]

    def forbidden(*args, **kwargs):
        raise AssertionError("A backface drag must only sample its rear profile")

    monkeypatch.setattr(model, "validate_config", forbidden)
    monkeypatch.setattr(model, "build_impeller", forbidden)
    monkeypatch.setattr(walls._ChannelModel, "build_geometry", forbidden)
    from turbodash.geometry.impeller import disk

    monkeypatch.setattr(disk, "build_disk", forbidden)
    monkeypatch.setattr(disk, "_revolve_profile", forbidden)
    response = app.server.test_client().post(
        "/_impeller_walls/parameter",
        json={
            "config": geometry.config,
            "identity": walls.identity(geometry.config),
            "name": "backface",
            "index": 0,
            "position": position.tolist(),
            "mode": "reach",
            "backface_context": overlay["backface_context"],
            "preview_only": True,
        },
    )
    assert response.status_code == 200, response.json
    packet = response.json
    assert set(packet["curves"]) == {"backface"}
    assert packet["patches"][0]["faces"]
    assert packet["patches"][0]["vertices"] != overlay["patches"][0]["vertices"]
    assert packet["control_values"]["disk.back_thickness_m"] == pytest.approx(
        handle["value"] + 5
    )
    assert packet["source_control_values"]["disk.back_thickness_m"] == pytest.approx(
        handle["value"]
    )
    assert packet["config"]["sections"] == geometry.config["sections"]


@pytest.mark.parametrize(
    "index,position",
    [(0, [-1000, 0]), (1, [-1500, 0]), (2, [0, -1000]), (2, [0, 2000])],
)
def test_backface_preview_keeps_exploratory_crossed_shapes_editable(
    geometry, index, position
):
    scene = wall_handles.backface_scene(geometry.config, geometry._app_disk)
    candidate, preview = wall_handles.backface_preview(
        geometry.config, position, index=index, context=scene["backface_context"]
    )
    assert np.isfinite(preview["curve"]).all()
    assert np.isfinite(preview["profile"]).all()


def test_legacy_field_fallbacks_do_not_change_configuration(geometry):
    config = deepcopy(geometry.config)
    config["disk"].pop("backface_center_depth_m")
    config["disk"].pop("backface_transition_radius_m")
    before = deepcopy(config)
    assert (
        controls.get_value(config, "disk.backface_center_depth_m")
        == config["disk"]["back_thickness_m"]
    )
    assert (
        controls.get_value(config, "disk.backface_transition_radius_m")
        == 0.5 * config["dimensions"]["outlet_radius"]
    )
    assert config == before
