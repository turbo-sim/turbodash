"""Polar wall editing and exact nose controls retain the engineering geometry."""

from copy import deepcopy

import numpy as np
from numpy.testing import assert_allclose
import pytest

from turbodash.apps.app_impeller import model, wall_handles, walls


@pytest.fixture
def config():
    return model.default_config(model.DEFAULT_CASE)


def descriptor(config, wall, index):
    return next(
        item
        for item in wall_handles.descriptors(config)[wall]
        if item["index"] == index
    )


def test_all_seven_control_points_include_saved_refinements(config):
    config["control_point_displacements"] = {
        "hub": {"2": [0.001, -0.002], "3": [0.002, 0.001]}
    }
    points = wall_handles.control_points(config)
    _, channel, _, _ = walls._ChannelModel.build_geometry(config)
    assert set(points) == {"hub", "shroud"}
    for name in points:
        assert np.shape(points[name]) == (7, 2)
        assert_allclose(
            points[name], 1000 * getattr(channel, name).as_bspline().c, atol=1e-13
        )


@pytest.mark.parametrize("name", ["hub", "shroud"])
@pytest.mark.parametrize("index,end,angle", [(1, "inlet", 15.0), (5, "outlet", 75.0)])
def test_angle_edit_preserves_reach_and_rebuilds_the_exact_tangent(
    config, name, index, end, angle
):
    config[name][f"{end}_angle_deg"] = None
    before = deepcopy(config)
    handle = descriptor(config, name, index)
    assert handle["angle_deg"] == config["dimensions"][f"{end}_flow_angle_deg"]
    assert handle["angle_path"] == f"{name}.{end}_angle_deg"
    assert handle["end"] == end
    candidate = wall_handles.edit(
        config, name, index, handle["position"], mode="angle", angle_deg=angle
    )
    assert config == before
    assert candidate[name][f"{end}_angle_deg"] == angle
    assert (
        candidate[name][f"{end}_tangent_length_m"]
        == before[name][f"{end}_tangent_length_m"]
    )
    other = "shroud" if name == "hub" else "hub"
    assert candidate[other] == before[other]
    changed = descriptor(candidate, name, index)
    direction = np.array([np.cos(np.deg2rad(angle)), np.sin(np.deg2rad(angle))])
    arm = np.asarray(changed["position"]) - np.asarray(changed["pivot"])
    if index == 5:
        arm *= -1
    assert_allclose(arm / np.linalg.norm(arm), direction, atol=1e-13)
    assert_allclose(changed["direction"], direction, atol=1e-13)
    assert np.linalg.norm(arm) == pytest.approx(
        1000 * before[name][f"{end}_tangent_length_m"]
    )


@pytest.mark.parametrize("angle", [True, float("nan"), float("inf")])
def test_invalid_angle_edit_is_rejected_without_mutating_config(config, angle):
    before = deepcopy(config)
    with pytest.raises(ValueError):
        wall_handles.edit(
            config,
            "hub",
            1,
            descriptor(config, "hub", 1)["position"],
            mode="angle",
            angle_deg=angle,
        )
    assert config == before


@pytest.mark.parametrize("index", [0, 3, 6])
def test_angles_apply_only_to_tangent_handles(config, index):
    with pytest.raises(ValueError, match="Angular editing"):
        wall_handles.edit(
            config,
            "hub",
            index,
            descriptor(config, "hub", index)["position"],
            mode="angle",
            angle_deg=10,
        )


def test_exact_nose_descriptor_includes_blade_root_extension(config):
    config["blade_edges"]["leading_hub"] = 0.0
    geometry = model.validate_config(config)
    disk = geometry._app_disk
    handle = wall_handles.nose_descriptor(geometry.config, disk)
    assert handle["kind"] == "nose" and handle["path"] == "disk.nose_length_m"
    assert handle["direction"] == [-1.0, 0.0]
    assert_allclose(handle["position"], 1000 * disk.nose_profile_zr[0], atol=1e-12)
    assert disk.hub_profile_zr[0, 0] < geometry.channel.hub.start[0]
    assert handle["value"] == 1000 * config["disk"]["nose_length_m"]


def test_nose_length_edit_uses_axial_displacement_and_full_validation(config):
    geometry = model.validate_config(config)
    handle = wall_handles.nose_descriptor(geometry.config, geometry._app_disk)
    candidate = wall_handles.edit(
        config, "nose", 0, np.asarray(handle["position"]) + [-4.0, 19.0]
    )
    assert candidate["disk"]["nose_length_m"] == pytest.approx(
        config["disk"]["nose_length_m"] + 0.004
    )
    for name in (
        "dimensions",
        "hub",
        "shroud",
        "sections",
        "control_point_displacements",
    ):
        assert candidate[name] == config[name]
    updated = model.validate_config(candidate)
    changed = wall_handles.nose_descriptor(updated.config, updated._app_disk)
    assert_allclose(
        changed["position"], np.asarray(handle["position"]) + [-4.0, 0.0], atol=1e-12
    )
    with pytest.raises(ValueError, match="nonnegative"):
        wall_handles.edit(
            config, "nose", 0, np.asarray(handle["position"]) + [handle["value"] + 1, 0]
        )


def test_bored_disk_has_no_nose_handle(config):
    config["disk"].update(nose_length_m=0.0, bore_radius_m=0.01)
    geometry = model.validate_config(config)
    assert wall_handles.nose_descriptor(geometry.config, geometry._app_disk) is None
    with pytest.raises(ValueError, match="solid centre"):
        wall_handles.edit(config, "nose", 0, [0.0, 0.0])


def test_nose_and_angle_changes_follow_existing_commit_validation(config):
    angle = walls.apply_commit(
        config,
        {
            "identity": walls.identity(config),
            "parameter_edit": {
                "name": "hub",
                "index": 1,
                "position": descriptor(config, "hub", 1)["position"],
                "mode": "angle",
                "angle_deg": 12.0,
            },
        },
    )
    assert angle["hub"]["inlet_angle_deg"] == 12
    geometry = model.validate_config(config)
    nose = wall_handles.nose_descriptor(geometry.config, geometry._app_disk)
    candidate = walls.apply_commit(
        config,
        {
            "identity": walls.identity(config),
            "parameter_edit": {
                "name": "nose",
                "index": 0,
                "position": np.asarray(nose["position"]) + [-2, 0],
            },
        },
    )
    assert candidate["disk"]["nose_length_m"] == pytest.approx(
        config["disk"]["nose_length_m"] + 0.002
    )


def test_scene_and_preview_publish_all_points_and_exact_nose(config):
    from turbodash.apps.app_impeller.app import create_app

    app = create_app(config)
    client = app.server.test_client()
    scene = walls.make_scene(config)
    assert scene["wall_control_points"] == wall_handles.control_points(config)
    response = client.post(
        "/_impeller_walls/parameter",
        json={
            "config": config,
            "identity": walls.identity(config),
            "name": "hub",
            "index": 1,
            "position": descriptor(config, "hub", 1)["position"],
            "mode": "angle",
            "angle_deg": 10,
            "preview_only": True,
        },
    )
    assert response.status_code == 200
    packet = response.get_json()
    assert packet["wall_control_points"] == wall_handles.control_points(
        packet["config"]
    )
    assert (
        next(item for item in packet["parameter_handles"]["hub"] if item["index"] == 1)[
            "angle_deg"
        ]
        == 10
    )
    geometry = model.validate_config(config)
    nose = wall_handles.nose_descriptor(geometry.config, geometry._app_disk)
    response = client.post(
        "/_impeller_walls/parameter",
        json={
            "config": config,
            "identity": walls.identity(config),
            "name": "nose",
            "index": 0,
            "position": (np.asarray(nose["position"]) + [-2, 0]).tolist(),
            "preview_only": True,
        },
    )
    assert response.status_code == 200
    packet = response.get_json()
    assert packet["config"]["disk"]["nose_length_m"] == pytest.approx(
        config["disk"]["nose_length_m"] + 0.002
    )
    assert_allclose(
        packet["curves"]["nose"][0], packet["nose_handle"]["position"], atol=1e-12
    )


@pytest.mark.parametrize("include_disk", [False, True])
def test_wall_restore_accepts_legacy_and_new_disk_snapshots(config, include_disk):
    groups = ["dimensions", "hub", "shroud", "control_point_displacements"]
    if include_disk:
        groups.append("disk")
    snapshot = {name: deepcopy(config[name]) for name in groups}
    if include_disk:
        snapshot["disk"]["nose_length_m"] += 0.001
    candidate = walls.apply_commit(
        config, {"identity": walls.identity(config), "wall_restore": snapshot}
    )
    assert candidate["disk"]["nose_length_m"] == pytest.approx(
        config["disk"]["nose_length_m"] + (0.001 if include_disk else 0)
    )


def test_disk_edits_invalidate_editor_identity(config):
    changed = deepcopy(config)
    changed["disk"]["nose_length_m"] += 0.001
    assert walls.identity(changed) != walls.identity(config)


@pytest.mark.parametrize("index", [False, True, 2, "0"])
def test_nose_handle_rejects_malformed_indices(config, index):
    with pytest.raises(ValueError, match="axial nose"):
        wall_handles.edit(config, "nose", index, [0, 0])


@pytest.mark.parametrize("angle", [-90.0, 180.0, 240.0])
def test_finite_angles_are_not_rejected_for_channel_feasibility(config, angle):
    handle = descriptor(config, "hub", 1)
    candidate = wall_handles.edit(
        config, "hub", 1, handle["position"], mode="angle", angle_deg=angle
    )
    assert candidate["hub"]["inlet_angle_deg"] == angle
    assert np.isfinite(wall_handles.control_points(candidate)["hub"]).all()


def test_nose_preview_uses_exact_python_cap_without_rebuilding_blade(
    config, monkeypatch
):
    from dash import Dash

    geometry = model.validate_config(config)
    context = wall_handles.nose_descriptor(geometry.config, geometry._app_disk)
    target = np.asarray(context["position"]) + [-2, 0]
    expected_config = deepcopy(geometry.config)
    expected_config["disk"]["nose_tip_radius_m"] = context["nose_tip_radius_m"]
    expected_config["disk"]["nose_length_m"] += 0.002
    expected = model.validate_config(expected_config)
    app = Dash(__name__)
    app.layout = walls.register(app, geometry.config)

    def forbidden(*args, **kwargs):
        pytest.fail("Nose drag must not rebuild blade/disk geometry")

    monkeypatch.setattr(model, "validate_config", forbidden)
    response = app.server.test_client().post(
        "/_impeller_walls/parameter",
        json={
            "config": geometry.config,
            "identity": walls.identity(geometry.config),
            "name": "nose",
            "index": 0,
            "position": target.tolist(),
            "nose_handle": context,
            "preview_only": True,
        },
    )
    assert response.status_code == 200, response.get_json()
    packet = response.get_json()
    assert_allclose(
        packet["curves"]["nose"], 1000 * expected._app_disk.nose_profile_zr, atol=1e-12
    )
    assert_allclose(packet["nose_handle"]["position"], target, atol=1e-12)
    committed = walls.apply_commit(
        geometry.config,
        {
            "identity": walls.identity(geometry.config),
            "parameter_edit": {
                "name": "nose",
                "index": 0,
                "position": target.tolist(),
                "nose_handle": context,
            },
        },
    )
    assert committed == packet["config"]


@pytest.mark.parametrize("family", ["ellipse", "cubic_bezier", "quintic_bezier", "smooth_bezier"])
def test_tip_radius_drag_and_keyboard_match_full_python_nose(
    config, family, monkeypatch
):
    from dash import Dash

    config["meridional_family"] = family
    geometry = model.validate_config(config)
    source = deepcopy(geometry.config)
    scene = wall_handles.nose_scene(source, geometry._app_disk)
    context, radius_handle = scene["nose_handles"]
    assert [item["path"] for item in scene["nose_handles"]] == [
        "disk.nose_length_m",
        "disk.nose_tip_radius_m",
    ]
    assert_allclose(
        scene["nose_control_points"],
        1000 * np.asarray(geometry._app_disk.metadata["nose_control_points_zr_m"]),
    )
    assert_allclose(radius_handle["position"], scene["nose_control_points"][1])
    target = np.asarray(radius_handle["position"]) + [11.0, -1.0]
    expected_config = wall_handles.edit(source, "nose", 1, target, nose_handle=context)
    assert expected_config["disk"]["nose_tip_radius_m"] < context["nose_tip_radius_m"]
    assert expected_config["disk"]["nose_length_m"] == source["disk"]["nose_length_m"]
    expected = model.validate_config(expected_config)
    app = Dash(__name__)
    app.layout = walls.register(app, source)

    def forbidden(*args, **kwargs):
        pytest.fail("Nose radius drag must not rebuild blade/disk geometry")

    monkeypatch.setattr(model, "validate_config", forbidden)
    payload = {
        "config": source,
        "identity": walls.identity(source),
        "name": "nose",
        "index": 1,
        "position": target.tolist(),
        "nose_handle": context,
        "preview_only": True,
    }
    response = app.server.test_client().post("/_impeller_walls/parameter", json=payload)
    assert response.status_code == 200, response.get_json()
    packet = response.get_json()
    assert_allclose(
        packet["curves"]["nose"], 1000 * expected._app_disk.nose_profile_zr, atol=1e-12
    )
    assert_allclose(
        packet["nose_handles"][1]["position"][0], radius_handle["position"][0]
    )
    assert packet["control_values"]["disk.nose_tip_radius_m"] == pytest.approx(
        1000 * expected_config["disk"]["nose_tip_radius_m"]
    )
    keyboard = dict(payload, parameter_delta=0.25)
    response = app.server.test_client().post(
        "/_impeller_walls/parameter", json=keyboard
    )
    assert response.status_code == 200, response.get_json()
    keyboard_packet = response.get_json()
    assert keyboard_packet["config"]["disk"]["nose_tip_radius_m"] == pytest.approx(
        context["nose_tip_radius_m"] + 0.00025
    )
    committed = walls.apply_commit(
        source,
        {
            "identity": walls.identity(source),
            "parameter_edit": keyboard,
        },
    )
    assert committed == keyboard_packet["config"]
    assert geometry.config == source


def test_legacy_length_edit_preserves_exact_radius_at_angled_hub_attachment(config):
    config["hub"]["inlet_angle_deg"] = 20.0
    config["blade_edges"]["leading_hub"] = 0.0
    geometry = model.validate_config(config)
    assert "nose_tip_radius_m" not in geometry.config["disk"]
    before = deepcopy(geometry.config)
    disk = geometry._app_disk
    overlay = walls.overlay_data(geometry, disk, 0)
    context = overlay["nose_handle"]
    expected_radius = disk.metadata["nose_tip_radius_m"]
    assert context["nose_tip_radius_m"] == expected_radius
    scene = walls.make_scene(geometry.config, overlay=overlay)
    assert scene["control_values"]["disk.nose_tip_radius_m"] == 1000 * expected_radius
    candidate = wall_handles.edit(
        geometry.config,
        "nose",
        0,
        np.asarray(context["position"]) + [-3.0, 0],
        nose_handle=context,
    )
    assert geometry.config == before
    assert candidate["disk"]["nose_tip_radius_m"] == expected_radius
    updated = model.validate_config(candidate)
    assert updated._app_disk.metadata["nose_tip_radius_m"] == expected_radius


def test_flat_solid_nose_keeps_only_length_handle(config):
    config["disk"]["nose_length_m"] = 0.0
    geometry = model.validate_config(config)
    scene = wall_handles.nose_scene(geometry.config, geometry._app_disk)
    assert len(scene["nose_handles"]) == 1
    assert scene["nose_handles"][0]["path"] == "disk.nose_length_m"
    assert scene["nose_control_points"] == []
    candidate, preview, curve = wall_handles.nose_preview(
        geometry.config,
        np.asarray(scene["nose_handle"]["position"]) + [-10.0, 0],
        context=scene["nose_handle"],
    )
    assert candidate["disk"]["nose_length_m"] == pytest.approx(0.01)
    assert len(preview["nose_handles"]) == 2
    assert np.shape(preview["nose_control_points"]) == (6, 2)
    assert np.isfinite(curve).all()


@pytest.mark.parametrize("radius_factor", [0.6, 1.25, 3.0])
def test_nose_radius_handle_has_no_upper_geometric_limit(config, radius_factor, monkeypatch):
    geometry = model.validate_config(config)
    context = wall_handles.nose_descriptor(geometry.config, geometry._app_disk)
    length = config["disk"]["nose_length_m"]
    hub_radius_mm = context["hub_start"][1]
    target = [context["position"][0], radius_factor * hub_radius_mm]
    candidate = wall_handles.edit_nose(config, target, index=1, context=context)
    assert candidate["disk"]["nose_tip_radius_m"] == pytest.approx(
        16 * (target[1] / 1000) ** 2 / length
    )
    expected = model.validate_config(candidate)
    assert_allclose(expected._app_disk.metadata["nose_control_points_zr_m"][1], np.asarray(target) / 1000)
    assert np.isfinite(expected._app_disk.mesh.vertices).all()
    assert expected.config == candidate

    def unexpected(*args, **kwargs):
        pytest.fail("An unrestricted nose preview must not rebuild the rest of the geometry")

    monkeypatch.setattr(model, "validate_config", unexpected)
    _, scene, curve = wall_handles.nose_preview(config, target, index=1, context=context)
    assert_allclose(scene["nose_control_points"][1], target)
    assert_allclose(curve, 1000 * expected._app_disk.nose_profile_zr, atol=1e-12)
    handle = scene["nose_handles"][1]
    radius = candidate["disk"]["nose_tip_radius_m"]
    assert handle["displacement_per_value"][1] == pytest.approx((target[1] / 1000) / (2 * radius))
