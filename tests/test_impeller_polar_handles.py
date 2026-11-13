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


@pytest.mark.parametrize("angle", [None, True, float("nan"), float("inf")])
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


@pytest.mark.parametrize("index", [False, True, 1, "0"])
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
