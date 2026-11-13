"""Engineering handle edits retain the parameterized channel definition."""

from copy import deepcopy

import numpy as np
from numpy.testing import assert_allclose
import pytest

from turbodash.apps.app_impeller import model, wall_handles, walls


@pytest.fixture
def config():
    return model.default_config(model.DEFAULT_CASE)


def handle(config, name, index):
    return next(
        item
        for item in wall_handles.descriptors(config)[name]
        if item["index"] == index
    )


@pytest.mark.parametrize("name", ["hub", "shroud"])
@pytest.mark.parametrize("angle", [0, 20, -15])
def test_radius_drag_follows_inlet_station_and_matches_sidebar(config, name, angle):
    config["dimensions"]["inlet_flow_angle_deg"] = angle
    descriptor = handle(config, name, 0)
    direction = np.asarray(descriptor["direction"])
    position = np.asarray(descriptor["position"]) + direction * (1.5 / direction[1])
    result = wall_handles.edit(config, name, 0, position)
    expected = deepcopy(config)
    expected["dimensions"][f"inlet_{name}_radius"] += 0.0015
    assert result == walls._ChannelModel.build_geometry(expected)[0]
    assert_allclose(handle(result, name, 0)["position"], position, atol=1e-12)
    if angle:
        other = "shroud" if name == "hub" else "hub"
        assert (
            handle(result, other, 0)["position"][0]
            != handle(config, other, 0)["position"][0]
        )


@pytest.mark.parametrize("name", ["hub", "shroud"])
@pytest.mark.parametrize("index,end", [(1, "inlet"), (5, "outlet")])
def test_tangent_drag_updates_length_and_all_dependent_points(config, name, index, end):
    config[name][f"{end}_angle_deg"] = 15 if end == "inlet" else 75
    config["control_point_displacements"] = {name: {"3": [0.001, -0.002]}}
    config = walls._ChannelModel.build_geometry(config)[0]
    expected = deepcopy(config)
    expected[name][f"{end}_tangent_length_m"] += 0.005
    position = handle(expected, name, index)["position"]
    result = wall_handles.edit(config, name, index, position)
    assert_allclose(
        result[name][f"{end}_tangent_length_m"],
        expected[name][f"{end}_tangent_length_m"],
        atol=1e-14,
    )
    assert result[name][f"{end}_angle_deg"] == expected[name][f"{end}_angle_deg"]
    assert (
        result["control_point_displacements"] == config["control_point_displacements"]
    )
    _, actual_channel, _, _ = walls._ChannelModel.build_geometry(result)
    _, expected_channel, _, _ = walls._ChannelModel.build_geometry(expected)
    assert_allclose(
        getattr(actual_channel, name).as_bspline().c,
        getattr(expected_channel, name).as_bspline().c,
        atol=1e-14,
    )


def test_tangent_handle_inherits_station_angle_and_projects_orthogonal_motion(config):
    config["hub"]["inlet_angle_deg"] = None
    descriptor = handle(config, "hub", 1)
    direction = np.asarray(descriptor["direction"])
    orthogonal = np.array([-direction[1], direction[0]])
    result = wall_handles.edit(
        config, "hub", 1, np.asarray(descriptor["position"]) + orthogonal
    )
    assert (
        result["hub"]["inlet_tangent_length_m"]
        == config["hub"]["inlet_tangent_length_m"]
    )
    assert result["hub"]["inlet_angle_deg"] is None


@pytest.mark.parametrize(
    "name,index",
    [("hub", 0), ("hub", 1), ("shroud", 5), ("hub", 3), ("hub", 6), ("shroud", 6)],
)
def test_noop_retains_exact_configuration(config, name, index):
    assert (
        wall_handles.edit(config, name, index, handle(config, name, index)["position"])
        == config
    )


def test_radius_order_is_unrestricted_but_tangent_length_remains_nonnegative(config):
    before = deepcopy(config)
    position = handle(config, "hub", 0)["position"]
    position[1] = 1000 * config["dimensions"]["inlet_shroud_radius"]
    candidate = wall_handles.edit(config, "hub", 0, position)
    assert candidate["dimensions"]["inlet_hub_radius"] == pytest.approx(
        config["dimensions"]["inlet_shroud_radius"]
    )
    descriptor = handle(config, "hub", 1)
    position = np.asarray(descriptor["position"]) - (
        descriptor["value"] + 0.1
    ) * np.asarray(descriptor["displacement_per_value"])
    with pytest.raises(ValueError, match="tangent_length_m"):
        wall_handles.edit(config, "hub", 1, position)
    assert config == before


@pytest.mark.parametrize(
    "name,index,position",
    [
        ("other", 0, [0, 1]),
        ("hub", 2, [0, 1]),
        ("hub", True, [0, 1]),
        ("hub", 4, [0, 1]),
        ("hub", 0, [np.nan, 1]),
        ("hub", 0, [1, 2, 3]),
    ],
)
def test_malformed_handle_request_is_rejected(config, name, index, position):
    with pytest.raises(ValueError):
        wall_handles.edit(config, name, index, position)


def test_descriptors_identify_all_degrees_of_freedom(config):
    descriptors = wall_handles.descriptors(config)
    for name, handles in descriptors.items():
        assert [item["kind"] for item in handles] == [
            "radius",
            "tangent",
            "bow",
            "tangent",
            "axial" if name == "hub" else "width",
        ]
        assert [item["index"] for item in handles if not item.get("optional")] == [
            0,
            1,
            3,
            5,
            6,
        ]
        for item in handles:
            assert_allclose(np.linalg.norm(item["direction"]), 1)
    assert descriptors["hub"][0]["path"] == "dimensions.inlet_hub_radius"
    assert handle(config, "shroud", 5)["path"] == "shroud.outlet_tangent_length_m"
    assert handle(config, "hub", 6)["path"] == "dimensions.hub_outlet_axial_position"


@pytest.mark.parametrize(
    "name,index",
    [
        ("hub", 0),
        ("shroud", 0),
        ("hub", 1),
        ("shroud", 5),
        ("hub", 6),
        ("shroud", 6),
        ("hub", 3),
        ("shroud", 3),
    ],
)
def test_descriptor_displacement_maps_displayed_parameter_increment(
    config, name, index
):
    descriptor = handle(config, name, index)
    increment = 0.25 if descriptor["unit"] == "mm" else 0.01
    position = np.asarray(descriptor["position"]) + increment * np.asarray(
        descriptor["displacement_per_value"]
    )
    candidate = wall_handles.edit(config, name, index, position)
    assert handle(candidate, name, index)["value"] == pytest.approx(
        descriptor["value"] + increment
    )


def test_parameter_commit_recomputes_current_draft_and_rejects_stale_identity(config):
    descriptor = handle(config, "hub", 0)
    position = np.asarray(descriptor["position"]) + [0, 1]
    commit = {
        "identity": walls.identity(config),
        "parameter_edit": {"name": "hub", "index": 0, "position": position.tolist()},
    }
    current = deepcopy(config)
    current["blade_count"] += 1
    result = walls.apply_commit(current, commit)
    assert result["blade_count"] == current["blade_count"]
    assert result["dimensions"]["inlet_hub_radius"] == pytest.approx(
        config["dimensions"]["inlet_hub_radius"] + 0.001
    )
    current["hub"]["bow"] += 0.001
    with pytest.raises(ValueError, match="Engineering inputs changed"):
        walls.apply_commit(current, commit)


def test_wall_history_restores_only_wall_groups(config):
    original = deepcopy(config)
    edited = wall_handles.edit(
        config, "hub", 0, np.asarray(handle(config, "hub", 0)["position"]) + [0, 1]
    )
    edited["blade_count"] += 1
    snapshot = {
        key: original[key] for key in walls.WALL_IDENTITY_FIELDS if key in original
    }
    restored = walls.apply_commit(
        edited, {"identity": walls.identity(edited), "wall_restore": snapshot}
    )
    assert restored["blade_count"] == edited["blade_count"]
    assert all(
        restored.get(key) == original.get(key) for key in walls.WALL_IDENTITY_FIELDS
    )
    snapshot["blade_count"] = 99
    with pytest.raises(ValueError, match="exactly"):
        walls.apply_commit(
            edited, {"identity": walls.identity(edited), "wall_restore": snapshot}
        )


def test_parameter_endpoint_returns_regenerated_scene_and_rejects_stale_request(config):
    from dash import Dash

    app = Dash(__name__)
    app.layout = walls.register(app, config)
    client = app.server.test_client()
    payload = {
        "config": config,
        "identity": walls.identity(config),
        "name": "hub",
        "index": 0,
        "position": (
            np.asarray(handle(config, "hub", 0)["position"]) + [0, 1]
        ).tolist(),
    }
    response = client.post("/_impeller_walls/parameter", json=payload)
    assert response.status_code == 200
    packet = response.get_json()
    assert packet["scene"]["parameter_handles"]["hub"][0]["value"] == pytest.approx(
        1000 * config["dimensions"]["inlet_hub_radius"] + 1
    )
    assert packet["identity"] == walls.identity(packet["config"])
    assert len(packet["curves"]["hub"]) == 121
    payload["preview_only"] = True
    response = client.post("/_impeller_walls/parameter", json=payload)
    assert response.status_code == 200
    assert "scene" not in response.get_json()
    payload["identity"] = "stale"
    response = client.post("/_impeller_walls/parameter", json=payload)
    assert response.status_code == 400


@pytest.mark.parametrize("angle", [90, 65])
def test_hub_outlet_moves_the_station_axially_and_rebuilds_both_walls(config, angle):
    config["dimensions"]["outlet_flow_angle_deg"] = angle
    config["control_point_displacements"] = {"hub": {"3": [0.001, -0.002]}}
    config, before_channel, _, _ = walls._ChannelModel.build_geometry(config)
    descriptor = handle(config, "hub", 6)
    candidate = wall_handles.edit(
        config, "hub", 6, np.asarray(descriptor["position"]) + [2.5, 9]
    )
    _, channel, _, _ = walls._ChannelModel.build_geometry(candidate)
    assert candidate["dimensions"]["axial_length"] == pytest.approx(
        config["dimensions"]["axial_length"] + 0.0025
    )
    assert (
        candidate["dimensions"]["outlet_width"] == config["dimensions"]["outlet_width"]
    )
    assert (
        candidate["dimensions"]["outlet_radius"]
        == config["dimensions"]["outlet_radius"]
    )
    assert (
        candidate["control_point_displacements"]
        == config["control_point_displacements"]
    )
    for name in ("hub", "shroud"):
        original, actual = getattr(before_channel, name), getattr(channel, name)
        assert_allclose(actual.end - original.end, [0.0025, 0], atol=1e-14)
        assert_allclose(actual.start, original.start, atol=1e-14)
        assert candidate[name] == config[name]
        assert not np.array_equal(actual.as_bspline().c[5], original.as_bspline().c[5])


@pytest.mark.parametrize("angle", [90, 65])
def test_shroud_outlet_width_drag_anchors_hub_and_moves_along_station(config, angle):
    config["dimensions"]["outlet_flow_angle_deg"] = angle
    config, original_channel, _, _ = walls._ChannelModel.build_geometry(config)
    descriptor = handle(config, "shroud", 6)
    normal = np.asarray(descriptor["direction"])
    target = np.asarray(descriptor["position"]) + 2 * normal
    candidate = wall_handles.edit(config, "shroud", 6, target)
    _, channel, _, _ = walls._ChannelModel.build_geometry(candidate)
    assert_allclose(channel.hub.end, original_channel.hub.end, atol=1e-14)
    assert_allclose(1000 * channel.shroud.end, target, atol=1e-12)
    assert candidate["dimensions"]["outlet_width"] == pytest.approx(
        config["dimensions"]["outlet_width"] + 0.002
    )
    assert handle(candidate, "hub", 6)["value"] == pytest.approx(
        handle(config, "hub", 6)["value"]
    )
    for name in ("hub", "shroud"):
        assert candidate[name] == config[name]


@pytest.mark.parametrize("name", ["hub", "shroud"])
def test_bow_handle_moves_curve_midpoint_normal_to_chord_and_retains_refinements(
    config, name
):
    config["control_point_displacements"] = {name: {"2": [0.001, -0.002]}}
    config, original_channel, _, _ = walls._ChannelModel.build_geometry(config)
    descriptor = handle(config, name, 3)
    assert not descriptor.get("optional")
    target = np.asarray(descriptor["position"]) + 0.005 * np.asarray(
        descriptor["displacement_per_value"]
    )
    candidate = wall_handles.edit(config, name, 3, target)
    _, channel, _, _ = walls._ChannelModel.build_geometry(candidate)
    original, actual = getattr(original_channel, name), getattr(channel, name)
    assert candidate[name]["bow"] == pytest.approx(config[name]["bow"] + 0.005)
    assert (
        candidate["control_point_displacements"]
        == config["control_point_displacements"]
    )
    assert_allclose(1000 * actual.point(0.5), target, atol=1e-12)
    assert_allclose(actual.start, original.start, atol=1e-14)
    assert_allclose(actual.end, original.end, atol=1e-14)
    assert_allclose(actual.derivative(0), original.derivative(0), atol=1e-14)
    assert_allclose(actual.derivative(1), original.derivative(1), atol=1e-14)


@pytest.mark.parametrize("width_mm", [0.0, -2.0])
def test_nonpositive_outlet_width_can_be_plotted_without_mutation(config, width_mm):
    before = deepcopy(config)
    descriptor = handle(config, "shroud", 6)
    target = np.asarray(descriptor["position"]) + (
        width_mm - descriptor["value"]
    ) * np.asarray(descriptor["direction"])
    candidate = wall_handles.edit(config, "shroud", 6, target)
    assert candidate["dimensions"]["outlet_width"] == pytest.approx(width_mm / 1000)
    assert_allclose(handle(candidate, "shroud", 6)["position"], target, atol=1e-12)
    assert config == before


@pytest.mark.parametrize("name", ["hub", "shroud"])
@pytest.mark.parametrize("index,end", [(1, "inlet"), (5, "outlet")])
@pytest.mark.parametrize("fraction", [0.005, 1.1])
def test_tangent_handles_accept_positive_reaches_outside_former_limits(
    config, name, index, end, fraction
):
    descriptor = handle(config, name, index)
    target = np.asarray(descriptor["position"]) + (
        fraction - descriptor["value"]
    ) * np.asarray(descriptor["displacement_per_value"])
    candidate = wall_handles.edit(config, name, index, target)
    assert candidate[name][f"{end}_tangent_length_m"] == pytest.approx(fraction / 1000)
    assert handle(candidate, name, index)["value"] == pytest.approx(fraction)
    assert_allclose(handle(candidate, name, index)["position"], target, atol=1e-12)


@pytest.mark.parametrize("name", ["inlet_tangent_fraction", "outlet_tangent_fraction"])
@pytest.mark.parametrize("value", [0.0, -0.001, float("nan"), float("inf")])
def test_tangent_reaches_require_finite_positive_values(name, value):
    from turbodash.geometry.impeller.meridional import WallShape

    with pytest.raises(ValueError):
        WallShape(**{name: value})


def test_app_slider_exposes_physical_length_and_two_diameter_bound(config):
    from turbodash.apps.app_impeller import controls

    descriptor = handle(config, "hub", 1)
    config["hub"]["inlet_tangent_length_m"] = 0.04
    view = controls.control_view(config)
    index = controls.FIELD_PATHS.index("hub.inlet_tangent_length_m")
    assert view["numbers"][index] == 40
    maximum_mm = 1000 * wall_handles.tangent_length_maximum(config)
    assert view["maximums"][index] == pytest.approx(maximum_mm)
    assert descriptor["min"] == 0
    assert descriptor["max"] == pytest.approx(maximum_mm)


@pytest.mark.parametrize(
    "name,index,end",
    [
        ("hub", 1, "inlet"),
        ("hub", 5, "outlet"),
        ("shroud", 1, "inlet"),
        ("shroud", 5, "outlet"),
    ],
)
@pytest.mark.parametrize("scale", [0.25, 1.0, 3.0])
def test_tangent_bound_is_two_outlet_diameters_in_physical_handle_distance(
    config, name, index, end, scale
):
    for key in (
        "inlet_hub_radius",
        "inlet_shroud_radius",
        "outlet_radius",
        "outlet_width",
        "axial_length",
    ):
        config["dimensions"][key] *= scale
    config[name][f"{end}_angle_deg"] = 15 if end == "inlet" else 75
    descriptor = handle(config, name, index)
    distance_per_fraction_mm = np.linalg.norm(descriptor["displacement_per_value"])
    two_diameters_mm = 4000 * config["dimensions"]["outlet_radius"]
    assert descriptor["max"] * distance_per_fraction_mm == pytest.approx(
        two_diameters_mm
    )
    assert descriptor["max"] == pytest.approx(
        1000 * wall_handles.tangent_length_maximum(config, name, end)
    )


@pytest.mark.parametrize(
    "name,index,end",
    [
        ("hub", 1, "inlet"),
        ("hub", 5, "outlet"),
        ("shroud", 1, "inlet"),
        ("shroud", 5, "outlet"),
    ],
)
def test_tangent_edit_rejects_physical_overshoot_before_building_candidate(
    config, monkeypatch, name, index, end
):
    descriptor = handle(config, name, index)
    target_fraction = descriptor["max"] * 1.001
    target = np.asarray(descriptor["position"]) + (
        target_fraction - descriptor["value"]
    ) * np.asarray(descriptor["displacement_per_value"])
    original = wall_handles._geometry
    builds = []

    def build(source):
        builds.append(source)
        return original(source)

    monkeypatch.setattr(wall_handles, "_geometry", build)
    with pytest.raises(ValueError, match="twice the impeller outlet diameter"):
        wall_handles.edit(config, name, index, target)
    assert len(builds) == 1
    assert 1000 * config[name][f"{end}_tangent_length_m"] == descriptor["value"]


@pytest.mark.parametrize(
    "name,end",
    [("hub", "inlet"), ("hub", "outlet"), ("shroud", "inlet"), ("shroud", "outlet")],
)
def test_physical_tangent_limit_validation_is_inclusive(config, name, end):
    config[name][f"{end}_tangent_length_m"] = wall_handles.tangent_length_maximum(
        config, name, end
    )
    wall_handles.validate_tangent_reaches(config)
    config[name][f"{end}_tangent_length_m"] *= 1.001
    with pytest.raises(ValueError, match="twice the impeller outlet diameter"):
        wall_handles.validate_tangent_reaches(config)


def test_tangent_maximum_does_not_build_or_sample_a_wall(config, monkeypatch):
    monkeypatch.setattr(
        wall_handles,
        "_geometry",
        lambda *_: pytest.fail("Maximum must use endpoint data only"),
    )
    assert wall_handles.tangent_maximum(config, "hub", "inlet") > 0


def test_preview_samples_python_walls_without_arclength_or_blade_rebuild(
    config, monkeypatch
):
    from dash import Dash
    from turbodash.geometry.impeller.meridional.curves import WallCurve

    app = Dash(__name__)
    app.layout = walls.register(app, config)
    starting = handle(config, "hub", 3)
    target = np.asarray(starting["position"]) + 0.8 * np.asarray(
        starting["displacement_per_value"]
    )
    original = walls.MeridionalChannel
    builds = []

    def channel(*args, **kwargs):
        result = original(*args, **kwargs)
        builds.append(result)
        return result

    def forbidden(*args, **kwargs):
        pytest.fail("Drag previews must only evaluate wall polynomials")

    monkeypatch.setattr(walls, "MeridionalChannel", channel)
    monkeypatch.setattr(WallCurve, "_build_arclength_map", forbidden)
    monkeypatch.setattr(model, "validate_config", forbidden)
    response = app.server.test_client().post(
        "/_impeller_walls/parameter",
        json={
            "config": config,
            "identity": walls.identity(config),
            "name": "hub",
            "index": 3,
            "position": target.tolist(),
            "preview_only": True,
        },
    )
    assert response.status_code == 200, response.get_json()
    packet = response.get_json()
    assert len(builds) == 2
    assert "scene" not in packet
    assert packet["config"]["hub"]["bow"] == pytest.approx(config["hub"]["bow"] + 0.8)
    for name in ("hub", "shroud"):
        assert_allclose(
            packet["curves"][name],
            1000 * getattr(builds[-1], name).point(np.linspace(0, 1, 121)),
        )
        assert_allclose(
            packet["wall_control_points"][name],
            1000 * getattr(builds[-1], name).as_bspline().c,
        )


def test_preview_returns_python_display_values_for_coupled_station_edit(config):
    from dash import Dash
    from turbodash.apps.app_impeller import controls

    config["dimensions"]["outlet_flow_angle_deg"] = 65
    app = Dash(__name__)
    app.layout = walls.register(app, config)
    start = handle(config, "shroud", 6)
    response = app.server.test_client().post(
        "/_impeller_walls/parameter",
        json={
            "config": config,
            "identity": walls.identity(config),
            "name": "shroud",
            "index": 6,
            "position": (
                np.asarray(start["position"]) + 2 * np.asarray(start["direction"])
            ).tolist(),
            "preview_only": True,
        },
    )
    assert response.status_code == 200
    packet = response.get_json()
    assert packet["control_values"][
        "dimensions.hub_outlet_axial_position"
    ] == pytest.approx(
        1000 * controls.get_value(config, "dimensions.hub_outlet_axial_position")
    )
    assert packet["control_values"]["dimensions.outlet_width"] == pytest.approx(
        start["value"] + 2
    )
    assert packet["source_control_values"]["dimensions.outlet_width"] == pytest.approx(
        start["value"]
    )
    assert (
        packet["control_values"]["dimensions.outlet_radius"]
        != packet["source_control_values"]["dimensions.outlet_radius"]
    )
    for path, value in packet["control_values"].items():
        if value is not None:
            assert (
                packet["control_limits"][path]["min"]
                <= value
                <= packet["control_limits"][path]["max"]
            )


def test_collapsed_wall_preview_has_finite_handles_and_does_not_need_arclength(
    config, monkeypatch
):
    from dash import Dash
    from turbodash.geometry.impeller.meridional.curves import WallCurve

    config["dimensions"].update(
        inlet_hub_radius=config["dimensions"]["outlet_radius"],
        axial_length=0.0,
        outlet_width=0.0,
        inlet_flow_angle_deg=0.0,
        outlet_flow_angle_deg=90.0,
    )
    config["hub"].update(inlet_tangent_length_m=0.0, outlet_tangent_length_m=0.0)
    app = Dash(__name__)
    app.layout = walls.register(app, config)

    def forbidden(*args, **kwargs):
        pytest.fail("Collapsed polynomial preview needs no physical arclength")

    monkeypatch.setattr(WallCurve, "_build_arclength_map", forbidden)
    handle_data = handle(config, "hub", 3)
    assert np.isfinite(handle_data["direction"]).all()
    response = app.server.test_client().post(
        "/_impeller_walls/parameter",
        json={
            "config": config,
            "identity": walls.identity(config),
            "name": "hub",
            "index": 3,
            "position": (np.asarray(handle_data["position"]) + [0, 2]).tolist(),
            "preview_only": True,
        },
    )
    assert response.status_code == 200, response.get_json()
    packet = response.get_json()
    assert np.isfinite(packet["curves"]["hub"]).all()
    assert np.ptp(np.asarray(packet["curves"]["hub"]), axis=0).max() < 1e-10
    for descriptors in packet["parameter_handles"].values():
        for item in descriptors:
            assert np.isfinite(item["direction"]).all()
