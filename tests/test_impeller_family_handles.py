"""The four meridional families expose only their own engineering controls."""

from copy import deepcopy

from dash import Dash
import numpy as np
import pytest
import yaml

from turbodash.apps.app_impeller import model, wall_handles, walls
from turbodash.geometry.impeller import normalize_config


@pytest.fixture
def config():
    return model.default_config()


@pytest.mark.parametrize(
    "family,count,kinds",
    [
        ("ellipse", 2, ["radius", "axial"]),
        ("cubic_bezier", 4, ["radius", "tangent", "tangent", "axial"]),
        ("quintic_bezier", 6, ["radius", "tangent", "tangent", "axial"]),
        ("smooth_bezier", 7, ["radius", "tangent", "bow", "tangent", "axial"]),
    ],
)
def test_selected_family_owns_the_visible_points_and_handles(
    config, family, count, kinds
):
    config["meridional_family"] = family
    descriptors = wall_handles.descriptors(config)
    points = wall_handles.control_points(config)
    for name in ("hub", "shroud"):
        assert np.shape(points[name]) == (count, 2)
        expected = kinds if name == "hub" else [*kinds[:-1], "width"]
        assert [item["kind"] for item in descriptors[name]] == expected
        assert all(not item.get("optional") for item in descriptors[name])


@pytest.mark.parametrize("family", ["cubic_bezier", "quintic_bezier", "smooth_bezier"])
@pytest.mark.parametrize("name", ["hub", "shroud"])
@pytest.mark.parametrize("end", ["inlet", "outlet"])
def test_rotating_tangent_changes_only_its_angle(config, family, name, end):
    config["meridional_family"] = family
    config[name][f"{end}_tangent_length_m"] = 0.0731234567891
    original = deepcopy(config)
    handle = next(
        h for h in wall_handles.descriptors(config)[name] if h.get("end") == end
    )
    candidate = wall_handles.edit(
        config,
        name,
        handle["index"],
        handle["position"],
        mode="angle",
        angle_deg=25 if end == "inlet" else 70,
    )
    expected = deepcopy(original)
    expected[name][f"{end}_angle_deg"] = 25 if end == "inlet" else 70
    assert candidate == normalize_config(expected)
    assert config == original


@pytest.mark.parametrize("family", ["cubic_bezier", "quintic_bezier", "smooth_bezier"])
@pytest.mark.parametrize("end", ["inlet", "outlet"])
def test_dragging_actual_tangent_coefficient_updates_its_length(config, family, end):
    config["meridional_family"] = family
    handle = next(
        h for h in wall_handles.descriptors(config)["hub"] if h.get("end") == end
    )
    target = np.array(handle["position"]) + 0.08 * np.array(
        handle["displacement_per_value"]
    )
    candidate = wall_handles.edit(config, "hub", handle["index"], target)
    assert candidate["hub"][f"{end}_tangent_length_m"] == pytest.approx(
        config["hub"][f"{end}_tangent_length_m"] + 0.00008
    )
    actual = next(
        h for h in wall_handles.descriptors(candidate)["hub"] if h.get("end") == end
    )
    np.testing.assert_allclose(actual["position"], target, atol=1e-12)


@pytest.mark.parametrize("family", ["ellipse", "cubic_bezier", "quintic_bezier", "smooth_bezier"])
def test_outlet_width_handle_keeps_hub_outlet_anchored(config, family):
    config["meridional_family"] = family
    before = wall_handles.descriptors(config)
    handle = before["shroud"][-1]
    candidate = wall_handles.edit(
        config,
        "shroud",
        handle["index"],
        np.array(handle["position"]) + 2 * np.array(handle["direction"]),
    )
    assert candidate["dimensions"]["outlet_width"] == pytest.approx(
        config["dimensions"]["outlet_width"] + 0.002
    )
    np.testing.assert_allclose(
        wall_handles.descriptors(candidate)["hub"][-1]["position"],
        before["hub"][-1]["position"],
        atol=1e-12,
    )


def test_ellipse_ignores_stored_bezier_shape_controls(config):
    config["meridional_family"] = "ellipse"
    _, baseline, _, _ = walls._ChannelModel.build_geometry(config)
    config["hub"].update(
        inlet_angle_deg=45,
        outlet_angle_deg=55,
        inlet_tangent_fraction=1.7,
        outlet_tangent_fraction=0.2,
        bow=0.4,
    )
    config["control_point_displacements"] = {"hub": {"2": [0.3, -0.1]}}
    _, changed, _, _ = walls._ChannelModel.build_geometry(config)
    np.testing.assert_array_equal(
        changed.hub.point(np.linspace(0, 1, 71)),
        baseline.hub.point(np.linspace(0, 1, 71)),
    )
    wall_handles.validate_tangent_reaches(config)


@pytest.mark.parametrize("family", ["ellipse", "cubic_bezier", "quintic_bezier", "smooth_bezier"])
def test_family_is_saved_in_preview_and_yaml(config, family):
    config["meridional_family"] = family
    app = Dash(__name__)
    app.layout = walls.register(app, config)
    handle = wall_handles.descriptors(config)["hub"][0]
    response = app.server.test_client().post(
        "/_impeller_walls/parameter",
        json={
            "config": config,
            "identity": walls.identity(config),
            "name": "hub",
            "index": 0,
            "position": np.array(handle["position"]).tolist(),
            "preview_only": True,
        },
    )
    assert response.status_code == 200, response.json
    candidate = response.json["config"]
    assert candidate["meridional_family"] == family
    text = model.downloadable_yaml({"revision": 3, "config": candidate}, 3)
    assert yaml.safe_load(text)["meridional_family"] == family
    assert normalize_config(yaml.safe_load(text)) == candidate


def test_family_participates_in_wall_identity_and_history(config):
    before = walls.identity(config)
    config["meridional_family"] = "ellipse"
    assert walls.identity(config) != before
    config["meridional_family"] = "cubic_bezier"
    snapshot = {
        key: deepcopy(config[key])
        for key in walls.WALL_IDENTITY_FIELDS
        if key in config
    }
    config["meridional_family"] = "ellipse"
    config["blade_count"] += 1
    restored = walls.apply_commit(
        config, {"identity": walls.identity(config), "wall_restore": snapshot}
    )
    assert restored["meridional_family"] == "cubic_bezier"
    assert restored["blade_count"] == config["blade_count"]


def test_tangent_travel_cap_is_angle_and_family_independent(config):
    config["meridional_family"] = "cubic_bezier"
    cubic = wall_handles.tangent_length_maximum(config, "hub", "inlet")
    config["meridional_family"] = "smooth_bezier"
    config["hub"]["inlet_angle_deg"] = 75
    smooth = wall_handles.tangent_length_maximum(config, "hub", "inlet")
    assert smooth == cubic == 4 * config["dimensions"]["outlet_radius"]
