"""Metal-angle editing evaluates scalar laws and commits independent inputs."""

from copy import deepcopy

import numpy as np
import pytest

from turbodash.apps.app_impeller import angle_handles, controls, model
from turbodash.geometry.impeller.angles import control_points, metal_angle


@pytest.fixture(scope="module")
def config():
    return model.default_config(model.DEFAULT_CASE)


@pytest.mark.parametrize(
    "family,count,kinds",
    [
        ("turning", 0, ["endpoint", "turning", "endpoint"]),
        ("quartic_bezier", 5, ["endpoint", "point", "point", "point", "endpoint"]),
    ],
)
def test_each_angle_family_exposes_its_parameter_controls(config, family, count, kinds):
    candidate = angle_handles.select_family(config, family, "hub")
    candidate = angle_handles.select_family(candidate, family, "shroud")
    result = angle_handles.descriptors(candidate)
    for name in ("hub", "shroud"):
        assert result[name]["family"] == family
        assert len(result[name]["control_points"]) == count
        assert [item["kind"] for item in result[name]["handles"]] == kinds
    assert config["sections"][0]["camberline"].get("family") is None


def test_turning_handle_changes_location_or_concentration_independently(config):
    before = deepcopy(config)
    current = angle_handles.descriptors(config)["hub"]["handles"][1]
    moved = angle_handles.edit(
        config, "hub", 1, [0.73, current["position"][1]], mode="location"
    )
    assert moved["sections"][0]["camberline"]["turning_location"] == 0.73
    assert (
        moved["sections"][0]["camberline"]["turning_concentration"]
        == config["sections"][0]["camberline"]["turning_concentration"]
    )
    concentrated = angle_handles.edit(
        config, "hub", 1, current["position"], mode="concentration", vertical_delta=80
    )
    parameters = concentrated["sections"][0]["camberline"]
    assert parameters["turning_concentration"] == pytest.approx(
        np.e * config["sections"][0]["camberline"]["turning_concentration"]
    )
    assert (
        parameters["turning_location"]
        == config["sections"][0]["camberline"]["turning_location"]
    )
    assert angle_handles.descriptors(concentrated)["hub"]["handles"][1][
        "position"
    ] == pytest.approx(current["position"])
    assert config == before


def test_five_point_drag_preserves_the_other_independent_coordinate(config):
    candidate = angle_handles.select_family(config, "quartic_bezier")
    source = candidate["sections"][0]["camberline"]
    moved = angle_handles.edit(candidate, "hub", 1, [0.8, -20], mode="location")
    changed = moved["sections"][0]["camberline"]
    assert changed["control_1_location"] == 0.8
    assert changed["control_1_angle_deg"] == source["control_1_angle_deg"]
    raised = angle_handles.edit(moved, "hub", 1, [0.2, 105], mode="ordinate")
    changed = raised["sections"][0]["camberline"]
    assert changed["control_1_location"] == 0.8
    assert changed["control_1_angle_deg"] == 105


def test_quartic_point_has_free_ordinate_and_ordered_streamwise_position(config):
    candidate = angle_handles.select_family(config, "quartic_bezier", "shroud")
    moved = angle_handles.edit(candidate, "shroud", 1, [0.9, 20], mode="point")
    parameters = moved["sections"][-1]["camberline"]
    assert parameters["control_1_location"] < parameters["control_2_location"]
    assert parameters["control_1_angle_deg"] == 20
    assert (
        parameters["inlet_metal_angle_deg"]
        == candidate["sections"][-1]["camberline"]["inlet_metal_angle_deg"]
    )
    assert (
        parameters["outlet_metal_angle_deg"]
        == candidate["sections"][-1]["camberline"]["outlet_metal_angle_deg"]
    )
    assert np.isfinite(metal_angle(np.linspace(0, 1, 101), parameters)).all()


@pytest.fixture(scope="module")
def client(config):
    from turbodash.apps.app_impeller.app import create_app

    return create_app(config).server.test_client()


def test_parameter_endpoint_previews_both_laws_without_building_geometry(
    client, config, monkeypatch
):
    def forbidden(*args, **kwargs):
        raise AssertionError("Angle dragging must not build full geometry")

    monkeypatch.setattr(model, "build_impeller", forbidden)
    monkeypatch.setattr(model, "validate_config", forbidden)
    response = client.post(
        "/_impeller_angles/parameter",
        json=dict(
            config=config,
            section="hub",
            index=1,
            position=[0.71, -30],
            mode="location",
            preview_only=True,
        ),
    )
    assert response.status_code == 200, response.json
    packet = response.json
    assert set(packet["curves"]) == {"hub", "shroud"}
    assert packet["config"]["sections"][0]["camberline"]["turning_location"] == 0.71
    assert packet["control_values"]["sections.0.camberline.turning_location"] == 0.71
    assert (
        packet["source_control_values"]["sections.0.camberline.turning_location"]
        == config["sections"][0]["camberline"]["turning_location"]
    )
    assert packet["sections"]["hub"]["family"] == "turning"
    for name, index in (("hub", 0), ("shroud", -1)):
        points = np.asarray(packet["curves"][name])
        assert np.allclose(
            points[:, 1],
            np.rad2deg(
                metal_angle(
                    points[:, 0], packet["config"]["sections"][index]["camberline"]
                )
            ),
        )


def test_family_endpoint_seeds_five_independent_points_without_build(
    client, config, monkeypatch
):
    monkeypatch.setattr(
        model,
        "build_impeller",
        lambda *a, **k: pytest.fail("Family seeding must not build geometry"),
    )
    response = client.post(
        "/_impeller_angles/family",
        json=dict(config=config, family="quartic_bezier", section="shroud"),
    )
    assert response.status_code == 200
    assert all(
        item["camberline"]["family"] == "quartic_bezier"
        for item in response.json["config"]["sections"]
    )
    assert (
        response.json["config"]["sections"][0]["thickness"]
        == config["sections"][0]["thickness"]
    )
    section = response.json["config"]["sections"][-1]
    points = control_points(section["camberline"])
    assert points.shape == (5, 2)
    assert points[:, 0] == pytest.approx([0, 0.25, 0.5, 0.75, 1])
    assert points[1, 1] == points[0, 1]
    assert points[-2, 1] == points[-1, 1]


def test_angle_sidebar_has_one_family_selector_and_only_active_fields(config):
    def walk(node):
        yield node
        children = getattr(node, "children", None)
        if isinstance(children, (tuple, list)):
            for child in children:
                yield from walk(child)
        elif children is not None and not isinstance(children, (str, int, float)):
            yield from walk(children)

    candidate = angle_handles.select_family(config, "quartic_bezier")
    nodes = list(walk(controls.sidebar(candidate)))
    selectors = [
        node
        for node in nodes
        if getattr(node, "id", None) == "impeller-metal-angle-family"
    ]
    assert len(selectors) == 1
    assert [item["value"] for item in selectors[0].options] == [
        "turning",
        "quartic_bezier",
    ]
    interpolation = next(
        node
        for node in nodes
        if getattr(node, "id", None) == "impeller-angle-interpolation"
    )
    assert interpolation.disabled
    wrappers = [
        node
        for node in nodes
        if isinstance(getattr(node, "id", None), str)
        and node.id.startswith("impeller-angle-field-")
    ]
    assert wrappers
    for wrapper in wrappers:
        family = wrapper.to_plotly_json()["props"]["data-angle-family"]
        selected = "quartic_bezier" if "sections-0-" in wrapper.id else "turning"
        assert wrapper.style["display"] == ("block" if family == selected else "none")


def test_loaded_tightly_ordered_control_locations_remain_editable(config):
    candidate = angle_handles.select_family(config, "quartic_bezier")
    parameters = candidate["sections"][0]["camberline"]
    parameters.update(
        control_1_location=0.5 - 1e-8,
        control_2_location=0.5,
        control_3_location=0.5 + 1e-8,
    )
    moved = angle_handles.edit(candidate, "hub", 2, [0.8, -20], mode="point")
    values = moved["sections"][0]["camberline"]
    assert (
        values["control_1_location"]
        < values["control_2_location"]
        < values["control_3_location"]
    )
    assert values["control_2_angle_deg"] == -20
    moved = angle_handles.edit(candidate, "hub", 1, [1.3, -30], mode="location")
    values = moved["sections"][0]["camberline"]
    assert values["control_1_location"] == 1.3
    assert np.isfinite(metal_angle(np.linspace(0, 1, 101), values)).all()


@pytest.mark.parametrize("index,endpoint", [(0, 0.0), (4, 1.0)])
def test_five_point_endpoints_ignore_horizontal_drag_and_have_only_vertical_arrows(
    config, index, endpoint
):
    candidate = angle_handles.select_family(config, "quartic_bezier")
    moved = angle_handles.edit(candidate, "hub", index, [-3.2, -25], mode="point")
    points = control_points(moved["sections"][0]["camberline"])
    assert points[index] == pytest.approx([endpoint, -25])
    handle = angle_handles.descriptors(moved)["hub"]["handles"][index]
    assert set(handle["gestures"]) == {"left"}
    assert handle["gestures"]["left"]["direction"] == [0, 1]


def test_removed_cubic_family_is_not_an_app_selection(client, config):
    response = client.post(
        "/_impeller_angles/family", json={"config": config, "family": "cubic_bezier"}
    )
    assert response.status_code == 400
