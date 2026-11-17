"""The geometry inspector exposes two laws and four basic NACA inputs."""

from copy import deepcopy

from turbodash.apps.app_impeller import controls, model
from turbodash.apps.app_impeller.app import create_app


def walk(component):
    yield component
    children = getattr(component, "children", None)
    if isinstance(children, (list, tuple)):
        for child in children:
            yield from walk(child)
    elif children is not None and not isinstance(children, (str, int, float)):
        yield from walk(children)


def test_only_two_angle_and_thickness_choices_are_offered():
    config = model.default_config()
    nodes = list(walk(controls.sidebar(config)))
    by_id = {
        node.id: node for node in nodes if isinstance(getattr(node, "id", None), str)
    }
    assert [item["value"] for item in by_id["impeller-metal-angle-family"].options] == [
        "turning",
        "quartic_bezier",
    ]
    assert [item["value"] for item in by_id["impeller-thickness-family"].options] == [
        "naca",
        "denton",
    ]
    assert by_id["impeller-thickness-family"].value == "naca"
    assert by_id["impeller-naca-trailing-edge-shape"].value == "rounded"
    assert not any(
        spec.get("angle_family") == "cubic_bezier"
        for spec in controls.FIELD_SPECS.values()
    )


def test_loading_a_cutoff_design_retains_its_finish(tmp_path):
    import yaml

    config = model.default_config()
    for section in config["sections"]:
        section["thickness"]["trailing_edge_shape"] = "cut_off"
    saved = tmp_path / "cutoff.yaml"
    saved.write_text(yaml.safe_dump(config), encoding="utf-8")
    loaded = model.default_config(saved)
    assert all(section["thickness"]["trailing_edge_shape"] == "cut_off"
               for section in loaded["sections"])


def test_naca_has_four_basic_numbers_and_an_advanced_wedge():
    config = model.default_config()
    top = controls._thickness_panel(config)
    groups = [
        node
        for node in top
        if getattr(node, "className", None) == "impeller-section-fields"
    ]
    visible = [
        node
        for node in walk(groups[0])
        if isinstance(getattr(node, "id", None), str)
        and node.id.startswith("impeller-thickness-field-")
        and node.style["display"] == "block"
    ]
    assert {node.id.rsplit("-thickness-", 1)[1] for node in visible} == {
        "leading_edge_radius_m",
        "maximum_thickness_m",
        "maximum_thickness_location",
        "trailing_edge_thickness_m",
    }
    advanced = next(
        node
        for node in top
        if getattr(node, "id", None) == "impeller-naca-wedge-controls"
    )
    assert any(getattr(node, "open", None) is False for node in walk(advanced))
    assert any(
        getattr(node, "id", None)
        == {
            "type": "impeller-number",
            "path": "sections.0.thickness.trailing_edge_wedge_angle_deg",
        }
        for node in walk(advanced)
    )


def test_trailing_finish_endpoint_is_shared_and_does_not_rebuild(monkeypatch):
    config = model.default_config()
    config["numerics"].update(
        streamwise_points=41, spanwise_points=3, integration_points=301
    )
    app = create_app(config)
    original = deepcopy(config)

    def forbidden(*args, **kwargs):
        raise AssertionError(
            "Choosing an edge finish must not rebuild geometry before commit"
        )

    monkeypatch.setattr(model, "build_impeller", forbidden)
    monkeypatch.setattr(model, "validate_config", forbidden)
    response = app.server.test_client().post(
        "/_impeller_thickness/trailing_edge",
        json={"config": config, "section": "shroud", "trailing_edge_shape": "rounded"},
    )
    assert response.status_code == 200, response.json
    changed = response.json["config"]
    assert changed["sections"][0]["thickness"]["trailing_edge_shape"] == "rounded"
    for old, new in zip(config["sections"], changed["sections"]):
        assert (
            new["thickness"]["maximum_thickness_m"]
            == old["thickness"]["maximum_thickness_m"]
        )
    assert changed["sections"][-1]["thickness"]["trailing_edge_shape"] == "rounded"
    assert changed["sections"][-1]["camberline"] == config["sections"][-1]["camberline"]
    assert config == original
