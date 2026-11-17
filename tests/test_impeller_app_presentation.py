"""Dimensional display and paired engineering figures for the impeller app."""

from pathlib import Path

import numpy as np
from numpy.testing import assert_allclose
import pytest

from turbodash.apps.app_impeller import controls, plots
from turbodash.geometry.impeller import build_impeller, load_config


def walk(component):
    yield component
    children = getattr(component, "children", None)
    if isinstance(children, (list, tuple)):
        for child in children:
            yield from walk(child)
    elif children is not None and not isinstance(children, (str, int, float)):
        yield from walk(children)


@pytest.fixture(scope="module")
def geometry():
    config = load_config(
        Path(__file__).parents[1]
        / "development/impeller/examples/reversible_impeller_zero_rake.yaml"
    )
    config["numerics"].update(
        streamwise_points=41, spanwise_points=5, integration_points=501
    )
    return build_impeller(config)


def test_control_dimensions_and_exact_typed_value(geometry):
    config = geometry.config
    path = "sections.0.thickness.maximum_thickness_m"
    native = controls.get_value(config, path)
    assert controls.to_display(path, native) == native * 1000
    typed = 4.123456789
    assert controls.from_display(path, typed) == typed / 1000
    assert controls.from_display("blade_count", 19) == 19
    with pytest.raises(ValueError, match="integer"):
        controls.from_display("blade_count", 19.2)
    with pytest.raises(ValueError, match="finite"):
        controls.from_display(path, float("nan"))


def test_shared_hub_shroud_scenes_match_evaluated_sections(geometry):
    scenes = plots.build_scenes(geometry, display_points=None)
    for key in ("angles", "thickness"):
        assert [curve["section"] for curve in scenes[key]["curves"]] == ["hub", "shroud"]
        for curve, section in zip(
            scenes[key]["curves"], (geometry.sections[0], geometry.sections[-1])
        ):
            assert_allclose(
                curve["coordinates"]["m_prime_normalized"], geometry.u, atol=1e-15
            )
            expected = (
                np.degrees(section.beta)
                if key == "angles"
                else section.target_thickness_m * 1000
            )
            assert_allclose(curve["y"], expected, rtol=0, atol=0)
    assert scenes["thickness"]["curves"][1]["color"] == plots.SHROUD_COLOR
    assert set(scenes) == {"angles", "thickness", "profiles", "maps"}


def test_control_batch_covers_each_rendered_field_once(geometry):
    def walk(component):
        yield component
        children = getattr(component, "children", None)
        if children is not None:
            for child in (
                children if isinstance(children, (list, tuple)) else [children]
            ):
                yield from walk(child)

    numeric_paths = []
    dropdowns = {}
    for component in walk(controls.sidebar(geometry.config)):
        identity = getattr(component, "id", None)
        if isinstance(identity, dict) and identity.get("type") == "impeller-number":
            numeric_paths.append(identity["path"])
        elif identity in ("impeller-rake-mode", "impeller-angle-interpolation"):
            dropdowns[identity] = component
    assert len(numeric_paths) == len(set(numeric_paths))
    assert set(numeric_paths) == set(controls.FIELD_PATHS)
    view = controls.control_view(geometry.config)
    disabled = dict(zip(controls.FIELD_PATHS, view["disabled"]))
    assert disabled["sections.-1.stacking_offset_deg"]
    assert not disabled["rake.angle_deg"]
    assert not disabled["sections.0.camberline.turning_location"]
    assert {item["value"] for item in dropdowns["impeller-rake-mode"].options} == {
        "free",
        "trailing_edge",
    }
    assert (
        getattr(dropdowns["impeller-angle-interpolation"], "disabled", False) is False
    )


@pytest.mark.parametrize("angle", [60.0, 90.0])
def test_primary_axial_control_uses_the_hub_outlet_endpoint(geometry, angle):
    dimensions = {**geometry.config["dimensions"], "outlet_flow_angle_deg": angle}
    config = {**geometry.config, "dimensions": dimensions}
    channel_dimensions = type(geometry.channel.dimensions)(**dimensions)
    path = "dimensions.hub_outlet_axial_position"
    assert controls.get_value(config, path) == pytest.approx(
        channel_dimensions.outlet_points[0][0], abs=1e-15
    )
    assert controls.FIELD_SPECS[path]["label"] == "Hub outlet axial position"
    assert "dimensions.axial_length" not in controls.FIELD_SPECS


@pytest.mark.parametrize(
    "family", ["ellipse", "cubic_bezier", "quintic_bezier", "smooth_bezier"]
)
def test_wall_fields_follow_family_and_smooth_bow_is_always_available(geometry, family):
    from copy import deepcopy

    config = deepcopy(geometry.config)
    config["meridional_family"] = family
    config["hub"]["bow"] = config["shroud"]["bow"] = 0
    for wall in ("hub", "shroud"):
        group = controls.group(f"{wall.title()} wall", config)
        assert group.id == f"impeller-{wall}-wall-controls"
        assert group.style["display"] == ("none" if family == "ellipse" else "block")
        assert all(
            getattr(child, "id", None) != f"impeller-{wall}-bow-enabled"
            for child in group.children
        )
        wrapper = next(
            child
            for child in group.children
            if getattr(child, "id", None) == f"impeller-{wall}-bow-controls"
        )
        assert wrapper.style["display"] == (
            "block" if family == "smooth_bezier" else "none"
        )
        assert (
            wrapper.children.to_plotly_json()["props"]["data-parameter"]
            == f"{wall}.bow"
        )


def test_channel_family_dropdown_contains_all_four_options(geometry):
    sidebar = controls.sidebar(geometry.config)
    selector = next(
        child
        for child in walk(sidebar)
        if getattr(child, "className", None)
        == "impeller-select-field impeller-family-selector"
    )
    dropdown = selector.children[1]
    assert dropdown.id == "impeller-meridional-family"
    assert dropdown.value == "smooth_bezier"
    assert [option["value"] for option in dropdown.options] == [
        "ellipse",
        "cubic_bezier",
        "quintic_bezier",
        "smooth_bezier",
    ]


def test_disk_and_refinement_controls_live_only_in_the_sidebar(geometry):
    from collections import Counter
    import json
    from dash import html
    from turbodash.apps.app_impeller import layout

    def walk(component):
        yield component
        children = getattr(component, "children", None)
        if children is not None:
            for child in (
                children if isinstance(children, (list, tuple)) else [children]
            ):
                yield from walk(child)

    app_layout = layout.build_layout(
        geometry.config,
        html.Div(id="native-wall-sentinel"),
        html.Div(id="native-viewer-sentinel"),
    )
    components = list(walk(app_layout))
    sidebar = next(
        item
        for item in components
        if getattr(item, "className", None)
        == "td-sidebar td-blade-modeller impeller-sidebar"
    )
    channel = next(
        item
        for item in components
        if getattr(item, "id", None) == "impeller-channel-panel"
    )
    sidebar_ids = [getattr(item, "id", None) for item in walk(sidebar)]
    channel_ids = [getattr(item, "id", None) for item in walk(channel)]
    moved_ids = ("impeller-disk-settings", "wall-clear")
    for identity in moved_ids:
        assert sidebar_ids.count(identity) == 1
        assert identity not in channel_ids
    disk_group = next(
        item
        for item in walk(sidebar)
        if getattr(item, "id", None) == "impeller-disk-settings"
    )
    assert disk_group.id == "impeller-disk-settings"
    nose_group = next(
        item
        for item in walk(sidebar)
        if getattr(item, "id", None) == "impeller-nose-settings"
    )
    assert nose_group.open is False
    nose_paths = [
        item.id["path"]
        for item in walk(nose_group)
        if isinstance(getattr(item, "id", None), dict)
        and item.id.get("type") == "impeller-number"
    ]
    assert nose_paths == ["disk.nose_length_m", "disk.nose_tip_radius_m"]
    assert sidebar_ids.index("impeller-nose-settings") < sidebar_ids.index(
        "impeller-disk-settings"
    )
    paths = [
        identity["path"]
        for identity in sidebar_ids
        if isinstance(identity, dict) and identity.get("type") == "impeller-number"
    ]
    assert set(paths) == set(controls.FIELD_PATHS)
    assert len(paths) == len(set(paths))
    assert [path for path in paths if path.startswith("disk.")] == [
        path for path in controls.FIELD_PATHS if path.startswith("disk.")
    ]
    identities = [
        json.dumps(getattr(item, "id"), sort_keys=True)
        for item in components
        if getattr(item, "id", None) is not None
    ]
    assert all(count == 1 for count in Counter(identities).values())
    assert "native-wall-sentinel" in channel_ids


def test_nose_length_requires_a_solid_centre(geometry):
    from copy import deepcopy

    config = deepcopy(geometry.config)
    config["disk"]["nose_length_m"] = 0.0
    config["disk"]["bore_radius_m"] = 0.02
    disabled = dict(
        zip(controls.FIELD_PATHS, controls.control_view(config)["disabled"])
    )
    assert disabled["disk.nose_length_m"]
    assert disabled["disk.nose_tip_radius_m"]
    assert not disabled["disk.bore_radius_m"]


def test_cartesian_tangent_lengths_use_millimetres_and_no_proportion_fields(geometry):
    from turbodash.apps.app_impeller.wall_handles import promote_config

    config = promote_config(geometry.config)
    for wall in ("hub", "shroud"):
        for end in ("inlet", "outlet"):
            path = f"{wall}.{end}_tangent_length_m"
            spec = controls.FIELD_SPECS[path]
            assert spec["unit"] == "mm" and spec["scale"] == 1000
            assert spec["min"] == 0.01
            assert controls.to_display(
                path, controls.get_value(config, path)
            ) == pytest.approx(1000 * config[wall][f"{end}_tangent_length_m"])
            assert f"{wall}.{end}_tangent_fraction" not in controls.FIELD_PATHS


def test_default_app_selects_four_point_bezier():
    from turbodash.apps.app_impeller import model

    config = model.default_config()
    assert config["meridional_family"] == "cubic_bezier"
    selector = next(
        child
        for child in walk(controls.sidebar(config))
        if getattr(child, "className", None)
        == "impeller-select-field impeller-family-selector"
    ).children[1]
    assert selector.value == "cubic_bezier"


def test_task_inspector_keeps_blade_count_inside_its_category(geometry):
    sidebar = controls.sidebar(geometry.config)
    top = sidebar.children[0]
    assert top.className == "impeller-inspector-top"
    top_nodes = list(walk(top))
    numeric_paths = [
        node.id["path"]
        for node in top_nodes
        if isinstance(getattr(node, "id", None), dict)
        and node.id.get("type") == "impeller-number"
    ]
    assert numeric_paths == []
    tab_buttons = [node for node in top_nodes if getattr(node, "role", None) == "tab"]
    assert [
        node.to_plotly_json()["props"]["data-inspector-tab"] for node in tab_buttons
    ] == ["blades", "channel", "angles", "thickness", "row"]
    panels = [
        node for node in walk(sidebar) if getattr(node, "role", None) == "tabpanel"
    ]
    assert [node.id for node in panels] == [
        "impeller-inspector-blades",
        "impeller-inspector-channel",
        "impeller-inspector-angles",
        "impeller-inspector-thickness",
        "impeller-inspector-row",
    ]
    for panel, tab in zip(panels, tab_buttons):
        assert panel.to_plotly_json()["props"]["aria-labelledby"] == tab.id
        assert tab.to_plotly_json()["props"]["aria-controls"] == panel.id
    for panel in panels:
        assert panel.style["display"] == ("block" if panel.id.endswith("-channel") else "none")
    blade_paths = [node.id["path"] for node in walk(panels[0])
                   if isinstance(getattr(node, "id", None), dict)
                   and node.id.get("type") == "impeller-number"]
    assert blade_paths == ["blade_count", "construction.splitter_length_fraction"]


def test_single_column_inspector_preserves_independent_hub_shroud_inputs(geometry):
    sidebar = controls.sidebar(geometry.config)
    nodes = list(walk(sidebar))
    assert not any(
        getattr(node, "className", None) == "impeller-paired-row" for node in nodes
    )
    groups = [
        node
        for node in nodes
        if getattr(node, "className", None) == "impeller-section-fields"
    ]
    assert len(groups) == 6
    assert [
        group.to_plotly_json()["props"]["data-control-section"] for group in groups
    ] == ["hub", "shroud"] * 3
    numeric = [
        node.id["path"]
        for node in nodes
        if isinstance(getattr(node, "id", None), dict)
        and node.id.get("type") == "impeller-number"
    ]
    sliders = [
        node.id["path"]
        for node in nodes
        if isinstance(getattr(node, "id", None), dict)
        and node.id.get("type") == "impeller-slider"
    ]
    assert numeric == sliders
    assert set(numeric) == set(controls.FIELD_PATHS)
    assert len(numeric) == len(set(numeric))


def test_advanced_parameters_are_available_under_their_own_task(geometry):
    sidebar = controls.sidebar(geometry.config)
    nodes = list(walk(sidebar))
    advanced = [
        node
        for node in nodes
        if "impeller-inspector-advanced" in (getattr(node, "className", None) or "")
    ]
    assert advanced and all(node.open is False for node in advanced)
    advanced_paths = {
        node.id["path"]
        for group in advanced
        for node in walk(group)
        if isinstance(getattr(node, "id", None), dict)
        and node.id.get("type") == "impeller-number"
    }
    assert {
        "dimensions.inlet_flow_angle_deg",
        "dimensions.outlet_flow_angle_deg",
        "blade_edges.leading_bow",
        "blade_edges.trailing_bow",
        "sections.0.thickness.trailing_edge_wedge_angle_deg",
        "sections.-1.thickness.trailing_edge_wedge_angle_deg",
    } <= advanced_paths
    assert not any(path.endswith(".shape_exponent") for path in advanced_paths)
    compatibility = next(
        node
        for node in nodes
        if getattr(node, "className", None) == "impeller-inspector-compatibility"
    )
    assert compatibility.style["display"] == "none"
    assert not any(
        isinstance(getattr(node, "id", None), dict) for node in walk(compatibility)
    )


def test_family_selectors_are_always_shared_without_mixing_options(geometry):
    nodes = list(walk(controls.sidebar(geometry.config)))
    by_id = {
        node.id: node for node in nodes if isinstance(getattr(node, "id", None), str)
    }
    for kind in ("angle", "thickness"):
        assert f"impeller-{kind}-mixed-families" not in by_id
        assert f"impeller-{kind}-family-advanced" not in by_id
        assert by_id[f"impeller-{kind}-family-label"].children.startswith("Shared ")
    assert not any(
        "different parametrizations" in str(getattr(node, "children", "")).lower()
        for node in nodes
    )


def test_denton_exponent_is_a_direct_family_specific_input(geometry):
    from copy import deepcopy

    for family in ("naca", "denton"):
        config = deepcopy(geometry.config)
        for section in config["sections"]:
            section["thickness"]["family"] = family
        nodes = list(walk(controls.sidebar(config)))
        assert not any(
            getattr(node, "children", None) == "Overall thickness shaping"
            for node in nodes
        )
        for index in (0, -1):
            wrapper = next(
                node
                for node in nodes
                if getattr(node, "id", None)
                == f"impeller-thickness-field-sections-{index}-thickness-shape_exponent"
            )
            assert wrapper.style["display"] == (
                "block" if family == "denton" else "none"
            )
            assert (
                wrapper.to_plotly_json()["props"]["data-thickness-families"] == "denton"
            )
        wedge = next(
            node
            for node in nodes
            if getattr(node, "id", None) == "impeller-naca-wedge-controls"
        )
        assert wedge.style["display"] == ("block" if family == "naca" else "none")


def test_sidebar_uses_shared_labels_even_for_unprocessed_mixed_config(geometry):
    from copy import deepcopy

    config = deepcopy(geometry.config)
    middle = deepcopy(config["sections"][0])
    middle["v"] = 0.5
    middle["camberline"]["family"] = "quartic_bezier"
    config["sections"].insert(1, middle)
    before = deepcopy(config)
    nodes = list(walk(controls.sidebar(config)))
    by_id = {
        node.id: node for node in nodes if isinstance(getattr(node, "id", None), str)
    }
    assert "impeller-angle-mixed-families" not in by_id
    assert (
        by_id["impeller-angle-family-label"].children == "Shared angle parametrization"
    )
    assert config == before


def test_trailing_thickness_label_matches_selected_family(geometry):
    from copy import deepcopy

    for family, expected in (
        ("naca", "Trailing edge thickness [mm]"),
        ("denton", "Trailing edge shoulder thickness [mm]"),
    ):
        config = deepcopy(geometry.config)
        config["sections"][0]["thickness"].update(
            family=family, specification="dimensional"
        )
        rendered = controls.field(
            "sections.0.thickness.trailing_edge_thickness_m", config
        )
        label = next(
            node for node in walk(rendered) if node.__class__.__name__ == "Label"
        )
        assert label.children == expected
