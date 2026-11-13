"""Dimensional display and paired engineering figures for the impeller app."""

from pathlib import Path

import numpy as np
from numpy.testing import assert_allclose
import pytest

from turbodash.apps.app_impeller import controls, plots
from turbodash.geometry.impeller import build_impeller, load_config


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


def test_shared_hub_shroud_figures_match_evaluated_sections(geometry):
    figures = plots.build_figures(geometry)
    for key in ("angles", "thickness"):
        assert [trace.name for trace in figures[key].data] == ["Hub", "Shroud"]
        for trace, section in zip(
            figures[key].data, (geometry.sections[0], geometry.sections[-1])
        ):
            assert_allclose(trace.x, geometry.u, rtol=0, atol=1e-15)
            expected = (
                np.degrees(section.beta)
                if key == "angles"
                else section.target_thickness_m * 1000
            )
            assert_allclose(trace.y, expected, rtol=0, atol=0)
    assert figures["thickness"].data[1].line.dash in (None, "solid")
    assert figures["thickness"].data[1].line.color == plots.SHROUD_COLOR
    assert figures["channel"].layout.yaxis.scaleanchor == "x"
    assert_allclose(
        figures["stacking"].data[1].y,
        np.degrees(geometry.sections[0].theta[-1]),
        atol=1e-12,
    )


def test_control_batch_order_matches_rendered_fields(geometry):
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
    assert numeric_paths == list(controls.FIELD_PATHS)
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


@pytest.mark.parametrize("family", ["ellipse", "cubic_bezier", "smooth_bezier"])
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


def test_channel_family_dropdown_contains_all_three_options(geometry):
    sidebar = controls.sidebar(geometry.config)
    selector = next(
        child
        for child in sidebar.children
        if getattr(child, "className", None)
        == "impeller-select-field impeller-family-selector"
    )
    dropdown = selector.children[1]
    assert dropdown.id == "impeller-meridional-family"
    assert dropdown.value == "smooth_bezier"
    assert [option["value"] for option in dropdown.options] == [
        "ellipse",
        "cubic_bezier",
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
        {"profiles": {}, "angles": {}, "thickness": {}},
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
    moved_ids = ("impeller-disk-settings", "wall-clear", "wall-apply", "wall-notice")
    for identity in moved_ids:
        assert sidebar_ids.count(identity) == 1
        assert identity not in channel_ids
    disk_group = next(
        item
        for item in walk(sidebar)
        if getattr(item, "id", None) == "impeller-disk-settings"
    )
    assert disk_group.open is False
    paths = [
        identity["path"]
        for identity in sidebar_ids
        if isinstance(identity, dict) and identity.get("type") == "impeller-number"
    ]
    assert paths == list(controls.FIELD_PATHS)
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
        for child in controls.sidebar(config).children
        if getattr(child, "className", None)
        == "impeller-select-field impeller-family-selector"
    ).children[1]
    assert selector.value == "cubic_bezier"
