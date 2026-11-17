"""Splitter controls belong to the row and retain independent section editing."""

from turbodash.apps.app_impeller import controls, layout, model


def walk(component):
    yield component
    children = getattr(component, "children", None)
    if isinstance(children, (list, tuple)):
        for child in children:
            yield from walk(child)
    elif children is not None and not isinstance(children, (str, int, float)):
        yield from walk(children)


def test_splitter_controls_are_global_and_length_appears_only_when_enabled():
    config = model.default_config()
    path = "construction.splitter_length_fraction"
    assert controls.get_value(config, path) == 0.7
    for enabled in (False, True):
        config["construction"]["splitters"] = enabled
        components = list(walk(controls.sidebar(config)))
        checkbox = next(
            item
            for item in components
            if getattr(item, "id", None) == "impeller-include-splitters"
        )
        length = next(
            item
            for item in components
            if getattr(item, "id", None) == "impeller-splitter-length-controls"
        )
        inputs = [
            item
            for item in components
            if getattr(item, "id", None) == {"type": "impeller-number", "path": path}
        ]
        assert checkbox.value == (["enabled"] if enabled else [])
        assert length.style["display"] == ("block" if enabled else "none")
        assert len(inputs) == 1
        assert inputs[0].disabled is not enabled
        assert inputs[0].value == 0.7
        total = next(item for item in components
                     if getattr(item, "id", None) == "impeller-exit-blade-count")
        assert total.children == str(config["blade_count"] * (2 if enabled else 1))


def test_blade_view_initial_count_includes_main_and_splitter_blades():
    config = model.default_config()
    config["construction"]["splitters"] = True
    from dash import html

    page = layout.build_layout(
        config, html.Div(), html.Div()
    )
    slider = next(
        item
        for item in walk(page)
        if getattr(item, "id", None) == "impeller-profile-blades"
    )
    assert slider.max == 2 * config["blade_count"]
    assert slider.min == 1
