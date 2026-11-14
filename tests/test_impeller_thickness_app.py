"""Thickness families expose only meaningful controls and preserve exact inputs."""

from copy import deepcopy

import numpy as np
import pytest

from turbodash.apps.app_impeller import controls, model, thickness_controls
from turbodash.geometry.blade_parametrization.thickness_models import ACTIVE_FIELDS


def walk(component):
    yield component
    children = getattr(component, "children", None)
    if children is not None:
        for child in children if isinstance(children, (list, tuple)) else [children]:
            if hasattr(child, "to_plotly_json"):
                yield from walk(child)


@pytest.fixture(scope="module")
def config():
    result = model.default_config(model.DEFAULT_CASE)
    result["numerics"].update(
        streamwise_points=41, spanwise_points=3, integration_points=501
    )
    return result


@pytest.mark.parametrize("family", ["denton", "naca"])
def test_section_selectors_precede_independent_family_inputs(config, family):
    candidate = thickness_controls.select_family(config, family, "hub")
    components = list(walk(controls.sidebar(candidate)))
    ids = [getattr(c, "id", None) for c in components]
    assert ids.index("impeller-angle-section") < ids.index(
        "impeller-metal-angle-family"
    )
    assert ids.index("impeller-thickness-section") < ids.index(
        "impeller-thickness-family"
    )
    fields = [c for c in components if getattr(c, "className", "") == "td-blade-field"]
    assert len(fields) == len(controls.FIELD_PATHS)
    assert len({c.to_plotly_json()["props"]["data-parameter"] for c in fields}) == len(
        fields
    )
    assert not any(
        getattr(c, "className", "") == "impeller-paired-row" for c in components
    )
    visible = []
    for component in components:
        identifier = getattr(component, "id", "")
        if (
            isinstance(identifier, str)
            and identifier.startswith("impeller-thickness-field-sections-0-")
            and component.style["display"] != "none"
        ):
            visible.append(identifier.rsplit("-thickness-", 1)[1])
    assert set(visible) == set(ACTIVE_FIELDS[family])
    assert candidate["sections"][-1]["thickness"] == config["sections"][-1]["thickness"]


def test_legacy_display_does_not_materialize_a_family_or_radius(config):
    before = deepcopy(config)
    controls.sidebar(config)
    assert config == before
    assert all(
        "family" not in s["thickness"] and "leading_edge_radius_m" not in s["thickness"]
        for s in config["sections"]
    )
    assert (
        controls.get_value(config, "sections.0.thickness.leading_edge_radius_m")
        == 0.0002
    )


def test_family_switch_preserves_inactive_settings_and_independent_sections(config):
    candidate = thickness_controls.select_family(config, "naca")
    assert candidate["sections"][0]["thickness"]["leading_edge_radius_m"] > 0
    assert candidate["sections"][-1] == config["sections"][-1]
    candidate["sections"][0]["thickness"].update(
        leading_edge_radius_m=0.000123456789, maximum_thickness_location=0.423456789
    )
    candidate["sections"][-1]["thickness"]["trailing_edge_fullness"] = -0.123456789
    original = deepcopy(candidate)
    for family in ("naca", "denton", "naca"):
        candidate = thickness_controls.select_family(candidate, family)
    assert (
        candidate["sections"][0]["thickness"].items()
        >= original["sections"][0]["thickness"].items()
    )
    assert candidate["sections"][-1] == original["sections"][-1]
    assert "family" not in config["sections"][0]["thickness"]


def test_family_selection_endpoint_never_builds_geometry(config, monkeypatch):
    from turbodash.apps.app_impeller.app import create_app

    app = create_app(config)

    def forbidden(*args, **kwargs):
        raise AssertionError("Family seeding must not rebuild geometry")

    monkeypatch.setattr(model, "build_impeller", forbidden)
    monkeypatch.setattr(model, "validate_config", forbidden)
    client = app.server.test_client()
    for family in ("naca", "denton"):
        response = client.post(
            "/_impeller_thickness/family", json={"config": config, "family": family}
        )
        assert response.status_code == 200, response.get_json()
        assert (
            response.get_json()["config"]["sections"][0]["thickness"]["family"]
            == family
        )
    assert (
        client.post(
            "/_impeller_thickness/family", json={"config": config, "family": "unknown"}
        ).status_code
        == 400
    )


@pytest.mark.parametrize("family", ["denton", "naca"])
def test_thickness_plot_and_profile_use_the_selected_python_law(config, family):
    from turbodash.apps.app_impeller import plots
    from turbodash.geometry.impeller import build_impeller
    from turbodash.geometry.impeller.geometry import thickness_context
    from turbodash.geometry.blade_parametrization.thickness_models import full_thickness

    candidate = thickness_controls.select_family(config, family)
    geometry = build_impeller(candidate)
    scenes = plots.build_scenes(geometry, display_points=201)
    for curve, section in zip(
        scenes["thickness"]["curves"], (geometry.sections[0], geometry.sections[-1])
    ):
        expected = full_thickness(
            np.asarray(curve["coordinates"]["m_prime_normalized"]),
            section.parameters["thickness"],
            **thickness_context(section.mapping, section.parameters)
        )
        # Mapping xi to mprime and back introduces roundoff near square-root tips.
        np.testing.assert_allclose(curve["y"], 1000 * expected, rtol=1e-10, atol=1e-9)
        if section.parameters["thickness"].get("family", "denton") == "denton":
            assert curve["y"][-1] == 0
        else:
            assert curve["y"][-1] > 0
    if family != "denton":
        profile = np.asarray(scenes["profiles"]["curves"]["section"]["conformal"])
        x, y = profile[:, 0] / scenes["profiles"]["chord"]["conformal"], profile[:, 1]
        vertical = (
            (np.abs(x[:-1] - 1) < 1e-12)
            & (np.abs(x[1:] - 1) < 1e-12)
            & (np.abs(np.diff(y)) > 1e-8)
        )
        assert np.any(vertical), "The cut-off face must be visible at constant mprime"


@pytest.mark.parametrize("destination", ["denton", "naca"])
def test_minimal_naca_files_seed_only_the_selected_section(config, destination):
    source = deepcopy(config)
    for section in source["sections"]:
        section["thickness"] = {"family": "naca", "maximum_thickness_m": 0.006}
    candidate = thickness_controls.select_family(source, destination, "hub")
    parameters = candidate["sections"][0]["thickness"]
    assert parameters["trailing_edge_thickness_m"] == pytest.approx(0.1 * 0.006)
    assert parameters["maximum_thickness_location"] == 0.3
    if destination == "denton":
        assert parameters["leading_edge_thickness_m"] == 0.003
    else:
        assert parameters["leading_edge_radius_m"] == 0.0002
    assert candidate["sections"][-1]["thickness"]["family"] == "naca"
    assert all(
        set(section["thickness"]) == {"family", "maximum_thickness_m"}
        for section in source["sections"]
    )
