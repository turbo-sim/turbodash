"""The app shares families while preserving independent numerical values."""

from copy import deepcopy
from pathlib import Path
import pytest
from numpy.testing import assert_allclose
from turbodash.apps.app_impeller import angle_handles, thickness_controls
from turbodash.geometry.impeller import load_config, build_impeller, normalize_config
from turbodash.geometry.impeller.angles import metal_angle
from turbodash.geometry.impeller.geometry import (
    thickness_context,
    section_thickness_context,
)


@pytest.fixture
def config():
    result = load_config(
        Path(__file__).parents[1]
        / "development/impeller/examples/reversible_impeller_zero_rake.yaml"
    )
    result["numerics"].update(
        streamwise_points=41, spanwise_points=5, integration_points=301
    )
    return result


@pytest.mark.parametrize("family", ["quartic_bezier"])
def test_inactive_turning_interpolation_does_not_trigger_mixed_bezier_path(
    config, family
):
    for section in config["sections"]:
        section["camberline"]["family"] = family
    config["sections"][0]["camberline"]["interpolation"] = "angle"
    config["sections"][-1]["camberline"]["interpolation"] = "slope"
    saved = deepcopy(config)
    geometry = build_impeller(config)
    assert config == saved
    assert not geometry._section_interpolator.mixed["camberline"]
    control = geometry._section_interpolator(0.37)
    assert "_blend" not in control["camberline"]
    section = geometry.section(0.37)
    assert_allclose(
        section.beta, metal_angle(geometry.u, control["camberline"]), atol=1e-14
    )
    assert [s["camberline"]["interpolation"] for s in geometry.config["sections"]] == [
        "angle",
        "slope",
    ]


def test_active_turning_interpolation_difference_remains_an_explicit_mixed_law(config):
    config["sections"][0]["camberline"]["interpolation"] = "angle"
    config["sections"][-1]["camberline"]["interpolation"] = "slope"
    geometry = build_impeller(config)
    assert geometry._section_interpolator.mixed["camberline"]
    assert "_blend" in geometry._section_interpolator(0.37)["camberline"]


def test_shared_angle_selection_covers_intermediate_controls_without_linking_numbers(
    config,
):
    middle = deepcopy(config["sections"][0])
    middle["v"] = 0.4
    middle["camberline"].update(
        inlet_metal_angle_deg=-41,
        outlet_metal_angle_deg=-29,
        turning_location=0.62,
        family="quartic_bezier",
    )
    config["sections"].insert(1, middle)
    config["sections"][-1]["camberline"].update(
        family="quartic_bezier", interpolation="slope"
    )
    before = deepcopy(config)
    selected = angle_handles.select_family(
        config, "turning", "all", reference_section="shroud"
    )
    assert config == before
    assert len(selected["sections"]) == 3
    for source, target in zip(before["sections"], selected["sections"]):
        assert target["camberline"]["family"] == "turning"
        assert target["camberline"]["interpolation"] == "slope"
        for key, value in source["camberline"].items():
            if key not in ("family", "interpolation"):
                assert target["camberline"][key] == value
        assert target["thickness"] == source["thickness"]
    assert set(selected) == set(normalize_config(before))


def test_shared_thickness_selection_preserves_each_normalized_control_and_its_values(
    config,
):
    middle = deepcopy(config["sections"][0])
    middle["v"] = 0.45
    config["sections"].insert(1, middle)
    for index, control in enumerate(config["sections"]):
        control["thickness"].update(
            family=("denton", "naca", "naca")[index],
            specification="normalized",
            maximum_thickness_ratio=0.025 + 0.003 * index,
            leading_edge_thickness_ratio=0.005 + 0.001 * index,
            trailing_edge_thickness_ratio=0.004 + 0.001 * index,
            leading_edge_radius_ratio=0.001 + 0.0002 * index,
        )
    before = deepcopy(config)
    selected = thickness_controls.select_family(
        config, "naca", "all", reference_section="shroud"
    )
    assert config == before
    for source, target in zip(before["sections"], selected["sections"]):
        assert target["thickness"]["family"] == "naca"
        assert target["camberline"] == source["camberline"]
        for key, value in source["thickness"].items():
            if key != "family":
                assert target["thickness"][key] == value
    assert set(selected) == set(normalize_config(before))
    geometry = build_impeller(selected)
    assert not geometry._section_interpolator.mixed["thickness"]


def test_app_loading_mixed_families_uses_hub_laws_and_preserves_numbers(config):
    from turbodash.apps.app_impeller import model

    config["sections"][0]["camberline"]["family"] = "quartic_bezier"
    config["sections"][-1]["thickness"]["family"] = "naca"
    saved = deepcopy(config)
    normalized = model.shared_section_families(config)
    assert config == saved
    assert all(
        s["camberline"]["family"] == "quartic_bezier" for s in normalized["sections"]
    )
    assert all(s["thickness"]["family"] == "denton" for s in normalized["sections"])
    for old, new in zip(saved["sections"], normalized["sections"]):
        for name in ("inlet_metal_angle_deg", "outlet_metal_angle_deg"):
            assert new["camberline"][name] == old["camberline"][name]
        for name in ("maximum_thickness_m", "maximum_thickness_location"):
            assert new["thickness"][name] == old["thickness"][name]


def test_app_loading_shares_turning_interpolation_without_linking_values(config):
    from turbodash.apps.app_impeller import model

    config["sections"][0]["camberline"]["interpolation"] = "slope"
    config["sections"][-1]["camberline"]["interpolation"] = "angle"
    source = deepcopy(config)
    normalized = model.shared_section_families(config)
    assert all(
        s["camberline"]["interpolation"] == "slope" for s in normalized["sections"]
    )
    assert config == source
    for old, new in zip(source["sections"], normalized["sections"]):
        assert (
            new["camberline"]["inlet_metal_angle_deg"]
            == old["camberline"]["inlet_metal_angle_deg"]
        )
        assert new["thickness"] == old["thickness"]


def test_app_loading_shares_hub_naca_finish_and_keeps_trailing_dimensions(config):
    from turbodash.apps.app_impeller import model

    for section in config["sections"]:
        section["thickness"]["family"] = "naca"
    config["sections"][0]["thickness"]["trailing_edge_shape"] = "rounded"
    config["sections"][-1]["thickness"]["trailing_edge_shape"] = "cut_off"
    source = deepcopy(config)
    normalized = model.shared_section_families(config)
    assert all(
        s["thickness"]["trailing_edge_shape"] == "rounded"
        for s in normalized["sections"]
    )
    assert config == source
    assert [
        s["thickness"]["trailing_edge_thickness_m"] for s in normalized["sections"]
    ] == [s["thickness"]["trailing_edge_thickness_m"] for s in source["sections"]]


def test_middle_thickness_control_metric_indexing_preserves_named_endpoints(
    config, monkeypatch
):
    middle = deepcopy(config["sections"][0])
    middle["v"] = 0.4
    middle["camberline"]["inlet_metal_angle_deg"] = -41
    config["sections"].insert(1, middle)
    geometry = build_impeller(config)
    expected = thickness_context(geometry.section(0.4).mapping, middle)
    import turbodash.geometry.impeller.geometry as kernel

    monkeypatch.setattr(
        kernel,
        "_build_section",
        lambda *a, **k: pytest.fail("Metric lookup must not build blades"),
    )
    assert section_thickness_context(config, 1) == expected
    assert section_thickness_context(config, -2) == expected
    assert section_thickness_context(config, 0) == section_thickness_context(
        config, "hub"
    )
    assert section_thickness_context(config, -1) == section_thickness_context(
        config, "shroud"
    )


@pytest.mark.parametrize("index", [True, False, 2, -3, 0.5, "middle", "0"])
def test_thickness_context_rejects_nonexistent_control_indices(config, index):
    with pytest.raises(ValueError, match="[Cc]hoose|index"):
        section_thickness_context(config, index)
