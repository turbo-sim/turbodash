"""Physical and normalized thickness gestures use the same Python laws."""

from copy import deepcopy
import numpy as np
import pytest
from turbodash.apps.app_impeller import (
    controls,
    model,
    thickness_controls,
    thickness_handles,
)
from turbodash.geometry.impeller import normalize_config
from turbodash.geometry.impeller.geometry import section_thickness_context
from turbodash.geometry.blade_parametrization.thickness_models import (
    full_thickness,
    resolved_thickness,
)


@pytest.fixture(scope="module")
def config():
    return model.default_config()


@pytest.mark.parametrize("family", ["denton", "naca", "impeller"])
@pytest.mark.parametrize("specification", ["dimensional", "normalized"])
def test_peak_left_and_right_gestures_edit_only_the_requested_parameter(
    config, family, specification
):
    candidate = thickness_controls.select_family(config, family, "hub")
    candidate = thickness_controls.select_specification(candidate, specification, "hub")
    original = deepcopy(candidate)
    left = thickness_handles.edit(candidate, "hub", 0, [0.62, 8.123456789])
    right = thickness_handles.edit(candidate, "hub", 0, [0.62, 91.0], mode="location")
    context = section_thickness_context(candidate, "hub")
    before = resolved_thickness(candidate["sections"][0]["thickness"], **context)
    after_left = resolved_thickness(left["sections"][0]["thickness"], **context)
    after_right = resolved_thickness(right["sections"][0]["thickness"], **context)
    assert after_left["maximum_thickness_m"] == pytest.approx(0.008123456789)
    assert (
        after_left["maximum_thickness_location"] == before["maximum_thickness_location"]
    )
    assert after_right["maximum_thickness_location"] == 0.62
    assert after_right["maximum_thickness_m"] == before["maximum_thickness_m"]
    assert left["sections"][-1] == right["sections"][-1] == candidate["sections"][-1]
    assert candidate == original


@pytest.mark.parametrize("family", ["denton", "naca", "impeller"])
def test_switching_units_preserves_the_entire_current_profile(config, family):
    candidate = thickness_controls.select_family(config, family, "shroud")
    context = section_thickness_context(candidate, "shroud")
    x = np.linspace(0, 1, 117)
    before = full_thickness(x, candidate["sections"][-1]["thickness"], **context)
    normalized = thickness_controls.select_specification(
        candidate, "normalized", "shroud"
    )
    dimensional = thickness_controls.select_specification(
        normalized, "dimensional", "shroud"
    )
    np.testing.assert_allclose(
        full_thickness(x, normalized["sections"][-1]["thickness"], **context),
        before,
        rtol=1e-14,
        atol=1e-15,
    )
    np.testing.assert_allclose(
        full_thickness(x, dimensional["sections"][-1]["thickness"], **context),
        before,
        rtol=1e-14,
        atol=1e-15,
    )
    assert normalized["sections"][0] == candidate["sections"][0]
    value = controls.get_value(normalized, "sections.-1.thickness.maximum_thickness_m")
    assert controls.to_display(
        "sections.-1.thickness.maximum_thickness_m", value, normalized
    ) == pytest.approx(
        candidate["sections"][-1]["thickness"]["maximum_thickness_m"]
        / context["length_m"]
    )


def test_normalized_only_file_can_switch_families_without_dimensional_snapshots(config):
    candidate = deepcopy(config)
    candidate["sections"][0]["thickness"] = dict(
        family="naca",
        specification="normalized",
        maximum_thickness_ratio=0.025,
        maximum_thickness_location=0.4,
        leading_edge_radius_ratio=0.001,
        trailing_edge_thickness_ratio=0.002,
        trailing_edge_wedge_angle_deg=3,
    )
    candidate = normalize_config(candidate)
    before = deepcopy(candidate)
    for family in ("denton", "impeller", "naca"):
        candidate = thickness_controls.select_family(candidate, family, "hub")
        assert candidate["sections"][0]["thickness"]["maximum_thickness_ratio"] == 0.025
        assert (
            candidate["sections"][0]["thickness"]["trailing_edge_thickness_ratio"]
            == 0.002
        )
    assert candidate["sections"][-1] == before["sections"][-1]


def test_denton_always_exposes_meaningful_parameter_handles(config):
    config = thickness_controls.select_family(config, "denton", "hub")
    descriptor = thickness_handles.descriptors(config)["hub"]
    fields = {handle["parameter"] for handle in descriptor["handles"]}
    assert fields == {
        "maximum_thickness_m",
        "leading_edge_thickness_m",
        "trailing_edge_thickness_m",
        "leading_edge_fraction",
        "trailing_edge_fraction",
        "leading_edge_rounding_exponent",
        "trailing_edge_rounding_exponent",
        "leading_edge_fullness",
        "trailing_edge_fullness",
    }
    peak = descriptor["handles"][0]
    assert peak["alternate_path"].endswith(".maximum_thickness_location")
    assert peak["alternate_mode"] == "location"
    assert "shape_exponent" not in fields


@pytest.mark.parametrize("family", ["naca", "impeller"])
def test_radius_and_trailing_handles_are_physical_and_independent(config, family):
    candidate = thickness_controls.select_family(config, family, "hub")
    descriptor = thickness_handles.descriptors(candidate)["hub"]
    radius = descriptor["handles"][1]
    edited = thickness_handles.edit(
        candidate, "hub", 1, [radius["position"][0], radius["position"][1] + 0.3]
    )
    assert (
        edited["sections"][0]["thickness"]["leading_edge_radius_m"]
        > candidate["sections"][0]["thickness"]["leading_edge_radius_m"]
    )
    trailing = thickness_handles.edit(candidate, "hub", 2, [1, 1.23456789])
    assert trailing["sections"][0]["thickness"][
        "trailing_edge_thickness_m"
    ] == pytest.approx(0.00123456789)
    if family == "naca":
        wedge = thickness_handles.edit(
            candidate, "hub", 2, [1, 2], mode="angle", parameter_delta=7.5
        )
        assert wedge["sections"][0]["thickness"]["trailing_edge_wedge_angle_deg"] == 7.5
        assert (
            wedge["sections"][0]["thickness"]["trailing_edge_thickness_m"]
            == candidate["sections"][0]["thickness"]["trailing_edge_thickness_m"]
        )


def test_continuous_preview_uses_no_blade_or_disk_build(config, monkeypatch):
    import turbodash.geometry.impeller.geometry as geometry

    def forbidden(*args, **kwargs):
        raise AssertionError(
            "A thickness preview must evaluate only curves and context."
        )

    monkeypatch.setattr(geometry, "build_impeller", forbidden)
    monkeypatch.setattr(model, "validate_config", forbidden)
    candidate = thickness_controls.select_family(config, "impeller", "hub")
    for height in (6.5, 6.8, 7.2):
        edited = thickness_handles.edit(candidate, "hub", 0, [0.4, height])
        packet = thickness_handles.preview(edited)
        assert np.isfinite(packet["curves"]["hub"]).all()
        assert packet["control_values"][
            "sections.0.thickness.maximum_thickness_m"
        ] == pytest.approx(height)
