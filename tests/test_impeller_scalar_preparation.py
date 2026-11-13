"""Validate public scalar inputs once without rebuilding source/provenance state."""

from copy import deepcopy
from pathlib import Path

import numpy as np
import pytest

from turbodash.geometry.blade_parametrization.parameters import (
    ParameterState,
    resolve_parameters,
)
from turbodash.geometry.impeller import build_impeller, load_config, normalize_config
from turbodash.geometry.impeller.config import section_parameters


@pytest.fixture
def config():
    result = load_config(
        Path(__file__).parents[1]
        / "development/impeller/examples/reversible_impeller_zero_rake.yaml"
    )
    result["numerics"].update(
        streamwise_points=61, spanwise_points=5, integration_points=501
    )
    return result


@pytest.mark.parametrize("length", [0.11, 0.32, 1.0])
def test_section_adapter_matches_maintained_source_resolver(config, length):
    control = deepcopy(config["sections"][0])
    control["camberline"].update(
        inlet_metal_angle_deg=np.float32(-34.25), turning_concentration=2
    )
    control["thickness"].update(leading_edge_fullness=0.1, trailing_edge_fullness=0.2)
    thickness = deepcopy(control["thickness"])
    for name in (
        "maximum_thickness",
        "leading_edge_thickness",
        "trailing_edge_thickness",
    ):
        thickness[name + "_ratio"] = thickness.pop(name + "_m") / length
    expected = resolve_parameters(
        ParameterState({"camberline": control["camberline"], "thickness": thickness})
    ).values
    actual = section_parameters(control, length)
    assert actual == expected
    assert type(actual["camberline"]["inlet_metal_angle_deg"]) is float
    assert type(actual["camberline"]["turning_concentration"]) is float
    actual["thickness"]["leading_edge_fullness"] = -0.5
    assert control["thickness"]["leading_edge_fullness"] == 0.1


@pytest.mark.parametrize(
    "group,key,value",
    [
        ("camberline", "inlet_metal_angle_deg", 90),
        ("camberline", "turning_location", 0),
        ("camberline", "turning_concentration", 0.9),
        ("camberline", "outlet_metal_angle_deg", True),
        ("thickness", "shape_exponent", 0.9),
        ("thickness", "leading_edge_fraction", -0.1),
        ("thickness", "leading_edge_fullness", 1),
        ("thickness", "maximum_thickness_m", float("nan")),
    ],
)
def test_invalid_scalar_inputs_still_fail_at_api_boundary(config, group, key, value):
    config["sections"][0][group][key] = value
    with pytest.raises(ValueError):
        normalize_config(config)
    with pytest.raises(ValueError):
        build_impeller(config)


def test_shared_validator_calls_scale_with_input_controls_not_output_spans(
    config, monkeypatch
):
    import turbodash.geometry.impeller.config as policy

    original = policy._validate_value
    original_number = policy._number
    calls = []
    signed_amplitudes = []
    amplitude_paths = {
        "thickness.maximum_thickness_ratio",
        "thickness.leading_edge_thickness_ratio",
        "thickness.trailing_edge_thickness_ratio",
    }

    def count(path, value):
        calls.append(path)
        return original(path, value)

    def count_number(value, path):
        if path in amplitude_paths:
            signed_amplitudes.append(path)
        return original_number(value, path)

    monkeypatch.setattr(policy, "_validate_value", count)
    monkeypatch.setattr(policy, "_number", count_number)
    build_impeller(config)
    count_for_five_spans = len(calls)
    amplitudes_for_five_spans = list(signed_amplitudes)
    calls.clear()
    signed_amplitudes.clear()
    config["numerics"]["spanwise_points"] = 33
    geometry = build_impeller(config)
    assert len(geometry.v) == 33
    assert len(calls) == count_for_five_spans
    assert count_for_five_spans == sum(
        len(section[group])
        for section in config["sections"]
        for group in ("camberline", "thickness")
    ) - 3 * len(config["sections"])
    assert not set(calls) & amplitude_paths
    assert signed_amplitudes == amplitudes_for_five_spans
    assert sorted(signed_amplitudes) == sorted(
        list(amplitude_paths) * len(config["sections"])
    )


def test_coupled_fullness_validation_is_retained(config):
    config["sections"][0]["thickness"].update(
        leading_edge_fullness=-0.9, trailing_edge_fullness=0.9
    )
    with pytest.raises(ValueError, match="fullness|singular"):
        build_impeller(config)


def test_unknown_scalar_fields_are_not_silently_accepted(config):
    control = deepcopy(config["sections"][0])
    control["camberline"]["typo"] = 1
    with pytest.raises(ValueError, match="Unknown parameter"):
        section_parameters(control)
