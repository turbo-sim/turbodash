"""Evaluated Denton geometry and its editable handles remain consistent."""

from copy import deepcopy

import numpy as np
from numpy.testing import assert_allclose
import pytest

from turbodash.apps.app_impeller import model, thickness_controls, thickness_handles
from turbodash.geometry.blade_parametrization.thickness import denton_body
from turbodash.geometry.blade_parametrization.thickness_models import full_thickness
from turbodash.geometry.impeller.config import _section_thickness


@pytest.fixture(scope="module")
def denton():
    return thickness_controls.select_family(model.default_config(), "denton", "all")


@pytest.mark.parametrize("units", ["dimensional", "normalized"])
@pytest.mark.parametrize("overlap", [False, True])
def test_denton_thickness_handles_follow_the_curve_and_invert_its_ordinate(
    denton, units, overlap
):
    config = deepcopy(denton)
    if overlap:
        config["sections"][0]["thickness"].update(
            leading_edge_fraction=0.8, trailing_edge_fraction=0.7
        )
    config = thickness_controls.select_specification(config, units, "hub")
    descriptor = thickness_handles.descriptors(config)["hub"]
    context = descriptor["context"]
    for handle in descriptor["handles"]:
        if handle["kind"] not in ("peak", "shoulder"):
            continue
        station, height = handle["position"]
        assert height == pytest.approx(
            1000
            * full_thickness(station, config["sections"][0]["thickness"], **context),
            abs=1e-12,
        )
        target = height + 0.2
        edited = thickness_handles.edit(
            config, "hub", handle["index"], [station, target]
        )
        assert 1000 * full_thickness(
            station, edited["sections"][0]["thickness"], **context
        ) == pytest.approx(target, abs=2e-12)
        active = handle["parameter"]
        if units == "normalized":
            active = active[:-2] + "_ratio"
        before = config["sections"][0]["thickness"]
        after = edited["sections"][0]["thickness"]
        assert before[active] != after[active]
        assert {k: v for k, v in before.items() if k != active} == {
            k: v for k, v in after.items() if k != active
        }
        assert edited["sections"][-1] == config["sections"][-1]


def test_impeller_retains_finite_signed_denton_body_without_changing_generic_kernel(
    denton,
):
    config = deepcopy(denton)
    config["numerics"].update(
        streamwise_points=41, spanwise_points=5, integration_points=501
    )
    for section in config["sections"]:
        section["thickness"].update(
            maximum_thickness_m=0.00001,
            leading_edge_thickness_m=0.01,
            trailing_edge_thickness_m=0.0001,
        )
    geometry = model.validate_config(config)
    section = geometry.sections[0]
    x = section.u
    p = _section_thickness(section.parameters, section.mapping.length_m)
    # Independent zero-fullness Denton equation: the finite body can cross
    # zero even though all three supplied thickness scales are positive.
    power = np.log(0.5) / np.log(p["maximum_thickness_location"])
    shape = np.abs(2 * x**power - 1) ** p["shape_exponent"]
    leading, trailing = 0.01, 0.0001
    nominal = 0.00001
    baseline = leading + x * (trailing - leading)
    expected_body = baseline + (
        nominal - leading - p["maximum_thickness_location"] * (trailing - leading)
    ) * (1 - shape)
    rounded = np.ones_like(x)
    for fraction, distance, exponent in (
        (p["leading_edge_fraction"], x, p["leading_edge_rounding_exponent"]),
        (p["trailing_edge_fraction"], 1 - x, p["trailing_edge_rounding_exponent"]),
    ):
        rounded *= np.sqrt(1 - (1 - np.minimum(distance / fraction, 1)) ** exponent)
    expected = expected_body * rounded
    assert np.min(expected) < -0.001
    assert_allclose(section.target_thickness_m, expected, rtol=2e-12, atol=1e-17)
    assert np.isfinite(geometry.plus).all()
    assert np.isfinite(geometry.minus).all()
    preview = thickness_handles.preview(config)
    assert np.min(np.asarray(preview["curves"]["hub"])[:, 1]) < -1
    assert np.isfinite(preview["curves"]["hub"]).all()
    with pytest.raises(ValueError, match="negative body thickness"):
        denton_body(x, p)


@pytest.mark.parametrize("units", ["dimensional", "normalized"])
@pytest.mark.parametrize(
    "maximum,leading,trailing",
    [
        (0.006, 0.0, 0.0),
        (0.006, -0.002, 0.001),
        (-0.004, -0.002, -0.001),
    ],
)
def test_signed_and_zero_denton_input_scales_remain_editable(
    denton, units, maximum, leading, trailing
):
    config = deepcopy(denton)
    config["numerics"].update(
        streamwise_points=41, spanwise_points=5, integration_points=501
    )
    for section in config["sections"]:
        section["thickness"].update(
            maximum_thickness_m=maximum,
            leading_edge_thickness_m=leading,
            trailing_edge_thickness_m=trailing,
        )
    for section in ("hub", "shroud"):
        config = thickness_controls.select_specification(config, units, section)
    config["construction"].update(splitters=True, splitter_length_fraction=0.65)
    geometry = model.validate_config(config)
    for family in (geometry, geometry.splitter):
        assert np.isfinite(family.plus).all()
        assert np.isfinite(family.minus).all()
        assert_allclose(family.plus[:, [0, -1]], family.minus[:, [0, -1]], atol=0)
    preview = thickness_handles.preview(config)
    assert np.isfinite(preview["curves"]["hub"]).all()
    assert np.isfinite(preview["curves"]["shroud"]).all()


def test_generic_turbine_parameter_model_keeps_its_amplitude_domains():
    from turbodash.geometry.blade_parametrization.parameters import (
        DEFAULTS,
        validate_parameters,
    )

    for field, value in (
        ("maximum_thickness_ratio", 0.0),
        ("leading_edge_thickness_ratio", -0.01),
        ("trailing_edge_thickness_ratio", -0.01),
    ):
        values = deepcopy(DEFAULTS)
        values["thickness"][field] = value
        with pytest.raises(ValueError, match=field):
            validate_parameters(values)
