"""Independent wall-side blade laws and dimensional specification contracts."""

from copy import deepcopy
from pathlib import Path

import numpy as np
from numpy.testing import assert_allclose
import pytest

from turbodash.geometry.impeller import load_config, build_impeller, normalize_config
from turbodash.geometry.impeller.angles import metal_angle
from turbodash.geometry.impeller.geometry import (
    thickness_context,
    section_thickness_context,
)
from turbodash.geometry.impeller.output import blade_surface
from turbodash.geometry.blade_parametrization.thickness_models import (
    full_thickness,
    resolved_thickness,
)


@pytest.fixture
def config():
    p = (
        Path(__file__).parents[1]
        / "development/impeller/examples/reversible_impeller_zero_rake.yaml"
    )
    c = load_config(p)
    c["numerics"].update(
        streamwise_points=41, spanwise_points=5, integration_points=501
    )
    return c


@pytest.mark.parametrize("first,last", [("denton", "naca"), ("naca", "denton")])
def test_independent_thickness_families_blend_functions_and_close_surface(
    config, first, last
):
    for section, family in zip(config["sections"], (first, last)):
        section["thickness"]["family"] = family
    saved = deepcopy(config)
    result = build_impeller(config)
    assert config == saved
    section = result.section(0.37)
    context = thickness_context(section.mapping, section.parameters)
    expected = sum(
        w * full_thickness(result.u, control["thickness"], **context)
        for w, control in zip((0.63, 0.37), config["sections"])
    )
    assert_allclose(section.target_thickness_m, expected, rtol=0, atol=1e-15)
    quality = blade_surface(result).validate(closed=True, positive_volume=True)
    assert quality["degenerate_triangles"] == 0
    assert result.sections[0].parameters["thickness"]["family"] == first
    assert result.sections[-1].parameters["thickness"]["family"] == last


def test_mixed_angle_families_retain_radius_based_inlet_constraint(config):
    config["sections"][0]["camberline"]["family"] = "quartic_bezier"
    result = build_impeller(config)
    control = result._section_interpolator(0.37)
    section = result.section(0.37)
    assert section.beta[0] == pytest.approx(
        np.deg2rad(control["camberline"]["inlet_metal_angle_deg"])
    )
    assert section.beta[-1] == pytest.approx(
        np.deg2rad(control["camberline"]["outlet_metal_angle_deg"])
    )
    assert result.diagnostics["rake"]["max_abs_rake_error_deg"] < 1e-9


@pytest.mark.parametrize("family", ["denton", "naca"])
def test_normalized_mode_matches_dimensional_geometry_and_preserves_ratio_after_resize(
    config, family
):
    for section in config["sections"]:
        section["thickness"]["family"] = family
    dimensional = build_impeller(config)
    normalized = deepcopy(dimensional.config)
    for control, section in zip(
        normalized["sections"], (dimensional.sections[0], dimensional.sections[-1])
    ):
        physical = resolved_thickness(
            control["thickness"],
            **thickness_context(section.mapping, section.parameters)
        )
        t = control["thickness"]
        t["specification"] = "normalized"
        for name in (
            "maximum_thickness",
            "leading_edge_thickness",
            "trailing_edge_thickness",
            "leading_edge_radius",
        ):
            t[name + "_ratio"] = physical[name + "_m"] / section.mapping.length_m
    converted = build_impeller(normalized)
    # Unit conversion changes the last floating-point bit of the thickness.
    # NACA's independently solved cut positions have a 2e-14 station tolerance;
    # compare the mapped surfaces to sub-picometre physical precision.
    tolerance = 1e-13 if family == "naca" else 1e-14
    assert_allclose(converted.plus, dimensional.plus, rtol=0, atol=tolerance)
    assert_allclose(converted.minus, dimensional.minus, rtol=0, atol=tolerance)
    resized = deepcopy(normalized)
    resized["dimensions"]["axial_length"] *= 1.4
    enlarged = build_impeller(resized)
    for original, new in zip(
        (converted.sections[0], converted.sections[-1]),
        (enlarged.sections[0], enlarged.sections[-1]),
    ):
        # Radius uses the local camber metric; compare specified physical scales,
        # not identical normalized shape on a newly curved stream surface.
        old = resolved_thickness(
            original.parameters["thickness"], original.mapping.length_m
        )
        changed = resolved_thickness(new.parameters["thickness"], new.mapping.length_m)
        assert changed["maximum_thickness_m"] / new.mapping.length_m == pytest.approx(
            old["maximum_thickness_m"] / original.mapping.length_m
        )
    assert normalize_config(normalized) == normalized


def test_naca_wedge_uses_actual_trailing_camber_metric(config):
    config["sections"][0]["thickness"].update(
        family="naca", trailing_edge_wedge_angle_deg=13
    )
    result = build_impeller(config)
    section = result.sections[0]
    context = thickness_context(section.mapping, section.parameters)
    step = 1e-5
    x = 1 - step * np.arange(5)
    h = 0.5 * full_thickness(x, section.parameters["thickness"], **context)
    derivative = (25 * h[0] - 48 * h[1] + 36 * h[2] - 16 * h[3] + 3 * h[4]) / (
        12 * step
    )
    assert derivative / context["trailing_metric_m"] == pytest.approx(
        -np.tan(np.deg2rad(6.5)), rel=1e-6
    )
    assert section_thickness_context(config, "hub") == context
