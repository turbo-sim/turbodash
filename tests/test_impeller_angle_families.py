"""Independent analytical checks for the two metal-angle parametrizations."""

from copy import deepcopy
from math import comb
from pathlib import Path

import numpy as np
from numpy.testing import assert_allclose, assert_array_equal
import pytest
import yaml

from turbodash.geometry.blade_parametrization.geometry import turning_angle
from turbodash.geometry.impeller import build_impeller, load_config, normalize_config
from turbodash.geometry.impeller.angles import (
    FAMILIES,
    control_points,
    elevate_cubic_camber,
    family_of,
    integrated_tangent,
    metal_angle,
    normalize_camber,
    migrate_legacy_config,
    resolved_camber,
    sampling_grid,
)
from turbodash.geometry.impeller.config import config_fingerprint, section_parameters
from turbodash.geometry.impeller.geometry import _SectionInterpolator

BASE = dict(
    inlet_metal_angle_deg=-55.0,
    outlet_metal_angle_deg=-20.0,
    turning_location=0.38,
    turning_concentration=1.7,
    interpolation="angle",
)


@pytest.mark.parametrize("mode", ["angle", "slope"])
def test_existing_turning_law_is_numerically_unchanged(mode):
    camber = dict(BASE, interpolation=mode)
    u = np.r_[0, np.geomspace(1e-12, 0.1, 41), np.linspace(0.11, 0.99, 101), 1]
    assert_array_equal(metal_angle(u, camber), turning_angle(u, camber))
    assert "family" not in normalize_camber(camber)
    assert family_of(camber) == "turning"
    assert control_points(camber).shape == (0, 2)


def test_default_cubic_is_the_analytic_zero_slope_smoothstep():
    camber = normalize_camber(dict(BASE, family="cubic_bezier"))
    u = np.linspace(0, 1, 401)
    expected = BASE["inlet_metal_angle_deg"] + (
        BASE["outlet_metal_angle_deg"] - BASE["inlet_metal_angle_deg"]
    ) * (3 * u**2 - 2 * u**3)
    assert_allclose(np.rad2deg(metal_angle(u, camber)), expected, atol=5e-13)
    cp = control_points(camber)
    assert camber["family"] == "quartic_bezier"
    assert cp.shape == (5, 2)
    assert cp[1, 1] == cp[0, 1]
    assert cp[-2, 1] == cp[-1, 1]
    assert cp[1, 0] == pytest.approx(0.25)


@pytest.mark.parametrize("family", ["cubic_bezier", "quartic_bezier"])
def test_parametric_bezier_inversion_preserves_the_exact_curve(family):
    camber = dict(
        BASE,
        family=family,
        inlet_tangent_fraction=0.07,
        outlet_tangent_fraction=0.29,
        inlet_slope_deg=18,
        outlet_slope_deg=-13,
        control_1_location=0.015,
        control_2_location=0.41,
        control_3_location=0.93,
        control_1_angle_deg=-5,
        control_2_angle_deg=-70,
        control_3_angle_deg=12,
    )
    camber = normalize_camber(camber)
    cp = control_points(camber)
    t = np.linspace(0, 1, 701)
    n = len(cp) - 1
    b = np.array([comb(n, i) * t**i * (1 - t) ** (n - i) for i in range(n + 1)]).T
    expected = b @ cp
    assert_allclose(
        np.rad2deg(metal_angle(expected[:, 0], camber)), expected[:, 1], atol=3e-11
    )
    assert np.all(np.diff(sampling_grid(camber, 103)) > 0)


def test_cubic_slopes_are_beta_degrees_per_normalized_conformal_distance():
    camber = normalize_camber(
        dict(
            BASE,
            family="cubic_bezier",
            inlet_slope_deg=24,
            outlet_slope_deg=-17,
            inlet_tangent_fraction=0.17,
            outlet_tangent_fraction=0.24,
        )
    )
    cp = control_points(camber)
    assert (cp[1, 1] - cp[0, 1]) / (cp[1, 0] - cp[0, 0]) == pytest.approx(24)
    assert (cp[-1, 1] - cp[-2, 1]) / (cp[-1, 0] - cp[-2, 0]) == pytest.approx(-17)
    before = camber.copy()
    cp[:] = 0
    assert camber == before


def test_free_quartic_can_turn_nonmonotonically_without_moving_endpoints():
    camber = normalize_camber(
        dict(
            BASE,
            family="quartic_bezier",
            control_1_angle_deg=40,
            control_2_angle_deg=-80,
            control_3_angle_deg=45,
        )
    )
    beta = np.rad2deg(metal_angle(np.linspace(0, 1, 1001), camber))
    assert beta[[0, -1]].tolist() == pytest.approx([-55, -20])
    assert np.any(np.diff(beta) > 0) and np.any(np.diff(beta) < 0)
    assert np.isfinite(np.tan(np.deg2rad(beta))).all()


@pytest.mark.parametrize(
    "updates",
    [
        {"family": "invalid"},
        {"family": "quartic_bezier", "control_3_angle_deg": float("inf")},
        {"family": "quartic_bezier", "control_2_location": float("nan")},
        {"family": "quartic_bezier", "control_1_angle_deg": "invalid"},
    ],
)
def test_nonfinite_or_unknown_angle_inputs_are_rejected(updates):
    with pytest.raises(ValueError):
        normalize_camber(dict(BASE, **updates))


@pytest.fixture
def config():
    result = load_config(
        Path(__file__).parents[1]
        / "development/impeller/examples/reversible_impeller_zero_rake.yaml"
    )
    result["numerics"].update(
        streamwise_points=41, spanwise_points=3, integration_points=501
    )
    return result


@pytest.mark.parametrize("family", FAMILIES)
@pytest.mark.parametrize("rake_mode", ["free", "trailing_edge"])
def test_each_law_drives_full_blade_geometry_and_preserves_rake(
    config, family, rake_mode
):
    cfg = deepcopy(config)
    for section in cfg["sections"]:
        section["camberline"]["family"] = family
    cfg["rake"]["mode"] = rake_mode
    if family == "quartic_bezier":
        cfg["sections"][0]["camberline"].update(control_2_angle_deg=-60)
    result = build_impeller(cfg)
    for index, section in enumerate(result.sections):
        assert_allclose(
            section.beta,
            metal_angle(result.u, section.parameters["camberline"]),
            atol=1e-15,
        )
        assert np.isfinite(section.plus).all()
        if rake_mode == "trailing_edge":
            assert result.diagnostics["rake"]["max_abs_rake_error_deg"] < 1e-8
    saved = yaml.safe_dump(result.config)
    assert normalize_config(yaml.safe_load(saved)) == result.config
    assert config_fingerprint(yaml.safe_load(saved)) == result.fingerprint


def test_reading_legacy_config_does_not_add_angle_fields(config):
    before = deepcopy(config)
    assert normalize_config(config) == before
    assert all("family" not in s["camberline"] for s in before["sections"])
    _ = build_impeller(config)
    assert config == before


def test_mixed_angle_families_interpolate_evaluated_distributions(config):
    config["sections"][0]["camberline"]["family"] = "cubic_bezier"
    config["inlet_interpolation"] = "angle_span"
    geometry = build_impeller(config)
    middle = geometry.section(0.5)
    expected = 0.5 * (
        metal_angle(geometry.u, geometry.sections[0].parameters["camberline"])
        + metal_angle(geometry.u, geometry.sections[-1].parameters["camberline"])
    )
    assert_allclose(middle.beta, expected, rtol=0, atol=1e-14)
    assert family_of(geometry.sections[0].parameters["camberline"]) == "quartic_bezier"
    assert family_of(geometry.sections[-1].parameters["camberline"]) == "turning"


def test_removed_tangent_fields_do_not_survive_inactive_turning_controls(config):
    config["sections"][0]["camberline"]["inlet_tangent_fraction"] = 0.4
    geometry = build_impeller(config)
    section = geometry.section(0.5)
    assert "inlet_tangent_fraction" not in section.parameters["camberline"]
    scalar = section_parameters(section.parameters)
    assert "inlet_tangent_fraction" not in scalar["camberline"]


def test_bezier_uses_actual_angle_even_when_legacy_slope_toggle_is_saved():
    camber = dict(BASE, family="cubic_bezier", interpolation="slope")
    assert_array_equal(
        metal_angle(np.linspace(0, 1, 101), camber),
        metal_angle(np.linspace(0, 1, 101), dict(camber, interpolation="angle")),
    )


def test_degree_elevated_controls_remove_spurious_scalar_product_overshoot(config):
    for section, reach, slope in zip(config["sections"], [0.1, 0.8], [800, 100]):
        section["camberline"].update(
            family="cubic_bezier",
            inlet_metal_angle_deg=0,
            inlet_tangent_fraction=reach,
            inlet_slope_deg=slope,
            outlet_tangent_fraction=0.1,
        )
    # Original reach*slope interpolation could overshoot both supplied points.
    # Five-point ordinates interpolate directly and retain their supplied scale.
    geometry = build_impeller(config)
    assert np.isfinite(geometry.section(0.5).plus).all()
    assert np.max(np.rad2deg(geometry.section(0.5).beta)) < 90


@pytest.mark.parametrize("family", ["cubic_bezier", "quartic_bezier"])
def test_bezier_camber_integral_matches_independent_parametric_quadrature(family):
    from scipy.integrate import quad
    from scipy.optimize import brentq

    camber = normalize_camber(
        dict(
            BASE,
            family=family,
            inlet_tangent_fraction=0.002,
            outlet_tangent_fraction=0.17,
            inlet_slope_deg=100,
            outlet_slope_deg=-30,
            control_1_location=0.0001,
            control_2_location=0.03,
            control_3_location=0.94,
            control_1_angle_deg=20,
            control_2_angle_deg=-75,
            control_3_angle_deg=10,
        )
    )
    cp = control_points(camber)
    n = len(cp) - 1

    def evaluate(t):
        return sum(comb(n, i) * t**i * (1 - t) ** (n - i) * cp[i] for i in range(n + 1))

    def function(t):
        derivative = sum(
            comb(n - 1, i)
            * t**i
            * (1 - t) ** (n - 1 - i)
            * n
            * (cp[i + 1, 0] - cp[i, 0])
            for i in range(n)
        )
        return np.tan(np.deg2rad(evaluate(t)[1])) * derivative

    stations = np.array([0, 0.00001, 0.01, 0.3, 0.8, 1])
    exact = []
    for xi in stations:
        t = (
            0
            if xi == 0
            else (
                1
                if xi == 1
                else brentq(lambda x: evaluate(x)[0] - xi, 0, 1, xtol=1e-15)
            )
        )
        exact.append(quad(function, 0, t, epsabs=1e-12)[0])
    assert_allclose(
        integrated_tangent(stations, camber, 4001), exact, atol=2e-8, rtol=1e-7
    )


def test_preview_sampling_resolves_highly_concentrated_legacy_turning():
    camber = dict(BASE, turning_location=0.37123, turning_concentration=1000)
    grid = sampling_grid(camber, 401)
    assert np.any(grid == camber["turning_location"])
    assert np.count_nonzero(abs(grid - camber["turning_location"]) < 0.003) > 350
    beta = np.rad2deg(metal_angle(grid, camber))
    middle = 0.5 * (grid[:-1] + grid[1:])
    interpolation = 0.5 * (beta[:-1] + beta[1:])
    assert np.max(abs(np.rad2deg(metal_angle(middle, camber)) - interpolation)) < 0.002


def test_four_point_inputs_are_exactly_degree_elevated_to_five_points(config):
    original = dict(
        BASE,
        family="cubic_bezier",
        inlet_tangent_fraction=0.11,
        outlet_tangent_fraction=0.29,
        inlet_slope_deg=28,
        outlet_slope_deg=-14,
    )
    before = deepcopy(original)
    migrated = elevate_cubic_camber(original)
    source = np.array(
        [[0, -55], [0.11, -55 + 0.11 * 28], [0.71, -20 - 0.29 * -14], [1, -20]]
    )
    t = np.linspace(0, 1, 1001)
    b3 = np.array([comb(3, i) * t**i * (1 - t) ** (3 - i) for i in range(4)]).T
    b4 = np.array([comb(4, i) * t**i * (1 - t) ** (4 - i) for i in range(5)]).T
    expected = b3 @ source
    assert_allclose(b4 @ control_points(migrated), expected, atol=2e-14)
    assert_allclose(
        np.rad2deg(metal_angle(expected[:, 0], migrated)), expected[:, 1], atol=3e-11
    )
    assert original == before
    assert migrated == normalize_camber(original)
    assert set(FAMILIES) == {"turning", "quartic_bezier"}
    config["sections"][0]["camberline"] = original
    copy = migrate_legacy_config(config)
    assert copy["sections"][0]["camberline"]["family"] == "quartic_bezier"
    assert config["sections"][0]["camberline"]["family"] == "cubic_bezier"
    assert migrate_legacy_config(copy) == copy


def test_crossed_control_polygon_is_allowed_when_curve_is_still_single_valued():
    parameters = normalize_camber(
        dict(
            BASE,
            family="quartic_bezier",
            control_1_location=0.8,
            control_2_location=0.2,
            control_3_location=0.7,
            control_1_angle_deg=105,
        )
    )
    points = control_points(parameters)
    t = np.linspace(0, 1, 1001)
    basis = np.array([comb(4, i) * t**i * (1 - t) ** (4 - i) for i in range(5)]).T
    curve = basis @ points
    assert np.all(np.diff(curve[:, 0]) > 0)
    assert_allclose(
        np.rad2deg(metal_angle(curve[:, 0], parameters)), curve[:, 1], atol=3e-11
    )
    assert parameters["control_1_angle_deg"] == 105


def test_folded_horizontal_curve_uses_the_first_branch_for_angles_and_integral():
    from scipy.integrate import quad
    from numpy.polynomial import Polynomial

    parameters = normalize_camber(
        dict(
            BASE,
            family="quartic_bezier",
            control_1_location=1.6,
            control_2_location=-1.2,
            control_3_location=1.4,
            control_1_angle_deg=-15,
            control_2_angle_deg=35,
            control_3_angle_deg=-30,
        )
    )
    points = control_points(parameters)
    t = Polynomial([0, 1])
    horizontal = sum(
        comb(4, i) * t**i * (1 - t) ** (4 - i) * points[i, 0] for i in range(5)
    )
    ordinate = sum(
        comb(4, i) * t**i * (1 - t) ** (4 - i) * points[i, 1] for i in range(5)
    )

    def independent(x):
        if x in (0, 1):
            return np.deg2rad(points[0 if x == 0 else -1, 1])
        roots = (horizontal - x).roots()
        first = min(r.real for r in roots if abs(r.imag) < 1e-10 and 0 <= r.real <= 1)
        return np.deg2rad(ordinate(first))

    stations = np.array([0, 0.13, 0.31, 0.59, 0.87, 1])
    assert_allclose(
        metal_angle(stations, parameters),
        [independent(x) for x in stations],
        atol=1e-12,
    )
    critical = sorted(
        horizontal(r.real)
        for r in horizontal.deriv().roots()
        if abs(r.imag) < 1e-10 and 0 < r.real < 1 and 0 < horizontal(r.real) < 1
    )
    exact = [
        quad(
            lambda x: np.tan(independent(x)),
            0,
            x,
            points=[v for v in critical if v < x],
            epsabs=1e-10,
        )[0]
        for x in stations[1:]
    ]
    assert_allclose(
        integrated_tangent(stations[1:], parameters, 8001), exact, atol=4e-7, rtol=1e-6
    )
    grid = sampling_grid(parameters, 401)
    assert grid[0] == 0 and grid[-1] == 1
    assert np.isfinite(metal_angle(grid, parameters)).all()
