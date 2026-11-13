"""Independent scalar contracts for reusable blade/vane thickness families."""

from copy import deepcopy

import numpy as np
from numpy.testing import assert_allclose, assert_array_equal
import pytest

from turbodash.geometry.blade_parametrization.geometry import denton_thickness
from turbodash.geometry.blade_parametrization.parameters import DEFAULTS
from turbodash.geometry.blade_parametrization.thickness_models import (
    DEFAULT_LEADING_EDGE_RADIUS_M,
    default_leading_edge_radius,
    family_of,
    full_thickness,
    leading_edge_radius,
    resolved_thickness,
    sampling_grid,
    thickness_distribution,
)


def physical_denton(length):
    data = deepcopy(DEFAULTS["thickness"])
    for name in (
        "maximum_thickness",
        "leading_edge_thickness",
        "trailing_edge_thickness",
    ):
        data[name + "_m"] = data.pop(name + "_ratio") * length
    data.update(
        leading_edge_fraction=0.08,
        trailing_edge_fraction=0.08,
        trailing_edge_rounding_exponent=3.0,
    )
    return data


@pytest.mark.parametrize("length", [0.02, 0.2, 2.0])
def test_denton_dispatch_preserves_historical_evaluation_bit_for_bit(length):
    data = physical_denton(length)
    saved = deepcopy(data)
    ratio = deepcopy(data)
    for name in (
        "maximum_thickness",
        "leading_edge_thickness",
        "trailing_edge_thickness",
    ):
        ratio[name + "_ratio"] = ratio.pop(name + "_m") / length
    u = np.r_[0, 1e-14, np.linspace(0, 1, 201), 1 - 1e-14, 1]
    expected = denton_thickness(u, ratio)
    actual = thickness_distribution(u, data, length)
    assert_array_equal(actual[0], length * expected[0])
    assert_array_equal(actual[1], length * expected[1])
    assert data == saved and family_of(data) == "denton" and "family" not in data


def test_modified_naca_uses_existing_turbodash_five_constraints():
    from turbodash.geometry.blade_parametrization.naca import modified_naca_coefficients

    p = dict(
        family="naca",
        maximum_thickness_m=0.006,
        maximum_thickness_location=0.37,
        leading_edge_radius_m=0.00025,
        trailing_edge_thickness_m=0.0008,
        trailing_edge_wedge_angle_deg=9.0,
    )
    leading, trailing = 0.18, 0.24
    coeff = modified_naca_coefficients(
        p["maximum_thickness_location"],
        0.006,
        0.0008,
        np.sqrt(2 * 0.00025 * leading),
        -trailing * np.tan(np.deg2rad(4.5)),
    )
    a, b, c, d, e = coeff
    mu = p["maximum_thickness_location"]
    assert a == pytest.approx(np.sqrt(2 * 0.00025 * leading))
    assert a * np.sqrt(
        mu
    ) + b * mu + c * mu**2 + d * mu**3 + e * mu**4 == pytest.approx(0.003)
    assert a / (
        2 * np.sqrt(mu)
    ) + b + 2 * c * mu + 3 * d * mu**2 + 4 * e * mu**3 == pytest.approx(
        0, abs=1e-16
    )
    assert sum(coeff) == pytest.approx(0.0004)
    assert 0.5 * a + b + 2 * c + 3 * d + 4 * e == pytest.approx(
        -trailing * np.tan(np.deg2rad(4.5))
    )
    values = full_thickness([0, mu, 1], p, 0.12, leading, trailing)
    assert_array_equal(values, [0, 0.006, 0.0008])
    half = 0.5 * full_thickness(1e-16, p, 0.12, leading, trailing)
    assert half**2 / (2 * leading * 1e-16) == pytest.approx(0.00025, rel=1e-6)
    assert mu in sampling_grid(p, 101)


def test_naca_sampling_uses_only_its_active_shape_parameters():
    parameters = dict(
        family="naca",
        maximum_thickness_m=0.006,
        maximum_thickness_location=0.37,
        leading_edge_radius_m=0.00025,
        trailing_edge_thickness_m=0.0008,
        trailing_edge_wedge_angle_deg=9.0,
    )
    legacy_fields = dict(
        leading_edge_fraction=0.12,
        trailing_edge_fraction=0.11,
        leading_edge_rounding_exponent=2.2,
        trailing_edge_rounding_exponent=4.1,
        leading_edge_fullness=0.7,
        trailing_edge_fullness=0.4,
    )
    grid = sampling_grid(parameters, 21)
    assert_array_equal(grid, sampling_grid(parameters | legacy_fields, 21))
    assert_array_equal(grid[[0, -1]], [0, 1])
    assert parameters["maximum_thickness_location"] in grid
    assert np.all(np.diff(grid) > 0)
    assert len(grid) <= 3 * 21
    # Removing the irrelevant sampling knots never changes the NACA law.
    assert_array_equal(
        full_thickness(grid, parameters, 0.15),
        full_thickness(grid, parameters | legacy_fields, 0.15),
    )


def test_shared_naca_matches_the_archived_coefficient_solve():
    from turbodash.geometry.blade_parametrization.naca import (
        modified_naca_half_thickness,
    )

    # Independent transcription of the original Turbodash dimensionless system.
    u = np.linspace(0, 1, 41)
    chord, mu, maximum, trailing, wedge, radius = (
        0.2,
        0.32,
        0.007,
        0.001,
        np.deg2rad(6),
        0.0002,
    )
    matrix = np.array(
        [
            [1, 0, 0, 0, 0],
            [np.sqrt(mu), mu, mu**2, mu**3, mu**4],
            [0.5 / np.sqrt(mu), 1, 2 * mu, 3 * mu**2, 4 * mu**3],
            [1, 1, 1, 1, 1],
            [0.5, 1, 2, 3, 4],
        ]
    )
    rhs = [
        np.sqrt(2 * radius / chord),
        0.5 * maximum / chord,
        0,
        0.5 * trailing / chord,
        -np.tan(wedge / 2),
    ]
    a, b, c, d, e = np.linalg.solve(matrix, rhs)
    expected = chord * (a * np.sqrt(u) + b * u + c * u**2 + d * u**3 + e * u**4)
    actual = modified_naca_half_thickness(
        u, chord, mu, maximum, trailing, wedge, radius
    )
    assert_allclose(actual, expected, rtol=5e-13, atol=2e-17)


def test_normalized_thickness_scales_with_meridional_length_not_inactive_snapshots():
    p = dict(
        family="naca",
        specification="normalized",
        maximum_thickness_ratio=0.04,
        leading_edge_radius_ratio=0.001,
        trailing_edge_thickness_ratio=0.006,
        maximum_thickness_location=0.35,
        maximum_thickness_m=99.0,
    )
    first = full_thickness([0.01, 0.35, 1], p, 0.2, 0.24)
    doubled = full_thickness([0.01, 0.35, 1], p, 0.4, 0.48)
    assert_allclose(doubled, 2 * first, rtol=0, atol=1e-17)
    assert first[1] == 0.008
    assert resolved_thickness(p, 0.2)["leading_edge_radius_m"] == 0.0002


@pytest.fixture
def naca():
    return dict(
        family="naca",
        leading_edge_radius_m=0.0001,
        maximum_thickness_m=0.006,
        maximum_thickness_location=0.35,
        trailing_edge_thickness_m=0.0015,
    )


def test_legacy_simple_family_name_now_evaluates_the_modified_naca_law(naca):
    u = np.linspace(0, 1, 101)
    legacy = naca | {"family": "impeller"}
    expected = naca | {"family": "naca"}
    assert family_of(legacy) == "naca"
    assert_array_equal(
        full_thickness(u, legacy, 0.15), full_thickness(u, expected, 0.15)
    )


def test_odd_and_negative_new_profiles_are_evaluated_without_feasibility_clipping(
    naca,
):
    p = naca | dict(leading_edge_radius_m=0.1, trailing_edge_thickness_m=-0.003)
    values = full_thickness(sampling_grid(p, 301), p, 0.15)
    assert np.isfinite(values).all()
    assert values.min() < 0 and values.max() > p["maximum_thickness_m"]
    negative = full_thickness(
        [0.2, 0.5, 1], dict(family="naca", maximum_thickness_m=-0.005), 0.15
    )
    assert np.all(negative < 0)


def test_radius_default_can_match_existing_denton_when_a_metric_is_known():
    p = physical_denton(0.15)
    metric = 0.23
    expected = (
        p["leading_edge_thickness_m"] ** 2
        * p["leading_edge_rounding_exponent"]
        / (8 * p["leading_edge_fraction"] * metric)
    )
    assert default_leading_edge_radius(p, metric) == expected
    assert resolved_thickness(p, 0.15, metric)["leading_edge_radius_m"] == expected
    assert (
        resolved_thickness(p, 0.15)["leading_edge_radius_m"]
        == DEFAULT_LEADING_EDGE_RADIUS_M
    )
    assert "leading_edge_radius_m" not in p and "family" not in p


@pytest.mark.parametrize(
    "updates,match",
    [
        (dict(maximum_thickness_location=0), "maximum_thickness_location"),
        (dict(maximum_thickness_location=1), "maximum_thickness_location"),
        (dict(leading_edge_radius_m=-1), "leading_edge_radius_m"),
        (dict(maximum_thickness_m=np.inf), "maximum_thickness_m"),
    ],
)
def test_only_mathematical_and_finite_domains_are_rejected(naca, updates, match):
    with pytest.raises(ValueError, match=match):
        full_thickness([0.0, 0.5, 1], naca | updates, 0.15)


def test_reusable_law_needs_no_impeller_objects(naca):
    # A diffuser or a flat profile supplies its own physical coordinate metric.
    values = full_thickness(np.linspace(0, 1, 17), naca, 0.08, leading_metric_m=0.09)
    assert values.shape == (17,) and np.isfinite(values).all()
