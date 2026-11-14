"""Reuse immutable section laws without changing root queries or geometry."""

from copy import deepcopy
from math import comb
from pathlib import Path

import numpy as np
from numpy.testing import assert_array_equal
import pytest

from turbodash.geometry.blade_parametrization import thickness_models as laws
from turbodash.geometry.impeller import build_impeller, load_config
from turbodash.geometry.impeller import rake as rake_module
from turbodash.geometry.impeller.angles import normalize_camber
from turbodash.geometry.impeller.geometry import _SectionInterpolator, _mapping_for_design
from turbodash.geometry.impeller.mapping import StreamSurfaceMap
from turbodash.geometry.blade_parametrization.edges import square_trailing_edge
from turbodash.geometry.impeller import geometry as kernel
from turbodash.geometry.impeller.meridional.curves import _bezier, _bernstein_constants


@pytest.fixture
def config():
    result = load_config(
        Path(__file__).parents[1]
        / "development/impeller/examples/reversible_impeller_zero_rake.yaml"
    )
    result["numerics"].update(
        streamwise_points=41, spanwise_points=3, integration_points=501
    )
    for section in result["sections"]:
        section["thickness"].update(
            family="naca", trailing_edge_shape="cut_off",
            leading_edge_radius_m=0.0002, maximum_thickness_m=0.006,
            maximum_thickness_location=0.3, trailing_edge_thickness_m=0.001,
            trailing_edge_wedge_angle_deg=7.0,
        )
    return result


@pytest.mark.parametrize("family", ["turning", "quartic", "folded", "blended"])
@pytest.mark.parametrize("mode", ["free", "trailing_edge"])
@pytest.mark.parametrize("rounded", [False, True])
def test_prepared_camber_matches_public_queries_exactly(config, family, mode, rounded):
    config["rake"]["mode"] = mode
    if rounded:
        for section in config["sections"]:
            section["thickness"]["trailing_edge_shape"] = "rounded"
    mapping = _mapping_for_design(config, np.array([0.0, 0.5, 1.0]), False)
    interpolate = _SectionInterpolator(config, mapping)
    rake = rake_module.RakeControl(mapping, config, interpolate)
    control = interpolate(0.5)
    quartic = normalize_camber(dict(
        control["camberline"], family="quartic_bezier",
        control_1_location=0.1, control_2_location=0.62, control_3_location=0.92,
        control_1_angle_deg=-16, control_2_angle_deg=-51, control_3_angle_deg=-8,
    ))
    if family == "quartic":
        control["camberline"] = quartic
    elif family == "folded":
        control["camberline"] = dict(quartic, control_1_location=1.8, control_3_location=-0.8)
    elif family == "blended":
        control["camberline"] = dict(
            control["camberline"],
            _blend=[dict(weight=0.3, parameters=control["camberline"]),
                    dict(weight=0.7, parameters=quartic)],
            _inlet_angle_correction_deg=2.5,
        )
    section_map = mapping.section(0.5)
    prepared = rake_module.prepare_section_camber(section_map, control, 501, rake=rake)
    for u in (np.linspace(0, 1, 41), np.array([0.1, 0.41, 0.83]),
              np.array([1.0]), np.array([0.73, 0.12, 1.0])):
        expected = rake_module.section_camber(section_map, control, u, 501, rake=rake)
        actual = prepared(u)
        assert_array_equal(actual[0], expected[0])
        assert_array_equal(actual[1], expected[1])
        assert actual[2] == expected[2]
        for got, wanted in zip(prepared.points(u), actual[:2]):
            assert_array_equal(got, wanted)


@pytest.mark.parametrize("units", ["dimensional", "normalized"])
@pytest.mark.parametrize("signed", [0.0, 1.0, -1.0])
def test_prepared_naca_matches_original_polynomial_exactly(config, units, signed):
    thickness = deepcopy(config["sections"][0]["thickness"])
    thickness["maximum_thickness_m"] *= signed
    thickness["trailing_edge_thickness_m"] *= signed
    thickness["specification"] = units
    length, leading, trailing = 0.24, 0.173, 0.4
    if units == "normalized":
        for name in ("maximum_thickness", "trailing_edge_thickness", "leading_edge_radius"):
            thickness[name + "_ratio"] = thickness[name + "_m"] / length
    prepared = laws.prepare_full_thickness(thickness, length, leading, trailing)
    for u in (np.r_[0, 1e-15, np.linspace(0, 1, 41), 1.2], np.array([0.3]), 1.0):
        assert_array_equal(prepared(u), laws.full_thickness(u, thickness, length, leading, trailing))
    for u in ([-0.1], [np.nan], [np.inf]):
        with pytest.raises(ValueError):
            prepared(u)


def test_cut_roots_prepare_one_integral_and_polynomial_per_section(config, monkeypatch):
    integral_count, coefficient_count = [], []
    source_integral = rake_module._prepare_integral
    source_coefficients = laws.modified_naca_coefficients

    def integral(*args, **kwargs):
        integral_count.append(1)
        return source_integral(*args, **kwargs)

    def coefficients(*args, **kwargs):
        coefficient_count.append(1)
        return source_coefficients(*args, **kwargs)

    monkeypatch.setattr(rake_module, "_prepare_integral", integral)
    monkeypatch.setattr(laws, "modified_naca_coefficients", coefficients)
    geometry = build_impeller(config, use_cache=False)
    assert len(coefficient_count) == len(geometry.v)
    # The one additional integral anchors the hub's automatic rake reference.
    assert len(integral_count) == len(geometry.v) + 1


def test_section_preparation_has_no_stale_cross_design_cache(config):
    original = build_impeller(config)
    saved = original.plus.copy()
    config["sections"][0]["camberline"]["turning_concentration"] = 3.1
    config["sections"][0]["thickness"]["maximum_thickness_m"] *= 1.3
    changed = build_impeller(config)
    assert not np.array_equal(changed.plus, saved)
    assert_array_equal(original.plus, saved)
    assert_array_equal(build_impeller(config, use_cache=False).plus, changed.plus)


@pytest.mark.parametrize("family", ["ellipse", "cubic_bezier", "quintic_bezier", "smooth_bezier"])
@pytest.mark.parametrize("interior", [False, True])
def test_trusted_source_radius_keeps_exact_inverse_and_wall_arithmetic(config, family, interior):
    config["meridional_family"] = family
    if interior:
        config["blade_edges"].update(leading_hub=0.08, leading_shroud=0.13,
                                     trailing_hub=0.83, trailing_shroud=0.97)
    mapping = _mapping_for_design(config, np.array([0.0, 0.5, 1.0]), False)
    samples = np.r_[0.0, 1e-14, np.linspace(0.01, 0.99, 31), 1 - 1e-14, 1.0]
    for span in (0.0, 0.173, 0.5, 1.0):
        section = mapping.section(span)
        assert_array_equal(section._source_radius(samples),
                           section.from_prime(section.prime_length * samples)[:, 1])
        for scalar in (0.0, 0.37, 1.0):
            query = np.array([scalar])
            assert_array_equal(section._source_radius(query),
                               section.from_prime(section.prime_length * query)[:, 1])


def test_protocol_channel_source_radius_retains_public_mapping(config):
    original = _mapping_for_design(config, np.array([0.0, 1.0]), False)

    class ProtocolChannel:
        def point(self, u, v):
            return original.channel.point(u, v)

        def derivatives(self, u, v):
            return original.channel.derivatives(u, v)

    section = StreamSurfaceMap(ProtocolChannel(), integration_points=501).section(0.4)
    u = np.array([0, 0.2, 0.5, 0.97, 1])
    assert_array_equal(section._source_radius(u),
                       section.from_prime(section.prime_length * u)[:, 1])


def test_generic_square_cut_keeps_exact_results_with_optional_coordinate_callback():
    ordinary_calls, fast_calls, coordinate_calls = [], [], []

    def side(sign, u):
        return np.column_stack((u + sign * (0.03 * (1 + u)), u**2 + sign * 0.1))

    def ordinary(sign, u):
        ordinary_calls.append(u.copy())
        return side(sign, u)

    def fast(sign, u):
        fast_calls.append(u.copy())
        return side(sign, u)

    def prime(sign, u):
        coordinate_calls.append(u.copy())
        return u + sign * (0.03 * (1 + u))

    stations = np.linspace(0, 1, 41)
    expected = square_trailing_edge(ordinary, stations, 1.0)
    actual = square_trailing_edge(fast, stations, 1.0, source_m_prime=prime)
    assert_array_equal(actual[0], expected[0])
    assert_array_equal(actual[1], expected[1])
    assert actual[2] == expected[2]
    assert coordinate_calls
    assert len(ordinary_calls) == len(fast_calls) + len(coordinate_calls)


@pytest.mark.parametrize("camber_family", ["turning", "folded", "blended"])
@pytest.mark.parametrize("signed", [0.0, 1.0, -1.0])
@pytest.mark.parametrize("splitters", [False, True])
def test_coordinate_only_roots_match_full_side_queries_exactly(
    config, monkeypatch, camber_family, signed, splitters
):
    config["construction"].update(splitters=splitters, splitter_length_fraction=0.55)
    for section in config["sections"]:
        section["thickness"]["trailing_edge_thickness_m"] *= signed
        if camber_family in ("folded", "blended"):
            section["camberline"].update(
                family="quartic_bezier", control_1_location=1.8,
                control_2_location=0.62, control_3_location=-0.8,
                control_1_angle_deg=-16, control_2_angle_deg=-51,
                control_3_angle_deg=-8,
            )
    if camber_family == "blended":
        config["sections"][-1]["camberline"]["family"] = "turning"
    actual = build_impeller(config)
    source_cut = kernel.square_trailing_edge

    def full_queries(source_side, stations, cut, transition, *, source_m_prime=None):
        return source_cut(source_side, stations, cut, transition)

    monkeypatch.setattr(kernel, "square_trailing_edge", full_queries)
    expected = build_impeller(config)
    for got, wanted in ((actual, expected), (actual.splitter, expected.splitter)):
        if got is None:
            continue
        for name in ("plus", "minus", "camber", "u", "v"):
            assert_array_equal(getattr(got, name), getattr(wanted, name))
        for got_section, wanted_section in zip(got.sections, wanted.sections):
            assert_array_equal(got_section.side_source_u, wanted_section.side_source_u)
            assert got_section.diagnostics == wanted_section.diagnostics


def test_cut_endpoint_state_is_evaluated_once_per_section(config, monkeypatch):
    from turbodash.geometry.impeller.mapping import StreamSurfaceSection

    queries = []
    original = StreamSurfaceSection._source_radius

    def radius(self, fraction):
        if fraction.shape == (1,) and fraction[0] == 1.0:
            queries.append(self.v)
        return original(self, fraction)

    monkeypatch.setattr(StreamSurfaceSection, "_source_radius", radius)
    geometry = build_impeller(config)
    assert queries == geometry.v.tolist()


@pytest.mark.parametrize("degree", [0, 1, 2, 3, 5, 6, 8, 31, 32, 36])
def test_readonly_bernstein_constants_preserve_original_basis_arithmetic(degree):
    rng = np.random.default_rng(817)
    control = rng.normal(size=(degree + 1, 2))
    u = np.r_[0.0, 1e-15, rng.uniform(0, 1, 31), 1 - 1e-15, 1.0]
    powers = np.arange(degree + 1)
    original_basis = (
        np.array([comb(degree, int(k)) for k in powers])
        * u[..., None] ** powers
        * (1 - u[..., None]) ** (degree - powers)
    )
    assert_array_equal(_bezier(control, u), original_basis @ control)
    for values in _bernstein_constants(min(degree, 31)):
        assert not values.flags.writeable
    assert _bernstein_constants.cache_info().maxsize == 32
