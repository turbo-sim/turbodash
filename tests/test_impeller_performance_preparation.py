"""Retain exact geometry while avoiding redundant section preparation."""

from pathlib import Path

import numpy as np
from numpy.testing import assert_allclose
import pytest

from turbodash.geometry.impeller import build_impeller, load_config
from turbodash.geometry.impeller.geometry import (
    _SectionInterpolator,
    _mapping_for_design,
)
from turbodash.geometry.impeller.mapping import StreamSurfaceSection
from turbodash.geometry.impeller import geometry as kernel
from turbodash.geometry.impeller import rake as rake_module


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
            family="naca",
            trailing_edge_shape="rounded",
            leading_edge_radius_m=0.0002,
            maximum_thickness_m=0.006,
            maximum_thickness_location=0.3,
            trailing_edge_thickness_m=0.001,
            trailing_edge_wedge_angle_deg=0.0,
        )
    return result


def prepared(config, spans):
    mapping = _mapping_for_design(config, np.asarray(spans), False)
    interpolate = _SectionInterpolator(config, mapping)
    return mapping, [interpolate(float(span)) for span in spans]


@pytest.mark.parametrize("family", ["denton", "naca"])
def test_non_circular_camber_does_not_evaluate_a_tip_mapping(
    config, monkeypatch, family
):
    for section in config["sections"]:
        section["thickness"].update(family=family, trailing_edge_shape="cut_off")
    mapping, controls = prepared(config, [0, 0.5, 1])

    def unexpected(*args, **kwargs):
        pytest.fail("A non-circular angle law has no cap azimuth to prepare")

    monkeypatch.setattr(rake_module, "trailing_tip_data", unexpected)
    beta, theta, details = rake_module.section_camber(
        mapping.section(0.5), controls[1], np.linspace(0, 1, 41), 501
    )
    assert np.isfinite(beta).all() and np.isfinite(theta).all()
    assert details["rounded_cap_azimuth_increment_deg"] == 0


@pytest.mark.parametrize("complete", [False, True])
def test_circular_section_reuses_an_already_evaluated_endpoint(
    config, monkeypatch, complete
):
    mapping, controls = prepared(config, [0, 0.5, 1])
    source = kernel.section_camber
    calls = []

    def counted(*args, **kwargs):
        calls.append(np.asarray(args[2]).copy())
        return source(*args, **kwargs)

    monkeypatch.setattr(kernel, "section_camber", counted)
    stations = np.linspace(0, 1, 41) if complete else np.array([0, 0.3, 0.8])
    section = kernel._build_section(mapping, controls[1], stations, 501)
    assert len(calls) == (1 if complete else 2)
    if not complete:
        assert_allclose(calls[-1], [1])
    assert_allclose(section.plus_chart[-1], section.minus_chart[-1], rtol=0, atol=0)


@pytest.mark.parametrize("outlet_angle", [0.0, 45.0, 90.0])
@pytest.mark.parametrize("units", ["dimensional", "normalized"])
def test_channel_end_tip_points_match_the_original_inverse(config, outlet_angle, units):
    config["dimensions"]["outlet_flow_angle_deg"] = outlet_angle
    for name in ("hub", "shroud"):
        config[name]["outlet_angle_deg"] = outlet_angle
    spans = np.linspace(0, 1, 9)
    mapping, _ = prepared(config, spans)
    for index, section in enumerate(config["sections"]):
        section["thickness"]["trailing_edge_thickness_m"] *= 1 - 0.2 * index
        section["thickness"]["trailing_edge_wedge_angle_deg"] = 8 * index
        if units == "normalized":
            length = mapping.section(section["v"]).length_m
            section["thickness"].update(
                specification="normalized",
                trailing_edge_thickness_ratio=section["thickness"][
                    "trailing_edge_thickness_m"
                ]
                / length,
            )
    mapping, controls = prepared(config, spans)
    actual = rake_module._channel_end_tip_points(mapping, spans, controls)
    expected = [
        rake_module.trailing_tip_data(
            StreamSurfaceSection(mapping, float(span)), control
        )[0]
        for span, control in zip(spans, controls)
    ]
    assert actual is not None
    assert_allclose(actual, expected, rtol=0, atol=2e-13)


@pytest.mark.parametrize("fallback", ["interior", "negative"])
def test_non_endpoint_or_reversed_cap_keeps_general_inverse(config, fallback):
    if fallback == "interior":
        config["blade_edges"].update(trailing_hub=0.8, trailing_shroud=0.9)
    else:
        for section in config["sections"]:
            section["thickness"]["trailing_edge_thickness_m"] = -0.001
    spans = np.linspace(0, 1, 5)
    mapping, controls = prepared(config, spans)
    assert rake_module._channel_end_tip_points(mapping, spans, controls) is None
    assert np.isfinite(build_impeller(config).plus).all()


def test_eligible_rounded_rake_does_not_build_dense_section_maps(config, monkeypatch):
    import turbodash.geometry.impeller.mapping as mapping_module

    spans = np.array([0, 0.5, 1])
    mapping = _mapping_for_design(config, spans, False)
    interpolate = _SectionInterpolator(config, mapping)

    def unexpected(*args, **kwargs):
        pytest.fail("Channel-end cap rake needs no extra section integration tables")

    monkeypatch.setattr(mapping_module, "StreamSurfaceSection", unexpected)
    control = rake_module.RakeControl(mapping, config, interpolate)
    assert np.isfinite(control.edge_prime(spans)).all()
    assert control.target(0.5) == pytest.approx(control.reference)


@pytest.mark.parametrize("family", ["turning", "quartic_bezier"])
def test_terminal_inputs_match_full_resolved_controls(config, family):
    for index, section in enumerate(config["sections"]):
        section["camberline"]["family"] = family
        section["thickness"]["trailing_edge_wedge_angle_deg"] = 8 * index
    spans = np.linspace(0, 1, 129)
    mapping, _ = prepared(config, spans[[0, 64, -1]])
    interpolate = _SectionInterpolator(config, mapping)
    inputs = interpolate.terminal_cap_inputs(spans)
    full = [interpolate(float(span)) for span in spans]
    expected = (
        [c["thickness"]["trailing_edge_thickness_m"] for c in full],
        [c["thickness"]["trailing_edge_wedge_angle_deg"] for c in full],
        [c["camberline"]["outlet_metal_angle_deg"] for c in full],
    )
    assert_allclose(inputs, expected, rtol=0, atol=0)
    actual_points = rake_module._channel_end_tip_points(
        mapping, spans, terminal_inputs=inputs
    )
    full_points = rake_module._channel_end_tip_points(mapping, spans, full)
    assert_allclose(actual_points, full_points, rtol=0, atol=2e-15)


def test_rake_terminal_sampling_does_not_interpolate_full_controls(config, monkeypatch):
    spans = np.array([0, 0.5, 1])
    mapping = _mapping_for_design(config, spans, False)
    interpolate = _SectionInterpolator(config, mapping)
    source = _SectionInterpolator.__call__
    calls = []

    def counted(self, span):
        calls.append(float(span))
        return source(self, span)

    monkeypatch.setattr(_SectionInterpolator, "__call__", counted)
    control = rake_module.RakeControl(mapping, config, interpolate)
    assert calls == [0.0]  # The free hub azimuth alone needs its complete law.
    assert np.isfinite(control.edge_prime(spans)).all()


def test_circle_xyz_work_is_bounded_by_its_two_sides_and_camber(config, monkeypatch):
    mapping, controls = prepared(config, [0, 0.5, 1])
    source = kernel._xyz
    point_counts = []

    def counted(zr, theta):
        point_counts.append(np.broadcast_arrays(np.asarray(zr)[..., 0], theta)[0].size)
        return source(zr, theta)

    monkeypatch.setattr(kernel, "_xyz", counted)
    section = kernel._build_section(mapping, controls[1], np.linspace(0, 1, 41), 501)
    assert sum(point_counts) <= 3 * len(section.u)
    assert np.isfinite(section.measured_thickness_m).all()
