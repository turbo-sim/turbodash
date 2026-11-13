"""Dimensional distribution axes and complete periodic section outlines."""

from copy import deepcopy

import numpy as np
from numpy.testing import assert_allclose, assert_array_equal
import pytest

from turbodash.apps.app_impeller import model, plots, thickness_controls
from turbodash.geometry.blade_parametrization.geometry import (
    denton_thickness,
    turning_angle,
)
from turbodash.geometry.impeller import build_impeller
from turbodash.geometry.impeller.config import _section_thickness


@pytest.fixture(scope="module")
def case():
    # Preserve the rounded legacy law, including its side protrusions and seams.
    config = thickness_controls.select_family(model.default_config(), "denton", "all")
    config["numerics"].update(
        streamwise_points=41, spanwise_points=5, integration_points=501
    )
    config["blade_count"] = 17
    config["rake"]["angle_deg"] = 3.75
    geometry = build_impeller(config)
    config_before = deepcopy(config)
    arrays_before = [
        value.copy() for value in (geometry.plus, geometry.minus, geometry.camber)
    ]
    figures = plots.build_figures(geometry, display_points=601, stacking_points=65)
    assert config == config_before and geometry.config == config_before
    for before, actual in zip(
        arrays_before, (geometry.plus, geometry.minus, geometry.camber)
    ):
        assert_array_equal(before, actual)
    return geometry, figures


def test_default_normalized_axes_keep_actual_distances_and_existing_laws(case):
    geometry, figures = case
    for key in ("angles", "thickness"):
        figure = figures[key]
        assert figure.layout.meta["coordinate_axis"] is True
        assert figure.layout.meta["coordinate_kind"] == "m_prime_normalized"
        assert "m′/m′tot" in figure.layout.xaxis.title.text
        for trace, section in zip(
            figure.data, (geometry.sections[0], geometry.sections[-1])
        ):
            q = np.asarray(trace.meta["coordinates"]["m_prime"])
            u = q / section.mapping.prime_length
            assert q[0] == 0
            assert q[-1] == section.mapping.prime_length
            assert len(q) >= 601
            assert np.all(np.diff(q) > 0)
            assert trace.meta["x_kind"] == "m_prime_normalized"
            assert_array_equal(q, trace.meta["coordinates"]["m_prime"])
            assert_array_equal(trace.x, u)
            assert_array_equal(np.asarray(trace.x)[[0, -1]], [0, 1])
            physical = np.asarray(trace.meta["coordinates"]["m"])
            assert_allclose(
                physical[[0, -1]], [0, 1000 * section.mapping.length_m], atol=1e-12
            )
            assert_allclose(
                physical,
                1000
                * section.mapping.physical_distance(section.mapping.u_from_prime(q)),
                rtol=0,
                atol=0,
            )
            if key == "angles":
                expected = np.degrees(
                    turning_angle(u, section.parameters["camberline"])
                )
            else:
                law = _section_thickness(section.parameters, section.mapping.length_m)
                expected = 1000 * section.mapping.length_m * denton_thickness(u, law)[1]
            assert_allclose(trace.y, expected, rtol=2e-12, atol=1e-11)
    # Both normalized curves end at 1 but retain distinct actual extents.
    ends = [
        trace.meta["coordinates"]["m_prime"][-1] for trace in figures["angles"].data
    ]
    assert not np.isclose(ends[0], ends[1])
    assert not np.isclose(ends[0], 1)
    assert not np.isclose(ends[1], 1)


def test_profiles_are_three_complete_adjacent_blades_at_the_actual_pitch(case):
    geometry, figures = case
    figure = figures["profiles"]
    assert figure.layout.meta["coordinate_equal_scale"] is True
    assert figure.layout.yaxis.scaleanchor is None
    assert "[rad]" in figure.layout.yaxis.title.text
    assert len(figure.data) == 6
    assert [trace.visible for trace in figure.data] == [True] * 3 + [False] * 3
    for name, traces in (("Hub", figure.data[:3]), ("Shroud", figure.data[3:])):
        assert [trace.meta["blade_index"] for trace in traces] == [-1, 0, 1]
        assert all(trace.meta["section"] == name for trace in traces)
        assert [trace.showlegend for trace in traces] == [False, True, False]
        center = traces[1]
        assert len(center.x) >= 1201
        assert center.x[0] == center.x[-1] and center.y[0] == center.y[-1]
        assert np.any(np.diff(center.x) > 0) and np.any(np.diff(center.x) < 0)
        assert center.line.dash == "solid"
        for trace in traces:
            assert_array_equal(trace.x, center.x)
            assert_allclose(
                np.asarray(trace.y) - np.asarray(center.y),
                trace.meta["blade_index"] * 2 * np.pi / geometry.blade_count,
                rtol=0,
                atol=2e-16,
            )


def test_profile_coordinates_keep_side_protrusions_and_reference_profile_points(case):
    geometry, figures = case
    for trace_index, section in ((1, geometry.sections[0]), (4, geometry.sections[-1])):
        trace = figures["profiles"].data[trace_index]
        q = np.asarray(trace.meta["coordinates"]["m_prime"])
        theta = np.asarray(trace.y)
        physical = np.asarray(trace.meta["coordinates"]["m"])
        # Offset sides can extend past the reference camber LE/TE. Their true
        # physical coordinates must remain signed rather than clipped to [0,L].
        assert q.min() < 0 and q.max() > section.mapping.prime_length
        assert physical.min() < 0 and physical.max() > 1000 * section.mapping.length_m
        assert_array_equal(q, trace.meta["coordinates"]["m_prime"])
        normalized_prime = np.asarray(trace.meta["coordinates"]["m_prime_normalized"])
        normalized_physical = np.asarray(trace.meta["coordinates"]["m_normalized"])
        assert_array_equal(normalized_prime, q / section.mapping.prime_length)
        assert_array_equal(trace.x, normalized_prime)
        assert_allclose(
            normalized_physical,
            physical / (1000 * section.mapping.length_m),
            rtol=2e-16,
            atol=2e-16,
        )
        assert normalized_prime.min() < 0 and normalized_prime.max() > 1
        assert normalized_physical.min() < 0 and normalized_physical.max() > 1
        assert_allclose(
            physical,
            1000 * section.mapping.physical_distance(section.mapping.u_from_prime(q)),
            rtol=0,
            atol=0,
        )
        # All exact feature stations present in the authoritative section are
        # also present in this denser display; compare both full profile sides.
        feature_u = [
            0.0,
            1.0,
            section.parameters["thickness"]["maximum_thickness_location"],
            section.parameters["thickness"]["leading_edge_fraction"],
            1 - section.parameters["thickness"]["trailing_edge_fraction"],
        ]
        for value in feature_u:
            index = np.flatnonzero(np.isclose(section.u, value, rtol=0, atol=1e-14))[0]
            for chart in (section.plus_chart, section.minus_chart):
                matches = np.isclose(q, chart[index, 0], rtol=0, atol=1e-13)
                assert np.any(matches)
                assert np.min(np.abs(theta[matches] - chart[index, 1])) < 1e-12


def test_each_section_supplies_distinct_normalized_distance_axes(case):
    geometry, figures = case
    for key in ("angles", "thickness"):
        for trace, section in zip(
            figures[key].data, (geometry.sections[0], geometry.sections[-1])
        ):
            coordinates = trace.meta["coordinates"]
            assert set(coordinates) == {
                "m_prime",
                "m",
                "m_prime_normalized",
                "m_normalized",
            }
            prime_fraction = np.asarray(coordinates["m_prime_normalized"])
            physical_fraction = np.asarray(coordinates["m_normalized"])
            assert_allclose(prime_fraction[[0, -1]], [0, 1], rtol=0, atol=0)
            assert_allclose(physical_fraction[[0, -1]], [0, 1], atol=1e-15)
            assert_array_equal(
                prime_fraction,
                np.asarray(coordinates["m_prime"]) / section.mapping.prime_length,
            )
            assert_allclose(
                physical_fraction,
                np.asarray(coordinates["m"]) / (1000 * section.mapping.length_m),
                rtol=2e-16,
                atol=2e-16,
            )
            # Changing section radius makes physical and conformal fractions
            # genuinely different; neither may be substituted for the other.
            assert np.max(np.abs(prime_fraction - physical_fraction)) > 0.05


def test_active_figures_skip_unused_spanwise_plot(case, monkeypatch):
    geometry, _ = case

    def unexpected(*args):
        raise AssertionError(
            "The hidden stacking plot must not evaluate span sections."
        )

    monkeypatch.setattr(plots, "_stacking_samples", unexpected)
    figures = plots.build_figures(
        geometry, display_points=601, stacking_points=65, include_stacking=False
    )
    assert set(figures) == {"angles", "thickness", "profiles", "channel"}
