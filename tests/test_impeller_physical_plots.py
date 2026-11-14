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
    scenes = plots.build_scenes(geometry)
    assert config == config_before and geometry.config == config_before
    for before, actual in zip(
        arrays_before, (geometry.plus, geometry.minus, geometry.camber)
    ):
        assert_array_equal(before, actual)
    return geometry, scenes


def test_default_normalized_axes_keep_actual_distances_and_existing_laws(case):
    geometry, scenes = case
    for key in ("angles", "thickness"):
        for curve, section in zip(
            scenes[key]["curves"], (geometry.sections[0], geometry.sections[-1])
        ):
            q = np.asarray(curve["coordinates"]["m_prime"])
            u = q / section.mapping.prime_length
            assert q[0] == 0
            assert q[-1] == section.mapping.prime_length
            assert len(q) >= 601
            assert np.all(np.diff(q) > 0)
            assert_array_equal(curve["coordinates"]["m_prime_normalized"], u)
            assert_array_equal(np.asarray(curve["coordinates"]["m_prime_normalized"])[[0, -1]], [0, 1])
            physical = np.asarray(curve["coordinates"]["m"])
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
            assert_allclose(curve["y"], expected, rtol=2e-12, atol=1e-11)
    # Both normalized curves end at 1 but retain distinct actual extents.
    ends = [
        curve["coordinates"]["m_prime"][-1] for curve in scenes["angles"]["curves"]
    ]
    assert not np.isclose(ends[0], ends[1])
    assert not np.isclose(ends[0], 1)
    assert not np.isclose(ends[1], 1)


def test_profile_scene_repeats_a_single_complete_outline_at_actual_pitch(case):
    geometry, scenes = case
    scene = scenes["profiles"]
    outline = np.asarray(scene["curves"]["section"]["conformal"])
    assert len(outline) >= 1201
    assert_array_equal(outline[0], outline[-1])
    assert np.any(np.diff(outline[:, 0]) > 0) and np.any(np.diff(outline[:, 0]) < 0)
    assert len(scene["offsets"]) == geometry.blade_count
    assert_allclose(
        scene["offsets"][:3], [0, -2 * np.pi / geometry.blade_count, 2 * np.pi / geometry.blade_count]
    )
    for offset, values in zip(scene["offsets"], scene["matrices"]):
        matrix = np.asarray(values).reshape((4, 4), order="F")
        expected = [[np.cos(offset), -np.sin(offset)], [np.sin(offset), np.cos(offset)]]
        assert_allclose(matrix[:2, :2], expected, atol=0)


def test_profile_coordinates_keep_side_protrusions_and_reference_profile_points(case):
    geometry, scenes = case
    for span, section in ((0.0, geometry.sections[0]), (1.0, geometry.sections[-1])):
        packet = scenes["profiles"] if span == 0 else plots.profile_section_data(geometry, span)
        profile = packet["curves"]["section"]
        outline = np.asarray(profile["conformal"])
        q = outline[:, 0]
        theta = outline[:, 1] + section.theta[0]
        physical = np.asarray(profile["local_circumference"])[:, 0]
        # Offset sides can extend past the reference camber LE/TE. Their true
        # physical coordinates must remain signed rather than clipped to [0,L].
        assert q.min() < 0 and q.max() > section.mapping.prime_length
        assert physical.min() < 0 and physical.max() > 1000 * section.mapping.length_m
        normalized_prime = q / section.mapping.prime_length
        normalized_physical = physical / (1000 * section.mapping.length_m)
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
    geometry, scenes = case
    for key in ("angles", "thickness"):
        for curve, section in zip(
            scenes[key]["curves"], (geometry.sections[0], geometry.sections[-1])
        ):
            coordinates = curve["coordinates"]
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


def test_scene_build_evaluates_only_the_selected_dense_profile(case, monkeypatch):
    geometry, _ = case
    original = plots._profile_section
    sampled = []

    def selected_only(geometry, section, count):
        sampled.append(section.parameters["v"])
        return original(geometry, section, count)

    monkeypatch.setattr(plots, "_profile_section", selected_only)
    scenes = plots.build_scenes(geometry, span=0.37)
    assert sampled == [0.37]
    assert scenes["profiles"]["span"] == 0.37
    assert set(scenes) == {"angles", "thickness", "profiles", "maps"}
    assert "maps" not in scenes["angles"]
    assert "maps" not in scenes["thickness"]
