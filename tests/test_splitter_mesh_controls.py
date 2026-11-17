"""Shared three-input sizing for separate main-blade and splitter walls."""

import json

import numpy as np
import pytest

from turbodash.meshing.controls import next_refinement_scale, resolve_controls


def wall(center=(0., 0.), radii=(.5, .5), *, pitch=20., reverse=False):
    angle = np.linspace(0, 2 * np.pi, 201)
    points = np.asarray(center) + np.column_stack((
        radii[0] * np.cos(angle), radii[1] * np.sin(angle)))
    if reverse:
        points = points[::-1]
    return {"pitch": pitch, "blade_curve": {"x": points[:, 0], "y": points[:, 1]}}


def outer(extent=20.):
    return {"periodic_left": [[-extent, -extent], [-extent, extent]],
            "periodic_right": [[extent, -extent], [extent, extent]],
            "inlet": [[-extent, extent], [extent, extent]],
            "outlet": [[-extent, -extent], [extent, -extent]]}


def resolve(main, splitter, **changes):
    inputs = dict(target_size=.8, first_height=.001, growth_ratio=1.2,
                  curvature_elements=0)
    inputs.update(changes)
    return resolve_controls(main, outer(), wall_blades={"main_blade": main, "splitter": splitter}, **inputs)


def test_opposing_walls_limit_both_stacks_and_leave_a_core_gap():
    main, splitter = wall(), wall((1.08, 0.))
    result = resolve(main, splitter)
    info = result["diagnostics"]
    stack = info["nominal_profile"]["stack_thickness"]
    assert info["sampled_minimum_passage_clearance"] == pytest.approx(.08)
    assert stack <= .45 * .08
    assert 2 * stack < .08
    assert not info["nominal_profile"]["target_reached"]
    assert result["numerics"]["inflation_layers"]["first_height"] == .001
    for values in info["walls"].values():
        assert values["sampled_minimum_other_wall_clearance"] == pytest.approx(.08)
        assert values["sampled_minimum_outer_clearance"] > 18


def test_confined_stack_refines_tangential_spacing_without_changing_normal_inputs():
    main, splitter = wall(), wall((1.08, 0.))
    uncapped = resolve(main, splitter, outer_tangential_aspect_limit=1e6)
    coupled = resolve(main, splitter)
    a, b = uncapped["diagnostics"], coupled["diagnostics"]
    assert not a["nominal_profile"]["target_reached"]
    assert b["nominal_profile"] == a["nominal_profile"]
    assert b["extent_profile_before_growth_cap"] == a["extent_profile_before_growth_cap"]
    assert coupled["numerics"]["inflation_layers"] == uncapped["numerics"]["inflation_layers"]
    assert coupled["numerics"]["domain_size"] == uncapped["numerics"]["domain_size"] == .8
    assert coupled["numerics"]["blade_size"] < uncapped["numerics"]["blade_size"] / 10
    assert b["wall_spacing_cap"]["active"]
    assert b["wall_spacing_cap"]["requested_blade_size"] == .2
    assert b["wall_spacing_cap"]["resolved_last_height"] == b["nominal_profile"]["last_height"]
    for name in ("main_blade", "splitter"):
        before, after = a["walls"][name], b["walls"][name]
        assert before["last_layer_aspect_ratio_estimate"]["median"] > 10
        assert after["last_layer_aspect_ratio_estimate"]["max"] <= 2 * (1 + 1e-12)
        assert after["requested_tangential_spacing_estimate"] == before["tangential_spacing_estimate"]


def test_confined_refinement_family_keeps_supported_exit_aspect_at_every_level():
    main, splitter = wall(), wall((1.08, 0.))
    for scale in (1., 1.4, 1.4**2):
        result = resolve(main, splitter, target_size=.8 / scale, first_height=.001 / scale)
        info = result["diagnostics"]
        assert result["numerics"]["inflation_layers"]["first_height"] == .001 / scale
        assert info["requested_growth_ratio"] == info["effective_growth_ratio"] == 1.2
        assert info["nominal_profile"]["stack_thickness"] <= .45 * .08
        assert not info["nominal_profile"]["target_reached"]
        assert info["wall_spacing_cap"]["active"]
        assert info["last_layer_aspect_ratio_estimate"]["median"] == pytest.approx(2.)
        assert info["tangential_spacing_estimate"]["max"] < info["requested_tangential_spacing_estimate"]["min"]


@pytest.mark.parametrize("limit", [0, -1, True, float("nan"), float("inf")])
def test_exit_aspect_policy_rejects_only_invalid_numerical_values(limit):
    with pytest.raises(ValueError, match="outer_tangential_aspect_limit"):
        resolve(wall(), wall((1.08, 0.)), outer_tangential_aspect_limit=limit)


def test_neighbouring_passage_wall_images_can_be_the_nearest_opposing_wall():
    main, splitter = wall(pitch=4), wall((2.8, 0.), pitch=4)
    result = resolve(main, splitter)
    info = result["diagnostics"]
    assert info["periodic_wall_images_included"]
    assert info["periodic_pitch"] == 4
    assert info["walls"]["main_blade"]["sampled_minimum_other_wall_clearance"] == pytest.approx(1.8)
    assert info["walls"]["main_blade"]["sampled_minimum_periodic_image_clearance"] == pytest.approx(.2)
    assert info["sampled_minimum_passage_clearance"] == pytest.approx(.2)
    assert info["nominal_profile"]["stack_thickness"] <= .09


def test_own_solid_thickness_is_not_treated_as_available_fluid_clearance():
    main = wall(radii=(1., .01))
    splitter = wall((8., 0.), radii=(1., .5))
    result = resolve(main, splitter)
    info = result["diagnostics"]
    assert info["sampled_minimum_passage_clearance"] == pytest.approx(6.)
    assert info["nominal_profile"]["stack_thickness"] > .02
    assert info["nominal_profile"]["target_reached"]


def test_reversing_one_contour_does_not_change_sizing_or_add_fictitious_join_edges():
    main = wall(radii=(1., .1))
    splitter = wall((3., 0.), radii=(.3, .05))
    reversed_splitter = wall((3., 0.), radii=(.3, .05), reverse=True)
    a = resolve(main, splitter, curvature_elements=100)
    b = resolve(main, reversed_splitter, curvature_elements=100)
    assert a["numerics"] == b["numerics"]
    assert a["diagnostics"]["walls"]["splitter"]["samples"] == 200
    assert a["diagnostics"]["walls"]["splitter"]["maximum_curvature"] == pytest.approx(
        b["diagnostics"]["walls"]["splitter"]["maximum_curvature"])


def test_one_named_wall_keeps_unconfined_single_blade_numerics():
    main = wall(pitch=100.)
    options = dict(target_size=.4, first_height=.001, growth_ratio=1.2)
    original = resolve_controls(main, outer(), **options)
    named = resolve_controls(main, outer(), wall_blades={"main_blade": main}, **options)
    assert original["numerics"] == named["numerics"]


def test_refinement_changes_resolution_without_new_sizes_or_first_height_adjustment():
    main, splitter = wall(), wall((6., 0.))
    coarse = resolve(main, splitter)
    fine = resolve(main, splitter, target_size=.8 / 1.4, first_height=.001 / 1.4)
    for key in ("blade_size", "domain_size"):
        assert coarse["numerics"][key] / fine["numerics"][key] == pytest.approx(1.4)
    assert coarse["diagnostics"]["nominal_profile"]["layers"] == fine["diagnostics"]["nominal_profile"]["layers"]
    assert coarse["diagnostics"]["nominal_profile"]["stack_thickness"] / fine["diagnostics"]["nominal_profile"]["stack_thickness"] == pytest.approx(1.4)


def test_insufficient_or_intersecting_clearance_stays_a_diagnostic():
    main, splitter = wall(), wall((1., 0.))
    result = resolve(main, splitter)
    assert result["numerics"]["inflation_layers"]["first_height"] == .001
    assert result["diagnostics"]["first_height_exceeds_sampled_allowance"]
    assert result["diagnostics"]["nominal_profile"]["layers"] == 1
    # Reports remain strict JSON even when no optional periodic pitch exists.
    main.pop("pitch")
    result = resolve(main, splitter)
    assert not result["diagnostics"]["periodic_wall_images_included"]
    json.dumps(result, allow_nan=False)


def test_refinement_probe_fits_measured_power_instead_of_uniform_area_scaling():
    samples = [(1., 8670), (1.4, 13607)]
    target = 8670 * 1.4**2
    scale = next_refinement_scale(samples, target)
    exponent = np.log(13607 / 8670) / np.log(1.4)
    assert scale == pytest.approx((target / 8670)**(1 / exponent))
    assert scale > 1.4 * np.sqrt(target / 13607)


def test_bracketed_probe_uses_nearest_scale_bracket_and_never_repeats_endpoints():
    samples = [(1., 8670), (1.4, 13607), (1.56453, 14349), (2.19034, 23660)]
    proposal = next_refinement_scale(samples, 8670 * 1.4**2)
    assert 1.56453 < proposal < 2.19034
    # A near-endpoint target still gives a distinct interior probe instead of
    # repeatedly asking Gmsh for a previously generated resolution.
    assert 1.56453 < next_refinement_scale(samples, 14349.00001) < 2.19034


@pytest.mark.parametrize("samples,target,interval", [
    ([(1., 1000), (1.4, 1000)], 3000, (1.4, 2.8)),
    ([(1., 1000), (1.4, 900)], 3000, (1.4, 2.8)),
    ([(1., 1000), (1.4, 1500)], 300, (.5, 1.)),
])
def test_flat_or_nonmonotonic_counts_have_bounded_finite_expansion(samples, target, interval):
    value = next_refinement_scale(samples, target)
    assert np.isfinite(value) and interval[0] <= value <= interval[1]


def test_nonmonotonic_response_uses_narrowest_actual_straddling_bracket():
    samples = [(1., 1000), (1.2, 2200), (1.3, 1400), (2., 3000)]
    assert 1.2 < next_refinement_scale(samples, 2000) < 1.3
    assert next_refinement_scale(samples, 1400) == 1.3


def test_automatic_probes_reach_discrete_subquadratic_count_tolerance():
    # A deterministic count response anchored in the observed splitter study,
    # including its reduced response across a layer/algorithm transition.
    scales = np.array([1., 1.4, 1.56453, 2.19034, 2.38805])
    counts = np.array([8670, 13607, 14349, 23660, 25482])

    def measured(scale):
        return round(np.exp(np.interp(np.log(scale), np.log(scales), np.log(counts))) / 10) * 10

    samples = [(1., 8670), (1.4, 13607)]
    target = 8670 * 1.4**2
    for _ in range(5):
        proposal = next_refinement_scale(samples, target)
        count = measured(proposal)
        samples.append((proposal, count))
        if abs(np.sqrt(count / target) - 1) <= .03:
            break
    assert abs(np.sqrt(count / target) - 1) <= .03


@pytest.mark.parametrize("samples,target", [([], 1000), ([(0, 1000)], 2000),
    ([(1., float('nan'))], 2000), ([(1., 1000)], True), ([(1., 1000)], -1)])
def test_refinement_probes_reject_invalid_numerical_observations(samples, target):
    with pytest.raises(ValueError):
        next_refinement_scale(samples, target)
