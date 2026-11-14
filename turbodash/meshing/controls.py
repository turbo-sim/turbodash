"""Experimental three-input controls for a blade-passage reference mesh.

The user specifies a target core size, first normal height, and maximum layer
growth. Rounded inflation fans can use a smaller growth ratio automatically.
All lengths are in the *same dimensional reference chart* as the blade and
passage. This module does not interpret a chart height as a physical 3D height.

The current Gmsh BoundaryLayer field has one global thickness. Consequently,
the derived thickness targets the arc-length-weighted median tangential
spacing, subject to a sampled passage-clearance allowance. Named main-blade
and splitter walls share that stack; other walls and adjacent periodic copies
also constrain its extent. Local curvature still controls tangential sizes in
Gmsh, and local columns may end earlier. Once normal extent and growth are
resolved, the blade spacing is capped by the resulting last-layer height so
that truncated flat-wall stacks do not hand extremely long edges to the core.
No local aspect-ratio or neighbouring-cell-area bound is guaranteed here.
"""

from __future__ import annotations

from collections.abc import Mapping
from copy import deepcopy
import math

import numpy as np
from scipy.interpolate import BSpline


def _positive(value, name):
    if isinstance(value, (bool, np.bool_)) or not np.isscalar(value):
        raise ValueError(f"{name} must be a finite positive number.")
    value = float(value)
    if not np.isfinite(value) or value <= 0:
        raise ValueError(f"{name} must be a finite positive number.")
    return value


def geometric_profile(first_height, growth_ratio, *, target_last_height=None,
                      maximum_thickness=None):
    """Return complete geometric layers, with optional target and thickness cap.

    Reaching the target means reaching or exceeding it by less than one growth
    step. A thickness cap can prevent that; it never changes the first height
    or growth. If even the first layer exceeds the cap, one nominal layer is
    returned and the shortfall is exposed in the result, without rejecting the
    geometry or increasing its clearance.
    """
    first_height = _positive(first_height, "first_height")
    growth_ratio = _positive(growth_ratio, "growth_ratio")
    if growth_ratio <= 1:
        raise ValueError("growth_ratio must exceed one.")
    if target_last_height is None and maximum_thickness is None:
        raise ValueError("Supply a target_last_height or maximum_thickness.")
    target_count = None
    if target_last_height is not None:
        target_last_height = _positive(target_last_height, "target_last_height")
        target_count = 1 + max(0, int(math.ceil(
            math.log(target_last_height / first_height) / math.log(growth_ratio) - 1e-12
        )))
    cap_count = None
    if maximum_thickness is not None:
        maximum_thickness = _positive(maximum_thickness, "maximum_thickness")
        cap_count = max(1, int(math.floor(
            math.log1p(maximum_thickness * (growth_ratio - 1) / first_height)
            / math.log(growth_ratio) + 1e-12
        )))
    counts = [value for value in (target_count, cap_count) if value is not None]
    count = min(counts)
    last = first_height * growth_ratio ** (count - 1)
    thickness = first_height * math.expm1(count * math.log(growth_ratio)) / (growth_ratio - 1)
    return {
        "layers": count,
        "first_height": first_height,
        "last_height": last,
        "stack_thickness": thickness,
        "target_layers": target_count,
        "target_last_height": target_last_height,
        "target_reached": target_last_height is None or last >= target_last_height * (1 - 1e-10),
        "maximum_thickness": maximum_thickness,
        "first_height_exceeds_allowance": maximum_thickness is not None and first_height > maximum_thickness,
    }


def _xy(value):
    if isinstance(value, dict):
        return np.column_stack((value["x"], value["y"]))
    return np.asarray(value, dtype=float).reshape(-1, 2)


def _sample_blade(blade):
    """Sample the actual transferred splines, including a separate trailing cap."""
    samples = []
    if blade.get("boundary_splines"):
        splines = blade["boundary_splines"]
    elif "control_points" in blade and "knots" in blade:
        splines = [BSpline(blade["knots"], blade["control_points"], 3)]
    else:
        splines = []
    for spline in splines:
        parameters = np.linspace(spline.t[spline.k], spline.t[-spline.k - 1], 401)
        samples.append(np.asarray(spline(parameters), dtype=float))
    if not samples:
        samples = [_xy(blade["blade_curve"])]
    trailing = _xy(blade.get("trailing_edge", {"x": [], "y": []}))
    if len(trailing):
        if np.linalg.norm(samples[-1][-1] - trailing[-1]) < np.linalg.norm(samples[-1][-1] - trailing[0]):
            trailing = trailing[::-1]
        samples.append(trailing)
    points = np.vstack(samples)
    if points.ndim != 2 or points.shape[1] != 2 or not np.isfinite(points).all():
        raise ValueError("Blade samples must contain finite coordinate pairs.")
    scale = max(float(np.ptp(points, axis=0).max()), np.finfo(float).tiny)
    points = points[np.r_[True, np.linalg.norm(np.diff(points, axis=0), axis=1) > scale * 1e-12]]
    if len(points) > 1 and np.linalg.norm(points[-1] - points[0]) <= scale * 1e-12:
        points = points[:-1]
    if len(points) < 3:
        raise ValueError("At least three distinct blade samples are required.")
    return points


def _distance_to_segments(points, polylines):
    """Sample-to-polyline distance; used as a meshing allowance, not a gate."""
    starts, vectors = [], []
    for polyline in polylines:
        values = _xy(polyline)
        if len(values) < 2:
            continue
        delta = np.diff(values, axis=0)
        keep = np.sum(delta * delta, axis=1) > 0
        starts.append(values[:-1][keep])
        vectors.append(delta[keep])
    if not starts:
        return np.full(len(points), np.inf)
    starts, vectors = np.vstack(starts), np.vstack(vectors)
    squared = np.sum(vectors * vectors, axis=1)
    if not len(squared):
        return np.full(len(points), np.inf)
    distances = []
    for offset in range(0, len(points), 128):
        delta = points[offset:offset + 128, None, :] - starts[None, :, :]
        fraction = np.clip(np.einsum("pse,se->ps", delta, vectors) / squared, 0, 1)
        difference = delta - fraction[:, :, None] * vectors[None, :, :]
        distances.append(np.sqrt(np.min(np.sum(difference * difference, axis=2), axis=1)))
    return np.concatenate(distances)


def _weighted_quantile(values, weights, fraction):
    order = np.argsort(values)
    cumulative = np.cumsum(weights[order])
    index = min(np.searchsorted(cumulative, fraction * cumulative[-1]), len(order) - 1)
    return float(values[order[index]])


def _contour_metrics(points):
    """Evaluate each closed wall independently, without connecting bodies."""
    previous, following = np.roll(points, 1, axis=0), np.roll(points, -1, axis=0)
    incoming, outgoing = points - previous, following - points
    a, b = np.linalg.norm(incoming, axis=1), np.linalg.norm(outgoing, axis=1)
    chord = np.linalg.norm(following - previous, axis=1)
    cross = np.abs(incoming[:, 0] * outgoing[:, 1] - incoming[:, 1] * outgoing[:, 0])
    curvature = np.divide(2 * cross, a * b * chord, out=np.zeros(len(points)), where=a * b * chord > 0)
    return curvature, (a + b) / 2


def _multiwall_samples(wall_blades):
    if not isinstance(wall_blades, Mapping) or not wall_blades:
        raise ValueError("wall_blades must be a nonempty mapping of named blade profiles.")
    samples = {}
    for name, profile in wall_blades.items():
        if not isinstance(name, str) or not name:
            raise ValueError("Each wall must have a nonempty string name.")
        points = _sample_blade(profile)
        # Keep winding local to each contour. In particular, never include a
        # fictitious closing edge between main-blade and splitter samples.
        area_twice = np.sum(points[:, 0] * np.roll(points[:, 1], -1)
                            - points[:, 1] * np.roll(points[:, 0], -1))
        samples[name] = points[::-1] if area_twice < 0 else points
    return samples


def _wall_clearances(samples, curves, pitch):
    """Sample wall-to-domain and wall-to-wall allowances, including images.

    The unshifted wall itself is excluded: its pressure/suction separation is
    solid thickness, not available fluid clearance. Other bodies and all
    adjacent-passage copies are treated as potential opposing fluid walls.
    """
    outer = [curves[name] for name in
             ("periodic_left", "periodic_right", "inlet", "outlet") if name in curves]
    closed = {name: np.vstack((points, points[:1])) for name, points in samples.items()}
    images = ([line + [offset * pitch, 0] for line in closed.values() for offset in (-1, 1)]
              if pitch is not None else [])
    result = {}
    for name, points in samples.items():
        domain = _distance_to_segments(points, outer)
        other = _distance_to_segments(points, [line for key, line in closed.items() if key != name])
        periodic = _distance_to_segments(points, images)
        result[name] = {"outer": domain, "other_wall": other,
                        "periodic_image": periodic,
                        "combined": np.minimum(np.minimum(domain, other), periodic)}
    return result


def next_refinement_scale(samples, target_count):
    """Propose the next resolution multiplier from measured 2D cell counts.

    ``samples`` contains ``(scale, cell_count)`` observations from the same
    geometry and sizing policy. Larger scale means finer spacing. A measured
    global power law replaces the uniform-mesh assumption ``count ~ scale**2``.
    Once observations straddle the target, safeguarded log interpolation stays
    inside the narrowest sampled scale bracket. Unbracketed proposals use a
    bounded multiplicative step beyond the range; flat/nonmonotonic responses
    use a quadratic expansion estimate until a useful bracket is found.

    Counts can change discretely when a layer or meshing algorithm changes.
    This routine proposes a probe, without guaranteeing a refinement tolerance
    or choosing the final mesh. The caller should stop at its count tolerance,
    retain the best measured candidate and record all probes. An exact sampled
    target returns that sample's scale without requesting a repeated mesh.
    """
    target_count = _positive(target_count, "target_count")
    measured = {}
    for scale, count in samples:
        measured[_positive(scale, "sample scale")] = _positive(count, "sample count")
    if not measured:
        raise ValueError("At least one measured scale/count sample is required.")
    ordered = sorted(measured.items())
    for scale, count in ordered:
        if count == target_count:
            return scale

    bracketed = [((lo_scale, lo_count), (hi_scale, hi_count))
                 for (lo_scale, lo_count), (hi_scale, hi_count) in zip(ordered, ordered[1:])
                 if (lo_count - target_count) * (hi_count - target_count) < 0]
    if bracketed:
        # Adjacent scale samples bound the next experiment even if numerical
        # quality selection makes the overall count response nonmonotonic.
        (lo_scale, lo_count), (hi_scale, hi_count) = min(
            bracketed, key=lambda pair: math.log(pair[1][0]) - math.log(pair[0][0]))
        fraction = ((math.log(target_count) - math.log(lo_count))
                    / (math.log(hi_count) - math.log(lo_count)))
        fraction = min(.9, max(.1, fraction))
        proposal = math.exp(math.log(lo_scale) + fraction * (math.log(hi_scale) - math.log(lo_scale)))
        return min(math.nextafter(hi_scale, lo_scale),
                   max(math.nextafter(lo_scale, hi_scale), proposal))

    base_scale, base_count = ordered[0]
    final_scale, final_count = ordered[-1]
    exponent = 2.0
    if final_scale > base_scale and final_count > base_count:
        fitted = ((math.log(final_count) - math.log(base_count))
                  / (math.log(final_scale) - math.log(base_scale)))
        if np.isfinite(fitted) and fitted >= .05:
            exponent = fitted

    if all(count < target_count for _, count in ordered):
        anchor_scale, anchor_count = final_scale, final_count
        change = (math.log(target_count) - math.log(anchor_count)) / exponent
        change = min(math.log(2.), max(math.log(1.05), change))
    else:
        anchor_scale, anchor_count = base_scale, base_count
        change = (math.log(target_count) - math.log(anchor_count)) / exponent
        change = min(math.log(.95), max(math.log(.5), change))
    # Bound exponentiation to finite positive doubles for numerical inputs at
    # the extremes as well as ordinary engineering resolution multipliers.
    logarithm = min(math.log(np.finfo(float).max),
                    max(math.log(np.finfo(float).tiny), math.log(anchor_scale) + change))
    return math.exp(logarithm)


def curvature_limited_growth(growth_ratio, curvature_elements, curvature_thickness,
                             *, outer_normal_aspect_limit=1.5):
    """Cap normal growth when a thick convex fan has finely spaced angles.

    With edge turning dphi and thickness much larger than the rounded radius,
    the last normal/tangential ratio tends to (g - 1) / (g * dphi). The cap
    limits that asymptotic estimate without reducing first height or changing
    total requested extent. A 1.01 numerical floor avoids unbounded nominal
    layer counts; consequently this is a sizing policy, not an exact bound.
    Almost-flat/thin offsets retain the requested growth.
    """
    growth_ratio = _positive(growth_ratio, "growth_ratio")
    outer_normal_aspect_limit = _positive(outer_normal_aspect_limit, "outer_normal_aspect_limit")
    if growth_ratio <= 1:
        raise ValueError("growth_ratio must exceed one.")
    if isinstance(curvature_elements, bool) or not isinstance(curvature_elements, (int, np.integer)) or curvature_elements < 0:
        raise ValueError("curvature_elements must be a nonnegative integer.")
    if not np.isfinite(curvature_thickness) or curvature_thickness < 0:
        raise ValueError("curvature_thickness must be finite and nonnegative.")
    if not curvature_elements or curvature_thickness < 1:
        return growth_ratio
    angular_limit = outer_normal_aspect_limit * 2 * np.pi / curvature_elements
    if angular_limit >= 1:
        return growth_ratio
    return min(growth_ratio, max(1.01, 1 / (1 - angular_limit)))


def resolve_controls(blade, curves, *, target_size, first_height, growth_ratio=1.2,
                     surface_size_factor=0.25, curvature_elements=None,
                     clearance_fraction=0.45, outer_normal_aspect_limit=1.5,
                     outer_tangential_aspect_limit=2.0,
                     base_numerics=None, wall_blades=None):
    """Resolve experimental controls to existing Gmsh numerical settings.

    ``surface_size_factor`` and ``clearance_fraction`` are fixed dimensionless
    policies, with optional advanced overrides. Curvature defaults to 50
    elements per circle at ``target_size = reference_chord / 8`` and scales
    with resolution, so a refinement family also refines rounded edges.
    Passing ``curvature_elements`` explicitly overrides that policy.

    ``growth_ratio`` is a maximum. In thick rounded inflation fans the actual
    growth can be reduced using the angular spacing, preventing the final
    normal height from greatly exceeding the outer tangential edge. The
    original extent is resolved first and preserved when growth is capped.

    ``outer_tangential_aspect_limit`` couples blade spacing to the resolved
    last normal height. The default cap is twice that height. It can refine
    wall sampling when a clearance or curvature constraint prevents reaching
    the requested median exit height. First height, resolved normal extent
    and maximum growth remain unchanged; the original target and any failure
    to reach it remain visible in the profile diagnostics. Curved fronts and
    columns shortened by Gmsh still require measured quality checks.

    Geometry is sampled solely to choose numerical settings. Folded or
    overlapping geometry is not rejected or changed. The clearance cap is
    distance to this computational passage, including artificial periodic
    cuts; it is neither physical boundary-layer thickness nor an exact
    continuous-geometry clearance. First height remains unchanged.

    ``wall_blades`` optionally supplies named main-blade/splitter profiles in
    that same chart. Their contours are sampled separately and also limit the
    common stack through wall-to-wall clearance, including adjacent periodic
    copies when ``blade['pitch']`` is available. The unshifted wall's own solid
    thickness is excluded. One shared stack is deliberately conservative:
    with the default allowance, opposing stacks occupy at most 90% of their
    sampled separation when the fixed first height fits that allowance.
    """
    target_size = _positive(target_size, "target_size")
    first_height = _positive(first_height, "first_height")
    growth_ratio = _positive(growth_ratio, "growth_ratio")
    if growth_ratio <= 1:
        raise ValueError("growth_ratio must exceed one.")
    surface_size_factor = _positive(surface_size_factor, "surface_size_factor")
    clearance_fraction = _positive(clearance_fraction, "clearance_fraction")
    outer_normal_aspect_limit = _positive(outer_normal_aspect_limit, "outer_normal_aspect_limit")
    outer_tangential_aspect_limit = _positive(outer_tangential_aspect_limit, "outer_tangential_aspect_limit")
    if surface_size_factor > 1 or clearance_fraction > 1:
        raise ValueError("surface_size_factor and clearance_fraction must not exceed one.")
    wall_samples = _multiwall_samples(wall_blades) if wall_blades is not None else None
    if wall_samples is None:
        points = _sample_blade(blade)
        curvature, weights = _contour_metrics(points)
    else:
        metrics = {name: _contour_metrics(values) for name, values in wall_samples.items()}
        points = np.vstack(list(wall_samples.values()))
        curvature = np.concatenate([values[0] for values in metrics.values()])
        weights = np.concatenate([values[1] for values in metrics.values()])
    # Resolve the curvature count from the reference main blade, not from the
    # combined pitchwise extent or the number of bodies in the passage.
    reference_points = _sample_blade(blade) if wall_samples is not None else points
    reference_chord = float(blade.get("axial_chord_convergent", 0) + blade.get("axial_chord_divergent", 0))
    if reference_chord <= 0:
        reference_chord = float(np.ptp(reference_points, axis=0).max())
    automatic_curvature = curvature_elements is None
    if automatic_curvature:
        curvature_elements = max(1, int(math.ceil(50 * reference_chord / (8 * target_size))))
    if isinstance(curvature_elements, bool) or not isinstance(curvature_elements, (int, np.integer)) or curvature_elements < 0:
        raise ValueError("curvature_elements must be a nonnegative integer.")
    curvature_elements = int(curvature_elements)
    surface_size = target_size * surface_size_factor
    tangential = np.full(len(points), surface_size)
    if curvature_elements:
        curvature_size = np.divide(2 * np.pi, curvature_elements * curvature,
                                   out=np.full(len(points), np.inf), where=curvature > 0)
        tangential = np.minimum(tangential, curvature_size)
    representative = _weighted_quantile(tangential, weights, 0.5)
    wall_clearances = None
    pitch = None
    if wall_samples is None:
        local_clearance = _distance_to_segments(points, [curves[name] for name in
            ("periodic_left", "periodic_right", "inlet", "outlet") if name in curves])
    else:
        if blade.get("pitch") is not None:
            pitch = _positive(blade["pitch"], "blade.pitch")
        wall_clearances = _wall_clearances(wall_samples, curves, pitch)
        local_clearance = np.concatenate([entry["combined"] for entry in wall_clearances.values()])
    minimum_clearance = float(local_clearance.min())
    allowance = clearance_fraction * minimum_clearance
    # Zero clearance is left visible in diagnostics. A first-height-sized
    # nominal stack lets the mesher attempt the case instead of adding a new
    # geometric rejection policy to the editable model.
    effective_allowance = max(first_height, allowance)
    profile = geometric_profile(first_height, growth_ratio,
        target_last_height=representative,
        maximum_thickness=effective_allowance if np.isfinite(effective_allowance) else None)
    # An exact-series threshold is brittle when projected cell heights differ
    # by micrometres through curvature/roundoff. A tiny cushion is much smaller
    # than the next complete layer and stays within the sampled allowance.
    cushion = min(profile["stack_thickness"] * 1e-5,
                  profile["last_height"] * growth_ratio * 1e-3)
    if np.isfinite(effective_allowance):
        cushion = min(cushion, max(0.0, effective_allowance - profile["stack_thickness"]))
    thickness = float(np.nextafter(profile["stack_thickness"] + cushion, np.inf))
    extent_profile = profile
    curvature_thickness = float(np.max(curvature) * thickness)
    effective_growth = curvature_limited_growth(
        growth_ratio, curvature_elements, curvature_thickness,
        outer_normal_aspect_limit=outer_normal_aspect_limit,
    )
    if effective_growth < growth_ratio:
        profile = geometric_profile(first_height, effective_growth,
            target_last_height=representative, maximum_thickness=thickness)
    # Resolve normal extent once, then adapt the tangential direction to what
    # that stack can actually support. Re-solving a shorter stack after this
    # cap would undo the coupling and can repeat the original mismatch.
    requested_surface_size = surface_size
    requested_tangential = tangential.copy()
    supported_surface_size = outer_tangential_aspect_limit * profile["last_height"]
    surface_size = min(requested_surface_size, supported_surface_size)
    tangential = np.minimum(tangential, surface_size)
    numerics = deepcopy(base_numerics) if base_numerics is not None else {}
    numerics.update({
        "terminal_output": False, "verbosity": 2,
        "blade_size": surface_size, "domain_size": target_size,
        "curvature_elements": curvature_elements, "algorithm": 6,
        "recombine": True, "recombination_algorithm": 1,
        "recombine_minimum_quality": 0.1, "smoothing_steps": 5,
        "core_transition_basis": "inflation_front",
        "core_quality_optimization": True,
        "inflation_layers": {"enabled": True, "first_height": first_height,
            "growth_ratio": effective_growth, "thickness": thickness},
    })
    def bounds(values):
        return {"min": float(np.min(values)), "median": _weighted_quantile(values, weights, .5),
                "max": float(np.max(values))}
    diagnostics = {
        "policy": "three-input-multiwall-coupled-transition-v4" if wall_samples is not None else "three-input-coupled-transition-v4",
        "inputs": {"target_size": target_size, "first_height": first_height, "growth_ratio": growth_ratio},
        "growth_ratio_role": "maximum permitted layer-height growth",
        "requested_growth_ratio": growth_ratio,
        "effective_growth_ratio": effective_growth,
        "wall_spacing_cap": {
            "active": surface_size < requested_surface_size,
            "outer_tangential_aspect_limit": outer_tangential_aspect_limit,
            "requested_blade_size": requested_surface_size,
            "resolved_blade_size": surface_size,
            "supported_blade_size": supported_surface_size,
            "resolved_last_height": profile["last_height"],
            "requested_median_tangential_spacing": representative,
            "resolved_median_tangential_spacing": _weighted_quantile(tangential, weights, .5),
            "estimated_wall_spacing_over_last_height": bounds(tangential / profile["last_height"]),
            "first_height_is_fixed": True,
            "resolved_normal_extent_is_fixed": True,
            "nominal_profile_target_basis": "requested median tangential spacing before wall-spacing cap",
            "limitation": "wall-edge estimate; curved offset fronts, shortened columns and adjacent-cell areas require measurement",
        },
        "growth_cap": {
            "active": effective_growth < growth_ratio,
            "outer_normal_aspect_limit": outer_normal_aspect_limit,
            "maximum_curvature_times_thickness": curvature_thickness,
            "rounded_offset_regime": curvature_thickness >= 1,
            "angular_spacing_radians": 2 * np.pi / curvature_elements if curvature_elements else None,
            "minimum_growth_floor": 1.01,
            "growth_floor_active": effective_growth == 1.01 and growth_ratio > 1.01,
            "first_height_is_fixed": True,
            "first_height_exceeds_smallest_tangential_estimate": first_height > float(tangential.min()),
            "first_height_over_smallest_tangential_estimate": float(first_height / tangential.min()),
            "basis": "convex-fan asymptotic normal/tangential ratio with curvature resolution",
            "limitation": "finite-radius and first-height effects remain; this is not a local cell-ratio bound",
        },
        "length_basis": "dimensional reference chart; not a physical 3D wall-normal height",
        "surface_size_factor": surface_size_factor,
        "curvature_elements": curvature_elements,
        "curvature_scales_with_target_size": automatic_curvature,
        "reference_chord": reference_chord,
        "clearance_fraction": clearance_fraction,
        "sampled_minimum_passage_clearance": minimum_clearance if np.isfinite(minimum_clearance) else None,
        "sampled_thickness_allowance": allowance if np.isfinite(allowance) else None,
        "first_height_exceeds_sampled_allowance": first_height > allowance,
        "blade_samples": len(points),
        "requested_tangential_spacing_estimate": bounds(requested_tangential),
        "tangential_spacing_estimate": bounds(tangential),
        "first_layer_aspect_ratio_estimate": bounds(tangential / first_height),
        "last_layer_aspect_ratio_estimate": bounds(tangential / profile["last_height"]),
        "nominal_profile": profile,
        "extent_profile_before_growth_cap": extent_profile,
        "thickness_cushion": cushion,
        "core_transition_basis": "convex inflation-front offset estimate",
        "thickness_policy": "one global stack targeting arc-length-weighted median tangential spacing, shortened by sampled passage clearance",
        "local_limitations": "local columns may shorten or merge in Gmsh; no exact local outer aspect ratio or adjacent-cell area bound is imposed",
    }
    if wall_samples is not None:
        def finite_min(values):
            result = float(np.min(values))
            return result if np.isfinite(result) else None

        diagnostics["wall_names"] = list(wall_samples)
        diagnostics["periodic_wall_images_included"] = pitch is not None
        diagnostics["periodic_pitch"] = pitch
        diagnostics["thickness_policy"] = (
            "one global stack targeting arc-length-weighted median tangential spacing, "
            "shortened by sampled outer-boundary, other-wall and periodic-image clearance"
        )
        diagnostics["walls"] = {}
        offset = 0
        for name, values in wall_samples.items():
            count = len(values)
            local_tangential = tangential[offset:offset + count]
            local_curvature, local_weights = metrics[name]
            clearances = wall_clearances[name]

            def local_bounds(data):
                return {"min": float(np.min(data)),
                        "median": _weighted_quantile(data, local_weights, .5),
                        "max": float(np.max(data))}

            diagnostics["walls"][name] = {
                "samples": count,
                "maximum_curvature": float(np.max(local_curvature)),
                "requested_tangential_spacing_estimate": local_bounds(requested_tangential[offset:offset + count]),
                "tangential_spacing_estimate": local_bounds(local_tangential),
                "first_layer_aspect_ratio_estimate": local_bounds(local_tangential / first_height),
                "last_layer_aspect_ratio_estimate": local_bounds(local_tangential / profile["last_height"]),
                "sampled_minimum_outer_clearance": finite_min(clearances["outer"]),
                "sampled_minimum_other_wall_clearance": finite_min(clearances["other_wall"]),
                "sampled_minimum_periodic_image_clearance": finite_min(clearances["periodic_image"]),
                "sampled_minimum_clearance": finite_min(clearances["combined"]),
                "sampled_thickness_allowance": (
                    clearance_fraction * float(np.min(clearances["combined"]))
                    if np.isfinite(clearances["combined"]).any() else None),
                "first_height_exceeds_sampled_allowance": bool(
                    first_height > clearance_fraction * float(np.min(clearances["combined"]))),
            }
            offset += count
    return {"numerics": numerics, "diagnostics": diagnostics}
