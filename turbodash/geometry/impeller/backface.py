"""A compact, dimension-driven axisymmetric disk backface.

The rim land and centre extension are joined by a quintic smoothstep. The
three dimensions define a reference profile, without stress calculations or
geometric feasibility screening. All coordinates and dimensions are metres.
"""

from numbers import Real
from copy import deepcopy

import numpy as np

SHAPE_FIELDS = ("backface_center_depth_m", "backface_transition_radius_m")


def _finite(value, name):
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, Real):
        raise ValueError(f"{name} must be a finite length in metres.")
    value = float(value)
    if not np.isfinite(value):
        raise ValueError(f"{name} must be a finite length in metres.")
    return value


def _compact_boundary(points, regions):
    """Remove identical vertices and unused interior axis poles only."""
    points = [np.asarray(point, dtype=float) for point in points]
    regions = list(regions)
    changed = True
    while changed and len(points) > 3:
        changed = False
        for index in range(len(points)):
            previous = (index - 1) % len(points)
            following = (index + 1) % len(points)
            same = np.array_equal(points[previous], points[index])
            axis_interior = (
                points[previous][1] == points[index][1] == points[following][1] == 0
            )
            if same or axis_interior:
                regions[previous] = regions[index]
                del points[index]
                del regions[index]
                changed = True
                break
    return np.asarray(points), np.asarray(regions, dtype=np.int64)


def backface_scene(settings, context, samples=81):
    """Evaluate the backface and complete boundary from a cached front face.

    ``context`` supplies ``front_boundary_zr_m`` (nose plus hub, or just hub),
    ``hub_reference_z_m`` (actual outlet hub endpoint), ``outer_radius_m``,
    ``bore_radius_m``, ``hub_start_z_m``, ``nose_active`` and
    ``resolved_rim_thickness_m``. An optional ``legacy_reference_z_m`` retains
    the maximum-hub reference used by old flat-back configurations.

    The backface runs from its outer rim towards the bore/axis. Missing shape
    fields retain the old flat profile. Supplying either shape field enables
    the smooth profile, with missing centre depth equal to rim thickness and
    a missing transition radius equal to half the outer radius. No ordering,
    positive-width or profile-intersection restrictions are imposed.
    """
    if (
        isinstance(samples, (bool, np.bool_))
        or not isinstance(samples, (int, np.integer))
        or samples < 3
    ):
        raise ValueError("Backface samples must be an integer of at least three.")
    front = np.asarray(context["front_boundary_zr_m"], dtype=float)
    if (
        front.ndim != 2
        or front.shape[1] != 2
        or not np.isfinite(front).all()
        or len(front) < 2
    ):
        raise ValueError(
            "The cached disk front boundary must contain finite (z,r) points."
        )
    rim = settings.get("back_thickness_m")
    if rim is None:
        rim = context["resolved_rim_thickness_m"]
    rim = _finite(rim, "back_thickness_m")
    shaped = any(name in settings for name in SHAPE_FIELDS)
    centre = _finite(
        settings.get("backface_center_depth_m", rim), "backface_center_depth_m"
    )
    radius = _finite(context["outer_radius_m"], "outer_radius_m")
    bore = _finite(context["bore_radius_m"], "bore_radius_m")
    transition = _finite(
        settings.get("backface_transition_radius_m", 0.5 * radius),
        "backface_transition_radius_m",
    )
    reference = _finite(context["hub_reference_z_m"], "hub_reference_z_m")
    if not shaped:
        reference = _finite(
            context.get("legacy_reference_z_m", reference), "legacy_reference_z_m"
        )
        centre = rim
    rim_z, centre_z = reference + rim, reference + centre
    if shaped:
        t = np.linspace(0, 1, samples)
        smooth = t**3 * (10 + t * (-15 + 6 * t))
        curve = np.column_stack(
            (rim_z + (centre_z - rim_z) * smooth, transition + (bore - transition) * t)
        )
        curve[0] = (rim_z, transition)
        curve[-1] = (centre_z, bore)
        controls = np.column_stack(
            (
                np.r_[np.repeat(rim_z, 3), np.repeat(centre_z, 3)],
                np.linspace(transition, bore, 6),
            )
        )
        back = np.vstack(((rim_z, radius), curve))
        if np.array_equal(back[0], back[1]):
            back = back[1:]
    else:
        back = np.array(((rim_z, radius), (rim_z, bore)), dtype=float)
        controls = np.empty((0, 2))
    profile = np.vstack((front, back))
    regions = np.zeros(len(profile), dtype=np.int64)
    regions[len(front) - 1] = 1
    regions[len(front) : -1] = 2
    regions[-1] = 3
    if not context["nose_active"]:
        profile = np.vstack(
            (profile, (_finite(context["hub_start_z_m"], "hub_start_z_m"), bore))
        )
        regions = np.r_[regions, 4]
    if shaped:
        profile, regions = _compact_boundary(profile, regions)
    resolved_context = deepcopy(context)
    resolved_context["resolved_rim_thickness_m"] = rim
    return {
        "profile_zr_m": profile.tolist(),
        "edge_regions": regions.tolist(),
        "backface_kind": "quintic_smoothstep" if shaped else "flat",
        "backface_profile_zr_m": back.tolist(),
        "backface_control_points_zr_m": controls.tolist(),
        "backface_edge_regions_per_segment": np.full(
            len(back) - 1, 2, dtype=int
        ).tolist(),
        "backface_context": resolved_context,
        "backface_reference_z_m": reference,
        "back_thickness_m": rim,
        "backface_center_depth_m": centre,
        "backface_transition_radius_m": transition,
        "backface_center_z_m": centre_z,
        "back_face_z_m": rim_z,
    }
