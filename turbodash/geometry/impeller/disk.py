"""An axisymmetric reference disk for visualizing the impeller assembly.

The gas-path face follows the evaluated hub, including the upstream continuation
needed by rounded blade roots. A rounded nose uses a curvature-matched
continuation. The backface is planar or a dimension-driven smooth profile.
A shaft bore is optional; a solid centre may have a curvature-continuous nose.
This is an illustrative solid, not a shaft or stress design, and it is not
Boolean-fused to the blades. All dimensions are metres.
"""

from __future__ import annotations

from dataclasses import dataclass
from numbers import Integral, Real
from typing import TYPE_CHECKING

import numpy as np

from ..blade_parametrization.geometry import curves_intersect
from .nose import bezier_points, default_nose_tip_radius, hub_continuation, nose_profile
from .backface import backface_scene

if TYPE_CHECKING:
    from .output import SurfaceMesh

_UNSET = object()


@dataclass(frozen=True)
class ImpellerDisk:
    """Closed disk tessellation, meridional boundary and portable assumptions.

    ``profile_zr`` contains each boundary vertex once; its final point closes
    back to the first. ``hub_profile_zr`` contains the evaluated hub face,
    including its curvature-matched upstream continuation when a nose is active;
    the nose itself precedes that face in ``profile_zr``.
    """

    mesh: SurfaceMesh
    profile_zr: np.ndarray
    hub_profile_zr: np.ndarray
    metadata: dict
    face_regions: np.ndarray | None = None
    nose_profile_zr: np.ndarray | None = None


def _positive_length(value, name):
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, Real):
        raise ValueError(f"{name} must be a finite positive length in metres.")
    value = float(value)
    if not np.isfinite(value) or value <= 0:
        raise ValueError(f"{name} must be a finite positive length in metres.")
    return value


def _sample_count(value, name, minimum):
    if (
        isinstance(value, (bool, np.bool_))
        or not isinstance(value, Integral)
        or value < minimum
    ):
        raise ValueError(f"{name} must be an integer >= {minimum}.")
    return int(value)


def _nonnegative_length(value, name):
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, Real):
        raise ValueError(f"{name} must be a finite nonnegative length in metres.")
    value = float(value)
    if not np.isfinite(value) or value < 0:
        raise ValueError(f"{name} must be a finite nonnegative length in metres.")
    return value


def _rounded_nose(
    mapper, lower, hub_start, length, samples, tip_radius=None, curvature=0.0
):
    """Compatibility adapter to the explicit curvature-matched nose evaluator."""
    if not callable(getattr(mapper, "derivative", None)) or not callable(
        getattr(mapper, "u_from_prime", None)
    ):
        raise ValueError("Rounded nose construction requires the analytic hub tangent.")
    tangent = mapper.derivative(mapper.u_from_prime(lower))
    points, controls, _ = nose_profile(
        hub_start, tangent, curvature, length, tip_radius, samples
    )
    return points, controls


def _hub_nose_context(result, mapper, lower, hub, stations, samples, *, refine=True):
    """Return the true attachment jet and remove any G1-only upstream join."""
    start = hub[0].copy()
    tangent = np.asarray(mapper.derivative(mapper.u_from_prime(lower)), dtype=float)
    speed = float(np.linalg.norm(tangent))
    if tangent.shape != (2,) or not np.isfinite(tangent).all() or speed == 0:
        raise ValueError(
            "Rounded nose construction requires a finite nonzero hub tangent."
        )
    tangent = tangent / speed
    boundary = float(mapper.channel_prime_bounds[0])
    wall = getattr(result.channel, "hub", None)
    curvature = (
        float(wall.curvature(0.0))
        if callable(getattr(wall, "curvature", None))
        else 0.0
    )
    info = {
        "hub_continuation_control_points_zr_m": None,
        "hub_continuation_profile_zr_m": None,
        "hub_continuation_curvatures_per_m": None,
        "hub_continuation_length_m": 0.0,
    }
    if lower < boundary:
        end = np.asarray(mapper.from_prime(np.asarray([boundary])), dtype=float)[0]
        distance = float(np.linalg.norm(end - start))
        if distance > 0:
            dense_continuation, controls = hub_continuation(
                start, end, tangent, curvature, samples=max(17, samples)
            )
            mask = stations <= boundary
            old_fraction = np.clip((hub[mask] - start) @ tangent / distance, 0.0, 1.0)
            # Display meshes keep the existing streamwise sample budget. Their
            # separate overlay metadata still samples the exact bridge densely.
            extra_fraction = np.linspace(0, 1, max(17, samples)) if refine else [0, 1]
            fraction = np.unique(np.r_[extra_fraction, old_fraction])
            continuation = bezier_points(controls, fraction)
            continuation[0], continuation[-1] = start, end
            hub = np.vstack((continuation, hub[~mask]))
            info.update(
                hub_continuation_control_points_zr_m=controls.tolist(),
                hub_continuation_profile_zr_m=(
                    continuation if refine else dense_continuation
                ).tolist(),
                hub_continuation_curvatures_per_m=[0.0, curvature],
                hub_continuation_length_m=distance,
            )
        curvature = 0.0
    return hub, start, tangent, curvature, info


def _revolve_profile(profile, angular_samples, edge_regions):
    """Use one vertex at each axis pole and triangle fans at adjacent rings."""
    from .output import SurfaceMesh

    theta = 2 * np.pi * np.arange(angular_samples) / angular_samples
    vertices = []
    index = np.empty((len(profile), angular_samples), dtype=np.int64)
    for row, (z, radius) in enumerate(profile):
        if radius == 0:
            index[row] = len(vertices)
            vertices.append((0.0, 0.0, z))
        else:
            index[row] = np.arange(len(vertices), len(vertices) + angular_samples)
            vertices.extend(
                np.column_stack(
                    (
                        radius * np.cos(theta),
                        radius * np.sin(theta),
                        np.full(angular_samples, z),
                    )
                )
            )
    a = index.ravel()
    b = np.roll(index, -1, axis=1).ravel()
    c = np.roll(index, -1, axis=0).ravel()
    d = np.roll(np.roll(index, -1, axis=0), -1, axis=1).ravel()
    faces = np.concatenate((np.stack((a, b, d), axis=1), np.stack((a, d, c), axis=1)))
    # Pole/ring quads contain one real fan triangle; pole/pole edges contain
    # no surface. Welded indices let us remove only these redundant triangles.
    keep = (
        (faces[:, 0] != faces[:, 1])
        & (faces[:, 0] != faces[:, 2])
        & (faces[:, 1] != faces[:, 2])
    )
    faces = faces[keep]
    regions = np.tile(np.repeat(edge_regions, angular_samples), 2)[keep]
    mesh = SurfaceMesh(np.asarray(vertices), faces, "impeller_disk")
    if mesh.signed_volume < 0:
        mesh = SurfaceMesh(mesh.vertices, mesh.faces[:, ::-1], mesh.name)
    return mesh, regions


def build_disk(
    result,
    *,
    bore_radius_m=_UNSET,
    back_thickness_m=_UNSET,
    backface_center_depth_m=_UNSET,
    backface_transition_radius_m=_UNSET,
    nose_length_m=_UNSET,
    nose_tip_radius_m=_UNSET,
    stream_samples=161,
    angular_samples=128,
    nose_samples=49,
    include_root_stations=True,
    validate_geometry=True,
):
    """Revolve the full hub wall into a closed disk, with an optional nose/bore.

    The default bore radius is half the minimum sampled hub radius. The back
    legacy flat face lies behind the maximum hub z by ``back_thickness_m``, defaulting to
    the larger of outlet width and 5% of outlet radius. These are visualization
    assumptions, independent of meanline shaft sizing. Supplying explicit
    dimensions overrides the assumptions without changing the blade geometry.
    Omitted dimensions are read from ``result.config['disk']`` when present.
    ``backface_center_depth_m`` or ``backface_transition_radius_m`` enables a
    shaped backface. Rim thickness and total centre depth then share the
    actual outlet-hub axial reference. An outer flat land joins a quintic
    transition at the selected radius; it ends at the bore or axis. These
    exploratory dimensions require finite values, without shape screening.
    ``bore_radius_m=0`` closes the centre. Positive ``nose_length_m`` adds an
    upstream quintic nose with controlled tip radius and geometric curvature
    continuity to the hub. An upstream straight continuation is replaced by a
    curvature-matched quintic bridge when present. A rounded nose requires a
    solid centre. Zero nose length keeps a flat front.

    By default the meridional boundary is checked for sampled intersections
    and the surface mesh is validated. ``validate_geometry=False`` permits
    folded or intersecting reference shapes for interactive editing while
    retaining finite numerical inputs and reporting mesh quality. Engineering
    exports retain the default checks. This function creates surface triangles
    only; no fluid-domain or volume mesh is generated.

    ``include_root_stations=False`` bounds display sampling by omitting the
    individual blade-root stations. The exact sampled root bounds still set
    the profile extent. Engineering exports retain the default inclusion.
    """
    stream_samples = _sample_count(stream_samples, "stream_samples", 3)
    angular_samples = _sample_count(angular_samples, "angular_samples", 16)
    nose_samples = _sample_count(nose_samples, "nose_samples", 5)
    if not isinstance(include_root_stations, (bool, np.bool_)):
        raise ValueError("include_root_stations must be a boolean.")
    if not isinstance(validate_geometry, (bool, np.bool_)):
        raise ValueError("validate_geometry must be a boolean.")
    settings = getattr(result, "config", {}).get("disk", {})
    if bore_radius_m is _UNSET:
        bore_radius_m = settings.get("bore_radius_m", None)
    if back_thickness_m is _UNSET:
        back_thickness_m = settings.get("back_thickness_m", None)
    if backface_center_depth_m is _UNSET:
        backface_center_depth_m = settings.get("backface_center_depth_m", _UNSET)
    if backface_transition_radius_m is _UNSET:
        backface_transition_radius_m = settings.get(
            "backface_transition_radius_m", _UNSET
        )
    shaped_backface = (
        backface_center_depth_m is not _UNSET
        or backface_transition_radius_m is not _UNSET
    )
    if nose_length_m is _UNSET:
        nose_length_m = settings.get("nose_length_m", 0.0)
    nose_length_m = _nonnegative_length(nose_length_m, "nose_length_m")
    if nose_tip_radius_m is _UNSET:
        nose_tip_radius_m = settings.get("nose_tip_radius_m")
    if nose_tip_radius_m is not None:
        nose_tip_radius_m = _positive_length(nose_tip_radius_m, "nose_tip_radius_m")
    hub_section = result.sections[0]
    if not np.isclose(float(result.v[0]), 0.0, rtol=0, atol=1e-14):
        raise ValueError("Disk construction requires a sampled hub section at v=0.")
    mapper = result.mapping.section(0.0)
    channel_bounds = np.asarray(mapper.channel_prime_bounds, dtype=float)
    root_stations = np.concatenate(
        (hub_section.plus_chart[:, 0], hub_section.minus_chart[:, 0])
    )
    lower = float(min(channel_bounds[0], root_stations.min()))
    upper = float(max(channel_bounds[1], root_stations.max()))
    if not np.isfinite([lower, upper]).all() or upper <= lower:
        raise ValueError("The hub conformal interval must be finite and increasing.")

    # Include blade root samples and channel endpoints so the revolved profile
    # agrees with the actual root geometry, not just the nominal camber extent.
    stations = np.unique(
        np.r_[
            np.linspace(lower, upper, stream_samples),
            channel_bounds,
            root_stations if include_root_stations else [],
        ]
    )
    hub = np.asarray(mapper.from_prime(stations), dtype=float)
    if (
        hub.shape != (len(stations), 2)
        or not np.isfinite(hub).all()
        or np.any(hub[:, 1] <= 0)
    ):
        raise ValueError("The hub profile must contain finite positive radii.")
    nose_context = None
    continuation_info = {
        "hub_continuation_control_points_zr_m": None,
        "hub_continuation_profile_zr_m": None,
        "hub_continuation_curvatures_per_m": None,
        "hub_continuation_length_m": 0.0,
    }
    if nose_length_m > 0 or (
        callable(getattr(mapper, "derivative", None))
        and callable(getattr(mapper, "u_from_prime", None))
    ):
        continued_hub, join, tangent, curvature, continuation_info = _hub_nose_context(
            result,
            mapper,
            lower,
            hub,
            stations,
            nose_samples,
            refine=include_root_stations,
        )
        nose_context = (join, tangent, curvature)
        if nose_length_m > 0:
            hub = continued_hub
    continuation_info["hub_continuation_active"] = bool(
        nose_length_m > 0
        and continuation_info["hub_continuation_control_points_zr_m"] is not None
    )
    scale = max(float(np.ptp(hub, axis=0).max()), float(hub[:, 1].max()))
    tolerance = 1e-11 * scale
    # Near-coincident chart samples can otherwise introduce vanishing slivers.
    retained = [0]
    # Rounded NACA caps add close projected root stations. Retain a station
    # only when its revolved row remains distinct at STL/renderer float32
    # precision. This coalesces numerical duplicates without screening shape.
    rounded_naca = any(
        section.get("thickness", {}).get("family") == "naca"
        and section["thickness"].get("trailing_edge_shape") == "rounded"
        for section in getattr(result, "config", {}).get("sections", [])
    )
    stored_rows = None
    if rounded_naca:
        angle = 2 * np.pi * np.arange(angular_samples) / angular_samples
        stored_rows = np.stack(
            (
                hub[:, 1, None] * np.cos(angle),
                hub[:, 1, None] * np.sin(angle),
                np.broadcast_to(hub[:, 0, None], (len(hub), angular_samples)),
            ),
            axis=-1,
        ).astype(np.float32)

    def resolvable(left, right):
        return stored_rows is None or not np.any(
            np.all(stored_rows[left] == stored_rows[right], axis=-1)
        )

    for index in range(1, len(hub)):
        if np.linalg.norm(hub[index] - hub[retained[-1]]) > tolerance and resolvable(
            index, retained[-1]
        ):
            retained.append(index)
    if retained[-1] != len(hub) - 1:
        retained[-1] = len(hub) - 1
        while len(retained) > 2 and not resolvable(retained[-2], retained[-1]):
            retained.pop(-2)
    hub = hub[retained]

    dimensions = result.channel.dimensions
    bore_default = bore_radius_m is None
    back_default = back_thickness_m is None
    if bore_default:
        bore_radius_m = 0.5 * float(hub[:, 1].min())
    if back_default:
        back_thickness_m = max(dimensions.outlet_width, 0.05 * dimensions.outlet_radius)
    bore_radius_m = _nonnegative_length(bore_radius_m, "bore_radius_m")
    if shaped_backface:
        if (
            isinstance(back_thickness_m, (bool, np.bool_))
            or not isinstance(back_thickness_m, Real)
            or not np.isfinite(back_thickness_m)
        ):
            raise ValueError("back_thickness_m must be a finite length in metres.")
        back_thickness_m = float(back_thickness_m)
    else:
        back_thickness_m = _positive_length(back_thickness_m, "back_thickness_m")
    if bore_radius_m >= float(hub[:, 1].min()) - tolerance:
        raise ValueError("bore_radius_m must be smaller than every hub radius.")
    if not shaped_backface and back_thickness_m <= tolerance:
        raise ValueError(
            "back_thickness_m is too small relative to the disk dimensions."
        )
    if nose_length_m > 0 and bore_radius_m > 0:
        raise ValueError("A rounded nose requires bore_radius_m=0 (solid centre).")
    if 0 < nose_length_m <= tolerance:
        raise ValueError("nose_length_m is too small relative to the disk dimensions.")
    back_z = float(hub[:, 0].max() + back_thickness_m)
    nose_controls, nose = None, None
    resolved_tip_radius = (
        default_nose_tip_radius(hub[0], nose_length_m)
        if nose_tip_radius_m is None
        else nose_tip_radius_m
    )
    nose_info = {
        "nose_kind": "quintic_g2",
        "nose_tip_radius_m": float(resolved_tip_radius),
        "nose_join_point_zr_m": hub[0].tolist(),
        "nose_join_tangent": (
            None if nose_context is None else nose_context[1].tolist()
        ),
        "nose_join_curvature_per_m": (
            None if nose_context is None else float(nose_context[2])
        ),
        "nose_tip_signed_curvature_per_m": -1 / float(resolved_tip_radius),
        "nose_parameter_speeds_m": [0.0, 0.0],
    }
    if nose_length_m > 0:
        nose, nose_controls, nose_info = nose_profile(
            *nose_context, nose_length_m, resolved_tip_radius, nose_samples
        )
        front = np.vstack((nose[:-1], hub))
    else:
        front = hub
    back_settings = {"back_thickness_m": back_thickness_m}
    if backface_center_depth_m is not _UNSET:
        back_settings["backface_center_depth_m"] = backface_center_depth_m
    if backface_transition_radius_m is not _UNSET:
        back_settings["backface_transition_radius_m"] = backface_transition_radius_m
    back_scene = backface_scene(
        back_settings,
        {
            "front_boundary_zr_m": front.tolist(),
            "hub_reference_z_m": float(hub[-1, 0]),
            "legacy_reference_z_m": float(hub[:, 0].max()),
            "outer_radius_m": float(hub[-1, 1]),
            "bore_radius_m": bore_radius_m,
            "hub_start_z_m": float(hub[0, 0]),
            "nose_active": bool(nose_length_m > 0),
            "resolved_rim_thickness_m": back_thickness_m,
        },
        samples=stream_samples,
    )
    profile = np.asarray(back_scene["profile_zr_m"])
    edge_regions = np.asarray(back_scene["edge_regions"], dtype=np.int64)
    back_z = back_scene["back_face_z_m"]
    if validate_geometry and curves_intersect(np.vstack((profile, profile[0]))):
        raise ValueError(
            "The hub crosses the simple disk closing faces; change the hub or disk construction."
        )

    mesh, face_regions = _revolve_profile(profile, angular_samples, edge_regions)
    quality = (
        mesh.validate(closed=True, positive_volume=True)
        if validate_geometry
        else mesh.quality()
    )
    metadata = {
        **nose_info,
        **continuation_info,
        **{
            key: value
            for key, value in back_scene.items()
            if key not in ("profile_zr_m", "edge_regions")
        },
        "profile_edge_regions": edge_regions.tolist(),
        "kind": "axisymmetric_reference_disk",
        "units": "m",
        "structural_design": False,
        "fused_to_blades": False,
        "hub_extent": "full_channel_and_blade_root_extent",
        "hub_conformal_bounds": [lower, upper],
        "bore_radius_m": bore_radius_m,
        "has_bore": bore_radius_m > 0,
        "nose_length_m": nose_length_m,
        "nose_control_points_zr_m": (
            None if nose_controls is None else nose_controls.tolist()
        ),
        "nose_samples": nose_samples if nose_length_m > 0 else 0,
        "back_thickness_m": back_thickness_m,
        "back_face_z_m": back_z,
        "outer_radius_m": float(profile[:, 1].max()),
        "front_face_z_m": float(profile[:, 0].min()),
        "hub_start_z_m": float(hub[0, 0]),
        "bore_radius_source": (
            "half_minimum_sampled_hub_radius" if bore_default else "explicit"
        ),
        "back_thickness_source": (
            "max_outlet_width_and_0.05_outlet_radius" if back_default else "explicit"
        ),
        "angular_samples": angular_samples,
        "hub_profile_samples": len(hub),
        "surface_quality": quality,
        "geometry_validated": bool(validate_geometry),
        "note": "Illustrative disk with optional bore and rounded nose; no structural sizing, fillets, cover disk, or blade/disk Boolean union.",
    }
    return ImpellerDisk(mesh, profile, hub, metadata, face_regions, nose)
