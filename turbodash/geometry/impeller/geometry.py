"""Explicit stream-surface impeller construction, independent of UI and meshing.

Positive theta follows rotation about +z; beta is measured from the positive
meridional tangent toward positive theta. XYZ is (r cos theta, r sin theta, z).
No flow-side label is inferred for a reversible machine.
"""

from copy import deepcopy
from dataclasses import dataclass
from functools import lru_cache
import json

import numpy as np
from ..blade_parametrization.geometry import denton_thickness
from .config import config_fingerprint, normalize_config, _section_thickness
from .mapping import StreamSurfaceMap
from .meridional import BladeEdges, MeanlineDimensions, MeridionalChannel, WallShape
from .rake import RakeControl, section_camber


def _xyz(zr, theta):
    return np.stack(
        (zr[..., 1] * np.cos(theta), zr[..., 1] * np.sin(theta), zr[..., 0]), axis=-1
    )


def chart_to_xyz(mapping_section, chart):
    """Map dimensionless (m_prime, theta) coordinates onto one curved surface."""
    chart = np.asarray(chart, dtype=float)
    zr = mapping_section.from_prime(chart[..., 0])
    return _xyz(zr, chart[..., 1])


@lru_cache(maxsize=4)
def _prepared_mapping(key):
    """Private geometry-only template; never expose this cached mutable object."""
    inputs = json.loads(key)
    channel = MeridionalChannel(
        MeanlineDimensions(**inputs["dimensions"]),
        WallShape(**inputs["hub"]),
        WallShape(**inputs["shroud"]),
        control_point_displacements=inputs["control_point_displacements"],
        family=inputs.get("meridional_family", "smooth_bezier"),
    )
    mapping = StreamSurfaceMap(
        channel,
        BladeEdges(**inputs["blade_edges"]),
        integration_points=inputs["integration_points"],
    )
    for span in inputs["spans"]:
        mapping.section(span)
    return mapping


def clear_geometry_cache():
    """Release the bounded meridional-preparation cache, including for timings."""
    _prepared_mapping.cache_clear()


def geometry_cache_info():
    """Return hit/miss counts and the bounded cache size (not design results)."""
    return _prepared_mapping.cache_info()


def _mapping_for_design(config, spans, use_cache):
    inputs = {
        name: config[name]
        for name in (
            "dimensions",
            "hub",
            "shroud",
            "control_point_displacements",
            "blade_edges",
        )
    }
    if "meridional_family" in config:
        inputs["meridional_family"] = config["meridional_family"]
    inputs.update(
        integration_points=config["numerics"]["integration_points"],
        spans=spans.tolist(),
    )
    key = json.dumps(inputs, sort_keys=True, allow_nan=False)
    if not use_cache:
        return _prepared_mapping.__wrapped__(key)
    # Results remain independent snapshots, including their publicly accessible
    # channel, PCHIP coefficients and arbitrary-span section caches. Returning
    # the cached template itself would let callers corrupt later designs.
    return _prepared_mapping(key).copy_for_new_design()


class _SectionInterpolator:
    """Prepare scalar control arrays and LE control radii once per design."""

    def __init__(self, config, mapping):
        self.mapping = mapping
        controls = config["sections"]
        self.spans = np.array([section["v"] for section in controls])
        self.groups = {}
        for group in ("camberline", "thickness"):
            self.groups[group] = {
                key: (
                    value
                    if isinstance(value, str)
                    else np.array([section[group][key] for section in controls])
                )
                for key, value in controls[0][group].items()
            }
        self.stacking = np.array(
            [section["stacking_offset_deg"] for section in controls]
        )
        self.tangent_radius = config["inlet_interpolation"] == "tangent_radius"
        if self.tangent_radius:
            self.radii = np.asarray(mapping.point(0, self.spans))[:, 1]
            self.inlet_slopes = np.tan(
                np.deg2rad(self.groups["camberline"]["inlet_metal_angle_deg"])
            )

    def __call__(self, v):
        result = {"v": float(v)}
        for group, values in self.groups.items():
            result[group] = {
                key: (
                    value
                    if isinstance(value, str)
                    else float(np.interp(v, self.spans, value))
                )
                for key, value in values.items()
            }
        result["stacking_offset_deg"] = float(np.interp(v, self.spans, self.stacking))
        if self.tangent_radius:
            index = min(
                np.searchsorted(self.spans, v, side="right") - 1, len(self.spans) - 2
            )
            r0, r1 = self.radii[index : index + 2]
            if abs(r1 - r0) < 1e-12 * max(self.radii):
                raise ValueError(
                    "tangent_radius needs distinct LE control radii; use angle_span for this footprint."
                )
            radius = float(self.mapping.point(0, v)[1])
            fraction = (radius - r0) / (r1 - r0)
            if fraction < -1e-10 or fraction > 1 + 1e-10:
                raise ValueError(
                    "LE radius leaves its control interval; use angle_span or add span controls."
                )
            slopes = self.inlet_slopes[index : index + 2]
            result["camberline"]["inlet_metal_angle_deg"] = float(
                np.rad2deg(np.arctan(slopes[0] + fraction * (slopes[1] - slopes[0])))
            )
        return result


@dataclass
class ImpellerSection:
    v: float
    u: np.ndarray
    parameters: dict
    mapping: object
    meridional_u: np.ndarray
    prime: np.ndarray
    radius: np.ndarray
    beta: np.ndarray
    theta: np.ndarray
    target_thickness_m: np.ndarray
    measured_thickness_m: np.ndarray
    plus_chart: np.ndarray
    minus_chart: np.ndarray
    camber: np.ndarray
    plus: np.ndarray
    minus: np.ndarray
    diagnostics: dict

    def from_prime(self, prime):
        return self.mapping.from_prime(prime)


@dataclass
class ImpellerGeometry:
    config: dict
    fingerprint: str
    channel: MeridionalChannel
    mapping: StreamSurfaceMap
    u: np.ndarray
    v: np.ndarray
    sections: list
    plus: np.ndarray
    minus: np.ndarray
    camber: np.ndarray
    blade_count: int
    diagnostics: dict
    rake_control: object = None
    _section_interpolator: object = None

    def section(self, v):
        """Evaluate any span on the same streamwise grid (not an XYZ loft)."""
        if config_fingerprint(normalize_config(self.config)) != self.fingerprint:
            raise ValueError(
                "Geometry inputs changed after evaluation; call build_impeller with the edited configuration."
            )
        if (
            isinstance(v, bool)
            or not np.isscalar(v)
            or not np.isfinite(v)
            or not 0 <= v <= 1
        ):
            raise ValueError("v must be a finite scalar in [0, 1].")
        control = (
            self._section_interpolator(float(v))
            if self._section_interpolator is not None
            else _interpolate_section(self.config, self.mapping, float(v))
        )
        return _build_section(
            self.mapping,
            control,
            self.u,
            self.config["numerics"]["integration_points"],
            rake=self.rake_control,
        )


def _interpolate_section(config, mapping, v):
    """Compatibility evaluator; builds prepare one reusable interpolator."""
    return _SectionInterpolator(config, mapping)(v)


def _build_section(
    mapping,
    control,
    u,
    integration_points,
    *,
    rake=None,
):
    section_map = mapping.section(control["v"])
    thickness = _section_thickness(control, section_map.length_m)
    beta, theta, rake_details = section_camber(
        section_map, control, u, integration_points, rake=rake
    )
    prime = section_map.prime_length * u
    camber_chart = np.column_stack((prime, theta))
    meridional_u = section_map.u_from_prime(prime)
    zr = section_map.point(meridional_u)
    radius = zr[:, 1]
    target = section_map.length_m * denton_thickness(u, thickness)[1]
    # Explicit local metric correction: ds^2 = r^2 (dm_prime^2 + dtheta^2).
    # This targets paired Euclidean thickness to first order; measure the finite
    # 3-D distance afterwards, without a root solve or remapping iteration.
    offset = (target / (2 * radius))[:, None] * np.column_stack(
        (-np.sin(beta), np.cos(beta))
    )
    plus_chart, minus_chart = camber_chart + offset, camber_chart - offset
    side_chart = np.stack((plus_chart, minus_chart))
    side_u = section_map.u_from_prime(side_chart[..., 0])
    plus, minus = _xyz(section_map.point(side_u), side_chart[..., 1])
    measured = np.linalg.norm(plus - minus, axis=-1)
    active = target > np.max(target) * 1e-8
    relative_error = np.abs(measured[active] / target[active] - 1)
    diagnostics = {
        "rake": rake_details,
        "v": float(control["v"]),
        "meridional_length_m": section_map.length_m,
        "conformal_length": section_map.prime_length,
        "wrap_angle_deg": float(np.rad2deg(theta[-1] - theta[0])),
        "maximum_target_thickness_m": float(np.max(target)),
        "maximum_measured_thickness_m": float(np.max(measured)),
        "maximum_relative_thickness_error": float(np.max(relative_error)),
        "maximum_absolute_thickness_error_m": float(np.max(np.abs(measured - target))),
        "minimum_side_meridional_u": float(side_u.min()),
        "maximum_side_meridional_u": float(side_u.max()),
    }
    return ImpellerSection(
        control["v"],
        u,
        deepcopy(control),
        section_map,
        meridional_u,
        prime,
        radius,
        beta,
        theta,
        target,
        measured,
        plus_chart,
        minus_chart,
        _xyz(zr, theta),
        plus,
        minus,
        diagnostics,
    )


def build_impeller(config, *, use_cache=True):
    """Build one blade over curved stream surfaces and sampled diagnostics.

    Span controls are interpolated as scalar parameters, then each section is
    constructed on its own surface. Result u is normalized conformal distance;
    mapping.point(u,v) instead uses normalized meridional footprint position.
    Rounded endpoints coincide exactly. Caps and periodic copies are exports.
    Geometry-only preparation is cached across designs; use_cache=False gives
    an uncached evaluation. Blade collision assessment is outside this API.
    """
    config = normalize_config(config)
    numerics = config["numerics"]
    v = np.unique(
        np.r_[
            np.linspace(0, 1, numerics["spanwise_points"]),
            [s["v"] for s in config["sections"]],
        ]
    )
    mapping = _mapping_for_design(config, v, use_cache)
    channel = mapping.channel
    interpolate = _SectionInterpolator(config, mapping)
    rake = RakeControl(mapping, config, interpolate)
    controls = [interpolate(span) for span in v]
    base = 0.5 * (1 - np.cos(np.linspace(0, np.pi, numerics["streamwise_points"])))
    edge = 0.5 * (1 - np.cos(np.linspace(0, np.pi, 25)))
    extras = []
    for control in controls:
        t = control["thickness"]
        extras.extend(
            [
                t["maximum_thickness_location"],
                t["leading_edge_fraction"],
                1 - t["trailing_edge_fraction"],
            ]
        )
        extras.extend(t["leading_edge_fraction"] * edge)
        extras.extend(1 - t["trailing_edge_fraction"] * edge)
    u = np.unique(np.r_[base, extras])
    u = u[np.r_[True, np.diff(u) > 1e-13]]
    # Deduplication can retain a shoulder immediately before 1 instead of the
    # exact endpoint. Preserve both rounded seams even for extreme controls.
    u[0], u[-1] = 0.0, 1.0
    sections = [
        _build_section(
            mapping,
            control,
            u,
            numerics["integration_points"],
            rake=rake,
        )
        for control in controls
    ]
    plus, minus, camber = [
        np.stack([getattr(s, name) for s in sections])
        for name in ("plus", "minus", "camber")
    ]
    if not np.all(np.isfinite(np.stack((plus, minus, camber)))):
        raise ValueError("Impeller coordinates must be finite.")
    max_error = max(s.diagnostics["maximum_relative_thickness_error"] for s in sections)
    warnings = []
    if max_error > 0.01:
        warnings.append(
            "Explicit local-metric thickness differs from measured paired 3-D distance by more than 1%; inspect thickness/curvature."
        )
    diagnostics = {
        "rake": rake.diagnostics(sections),
        "coordinate_system": "XYZ=(r*cos(theta), r*sin(theta), z); metres; beta from +meridional toward +theta",
        "thickness_method": "explicit symmetric local metric, measured paired Euclidean residual; no iterative correction",
        "maximum_relative_thickness_error": max_error,
        "maximum_absolute_thickness_error_m": max(
            s.diagnostics["maximum_absolute_thickness_error_m"] for s in sections
        ),
        "validation_scope": "Finite coordinates, channel orientation and scalar-law domains; no blade collision assessment.",
        "shrouded": True,
        "tip_clearance_m": 0.0,
        "splitters": False,
        "streamwise_samples": len(u),
        "spanwise_samples": len(v),
        "sections": [s.diagnostics for s in sections],
        "warnings": warnings,
    }
    return ImpellerGeometry(
        config,
        config_fingerprint(config),
        channel,
        mapping,
        u,
        v,
        sections,
        plus,
        minus,
        camber,
        config["blade_count"],
        diagnostics,
        rake,
        interpolate,
    )
