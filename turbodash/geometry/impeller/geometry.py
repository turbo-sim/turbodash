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
from ..blade_parametrization.thickness_models import (
    family_of as thickness_family_of,
    resolved_thickness,
    full_thickness,
    prepare_full_thickness,
    sampling_grid as thickness_sampling_grid,
    trailing_edge_is_rounded,
    rounded_edge_data,
    rounded_cap_samples,
    denton_signed_thickness,
)
from ..blade_parametrization.edges import square_trailing_edge
from .config import config_fingerprint, normalize_config, _section_thickness
from .mapping import StreamSurfaceMap
from .meridional import BladeEdges, MeanlineDimensions, MeridionalChannel, WallShape
from .rake import RakeControl, prepare_section_camber, section_camber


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
        from .angles import EXTRA_FIELDS, resolved_camber

        if any(set(section["camberline"]) & set(EXTRA_FIELDS) for section in controls):
            controls = [
                dict(section, camberline=resolved_camber(section["camberline"]))
                for section in controls
            ]
        if any(
            set(section["thickness"])
            & {"family", "leading_edge_radius_m", "specification"}
            for section in controls
        ):
            physical_controls = []
            for section in controls:
                thickness = resolved_thickness(
                    section["thickness"], mapping.section(section["v"]).length_m
                )
                if section["thickness"].get("specification") == "normalized":
                    # Ratios belong to their own explicit span controls. Resolve
                    # each there before span interpolation, so changing units
                    # preserves the complete blade rather than just its ends.
                    thickness = {
                        key: value
                        for key, value in thickness.items()
                        if not key.endswith("_ratio")
                    }
                    thickness["specification"] = "dimensional"
                physical_controls.append(dict(section, thickness=thickness))
            controls = physical_controls
        self.controls = controls
        self.spans = np.array([section["v"] for section in controls])
        self.mixed = {
            "camberline": len(
                {
                    (
                        section["camberline"].get("family", "turning"),
                        (
                            section["camberline"].get("interpolation", "angle")
                            if section["camberline"].get("family", "turning")
                            == "turning"
                            else None
                        ),
                    )
                    for section in controls
                }
            )
            > 1,
            "thickness": len(
                {
                    (
                        thickness_family_of(section["thickness"]),
                        section["thickness"].get("specification", "dimensional"),
                        (
                            section["thickness"].get("trailing_edge_shape", "cut_off")
                            if thickness_family_of(section["thickness"]) == "naca"
                            else None
                        ),
                    )
                    for section in controls
                }
            )
            > 1,
        }
        self.groups = {}
        for group in ("camberline", "thickness"):
            self.groups[group] = {
                key: (
                    value
                    if isinstance(value, str)
                    else np.array([section[group][key] for section in controls])
                )
                for key, value in controls[0][group].items()
                if all(key in section[group] for section in controls)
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

    def terminal_cap_inputs(self, spans):
        """Interpolate only the three physical inputs needed by rounded rake."""
        thickness = self.groups["thickness"]
        camber = self.groups["camberline"]
        if (
            any(self.mixed.values())
            or thickness.get("family") != "naca"
            or thickness.get("trailing_edge_shape", "cut_off") != "rounded"
            or thickness.get("specification", "dimensional") != "dimensional"
        ):
            return None
        fields = (
            thickness.get("trailing_edge_thickness_m"),
            thickness.get("trailing_edge_wedge_angle_deg"),
            camber.get("outlet_metal_angle_deg"),
        )
        if any(value is None or isinstance(value, str) for value in fields):
            return None
        return tuple(np.interp(spans, self.spans, value) for value in fields)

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
        interval = max(
            0,
            min(np.searchsorted(self.spans, v, side="right") - 1, len(self.spans) - 2),
        )
        lower, upper = self.spans[interval : interval + 2]
        weight = float((v - lower) / (upper - lower))
        for group, mixed in self.mixed.items():
            if not mixed:
                continue
            if weight == 0.0 or weight == 1.0:
                result[group] = deepcopy(self.controls[interval + int(weight)][group])
            else:
                result[group]["_blend"] = [
                    {
                        "weight": 1 - weight,
                        "parameters": deepcopy(self.controls[interval][group]),
                    },
                    {
                        "weight": weight,
                        "parameters": deepcopy(self.controls[interval + 1][group]),
                    },
                ]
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
        if "_blend" in result["camberline"]:
            inlet = sum(
                item["weight"] * item["parameters"]["inlet_metal_angle_deg"]
                for item in result["camberline"]["_blend"]
            )
            result["camberline"]["_inlet_angle_correction_deg"] = (
                result["camberline"]["inlet_metal_angle_deg"] - inlet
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
    side_source_u: np.ndarray | None = None
    sample_u: np.ndarray | None = None

    def from_prime(self, prime):
        return self.mapping.from_prime(prime)


@dataclass
class ImpellerGeometry:
    """A blade family and its common mesh sampling parameter.

    ``u`` samples the body on [0, 1]. When circular NACA caps are present,
    a separate [1, 2] tail samples arc progress. Actual conformal coordinates
    are retained in each section's ``prime`` and ``u`` arrays.
    """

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
    _camber_evaluator: object = None
    splitter: object = None

    def section(self, v):
        """Evaluate any span on the same streamwise grid (not an XYZ loft)."""
        return self.sample_section(v, self.u)

    def sample_section(self, v, u):
        """Evaluate the authoritative family on an explicit display/export grid."""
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
            np.asarray(u, dtype=float),
            self.config["numerics"]["integration_points"],
            rake=self.rake_control,
            camber_evaluator=self._camber_evaluator,
        )


def _interpolate_section(config, mapping, v):
    """Compatibility evaluator; builds prepare one reusable interpolator."""
    return _SectionInterpolator(config, mapping)(v)


def thickness_context(section_map, control):
    """Physical camber metrics at both ends of the normalized conformal law."""
    radii = np.asarray(
        section_map.from_prime(np.array([0.0, section_map.prime_length]))
    )[:, 1]
    angles = np.deg2rad(
        [
            control["camberline"]["inlet_metal_angle_deg"],
            control["camberline"]["outlet_metal_angle_deg"],
        ]
    )
    metrics = section_map.prime_length * radii / np.abs(np.cos(angles))
    return dict(
        length_m=section_map.length_m,
        leading_metric_m=float(metrics[0]),
        trailing_metric_m=float(metrics[1]),
    )


def section_thickness_context(config, section="hub"):
    """Resolve metrics for a named endpoint or integer control-section index.

    Negative indices follow Python indexing. No blade, disk or plot is built.
    """
    config = normalize_config(config)
    if isinstance(section, str) and section in ("hub", "shroud"):
        index = 0 if section == "hub" else -1
    elif isinstance(section, (int, np.integer)) and not isinstance(
        section, (bool, np.bool_)
    ):
        index = int(section)
    else:
        raise ValueError("Choose hub, shroud, or an integer thickness control index.")
    if not -len(config["sections"]) <= index < len(config["sections"]):
        raise ValueError("Thickness control index is outside the configured sections.")
    control = config["sections"][index]
    spans = np.asarray([s["v"] for s in config["sections"]])
    mapping = _mapping_for_design(config, spans, True)
    return thickness_context(mapping.section(control["v"]), control)


def _cutoff_section_charts(
    section_map,
    control,
    stations,
    integration_points,
    rake,
    context,
    camber_evaluator=None,
    prepared_camber=None,
    prepared_thickness=None,
):
    """Evaluate source normal offsets and apply a true constant-m-prime cut."""
    if prepared_thickness is None:
        prepared_thickness = prepare_full_thickness(control["thickness"], **context)
    source_radius = getattr(section_map, "_source_radius", None)
    source_angle = getattr(prepared_camber, "angle", None)
    coordinate_only = callable(source_angle)
    endpoint_state = None

    def source_metric(values):
        local_prime = section_map.prime_length * values
        local_radius = (
            source_radius(values) if source_radius is not None
            else section_map.from_prime(local_prime)[:, 1]
        )
        target = prepared_thickness(values)
        return local_prime, target / (2 * local_radius)

    def source_side(sign, values):
        nonlocal endpoint_state
        values = np.asarray(values, dtype=float)
        endpoint = coordinate_only and values.shape == (1,) and values[0] == 1.0
        if endpoint and endpoint_state is not None:
            chart, offset = endpoint_state
            return chart + sign * offset
        if prepared_camber is not None:
            local_beta, local_theta = prepared_camber.points(values)
        else:
            # Arbitrary external callbacks retain their original endpoint
            # convention. Prepared built-in evaluators already anchor rake.
            augmented = np.r_[values, 1.0]
            local_beta, local_theta, _ = (camber_evaluator or section_camber)(
                section_map, control, augmented, integration_points, rake=rake
            )
            local_beta, local_theta = local_beta[:-1], local_theta[:-1]
        local_prime, factor = source_metric(values)
        offset = factor[:, None] * np.column_stack(
            (-np.sin(local_beta), np.cos(local_beta))
        )
        chart = np.column_stack((local_prime, local_theta))
        if endpoint:
            endpoint_state = chart, offset
        return chart + sign * offset

    def source_m_prime(sign, values):
        values = np.asarray(values, dtype=float)
        if values.shape == (1,) and values[0] == 1.0 and endpoint_state is not None:
            chart, offset = endpoint_state
            return chart[:, 0] + sign * offset[:, 0]
        local_beta = source_angle(values)
        local_prime, factor = source_metric(values)
        # Keep the same normal-offset multiplication and addition order as
        # source_side; azimuth, rake placement and the second coordinate do
        # not enter a constant-m-prime intersection.
        return local_prime + sign * (factor * (-np.sin(local_beta)))

    transition = control["thickness"].get("maximum_thickness_location", 0.3)
    return square_trailing_edge(
        source_side, stations, section_map.prime_length, transition,
        source_m_prime=source_m_prime if coordinate_only else None,
    )


def has_circular_cap(thickness):
    """Return whether this section needs a separately sampled circular arc."""
    if "_blend" in thickness:
        return any(
            has_circular_cap(item["parameters"])
            for item in thickness["_blend"]
            if item["weight"] != 0
        )
    field = (
        "trailing_edge_thickness_ratio"
        if thickness.get("specification") == "normalized"
        and "trailing_edge_thickness_ratio" in thickness
        else "trailing_edge_thickness_m"
    )
    return (
        thickness_family_of(thickness) == "naca"
        and trailing_edge_is_rounded(thickness)
        and thickness.get(field, 1.0) != 0
    )


def section_sampling_grid(body_grid, controls, cap_count=41):
    """Add one common arc-progress tail without changing the body stations."""
    grid = np.asarray(body_grid, dtype=float)
    if np.max(grid) <= 1 and any(has_circular_cap(c["thickness"]) for c in controls):
        # Arc length is linear in progress. Uniform angles avoid squashing
        # the final surface-cap triangles near the common round tip.
        progress = np.linspace(0, 1, cap_count)
        grid = np.r_[grid, 1 + progress[1:]]
    return grid


def _cap_offsets(thickness, context, progress):
    if "_blend" in thickness:
        return sum(
            item["weight"] * _cap_offsets(item["parameters"], context, progress)
            for item in thickness["_blend"]
        )
    if has_circular_cap(thickness):
        return rounded_cap_samples(thickness, **context, progress=progress)
    # Generic mixed-law API: the non-circular contribution ends at its body
    # shoulder. Only its finite normal width remains in the blended arc tail.
    half = 0.5 * float(full_thickness(1.0, thickness, **context))
    return np.column_stack((np.zeros_like(progress), np.full_like(progress, half)))


def _build_section(
    mapping,
    control,
    u,
    integration_points,
    *,
    rake=None,
    camber_evaluator=None,
):
    section_map = mapping.section(control["v"])
    sample_u = section_sampling_grid(u, [control])
    circular = has_circular_cap(control["thickness"])
    tail = sample_u > 1
    # Non-cap sections in a generic mixed-law design use the same mesh row
    # count, while their physical law still spans its original [0, 1].
    u = (
        sample_u[sample_u <= 1]
        if circular
        else sample_u / 2 if np.any(tail) else sample_u
    )
    family = thickness_family_of(control["thickness"])
    thickness = (
        _section_thickness(control, section_map.length_m)
        if family == "denton"
        else None
    )
    if camber_evaluator is None:
        prepared_camber = prepare_section_camber(
            section_map, control, integration_points, rake=rake
        )

        def evaluate_camber(values):
            return section_camber(
                section_map, control, values, integration_points,
                rake=rake, _prepared=prepared_camber,
            )
    elif callable(getattr(camber_evaluator, "prepare", None)):
        prepared_camber = camber_evaluator.prepare(
            section_map, control, integration_points, rake=rake
        )
        evaluate_camber = prepared_camber
    else:
        prepared_camber = None

        def evaluate_camber(values):
            return camber_evaluator(
                section_map, control, values, integration_points, rake=rake
            )

    beta, theta, rake_details = evaluate_camber(u)
    context = thickness_context(section_map, control) if family != "denton" else None
    prepared_thickness = (
        prepare_full_thickness(control["thickness"], **context)
        if family != "denton" else None
    )
    prime = section_map.prime_length * u
    camber_chart = np.column_stack((prime, theta))
    meridional_u = section_map.u_from_prime(prime)
    zr = section_map.point(meridional_u)
    radius = zr[:, 1]
    target = (
        section_map.length_m * denton_signed_thickness(u, thickness)[1]
        if family == "denton"
        else prepared_thickness(u)
    )
    # Explicit local metric correction: ds^2 = r^2 (dm_prime^2 + dtheta^2).
    # This targets paired Euclidean thickness to first order; measure the finite
    # 3-D distance afterwards, without a root solve or remapping iteration.
    offset = (target / (2 * radius))[:, None] * np.column_stack(
        (-np.sin(beta), np.cos(beta))
    )
    plus_chart, minus_chart = camber_chart + offset, camber_chart - offset
    if not circular:
        # Cut-off diagnostics measure the original normal pairs before cutting.
        # Circular sections map their completed body and cap together below.
        side_chart = np.stack((plus_chart, minus_chart))
        source_side_u = section_map.u_from_prime(side_chart[..., 0])
        source_plus, source_minus = _xyz(
            section_map.point(source_side_u), side_chart[..., 1]
        )
        measured = np.linalg.norm(source_plus - source_minus, axis=-1)
    source_parameters, cut_treatments = None, None
    rounded = trailing_edge_is_rounded(control["thickness"])
    if circular:
        # Evaluate the body exactly as the cut-off law, then append the
        # original explicit circle in the fixed terminal tangent frame.
        if u[-1] == 1.0:
            angle, azimuth = float(beta[-1]), float(theta[-1])
        else:
            end_beta, end_theta, _ = evaluate_camber(np.array([1.0]))
            angle, azimuth = float(end_beta[0]), float(end_theta[0])
        end_radius = float(section_map.from_prime(section_map.prime_length)[1])
        cap = _cap_offsets(control["thickness"], context, sample_u[tail] - 1)
        tangent = np.array([np.cos(angle), np.sin(angle)])
        normal = np.array([-np.sin(angle), np.cos(angle)])
        endpoint = np.array([section_map.prime_length, azimuth])
        centreline = endpoint + cap[:, :1] / end_radius * tangent
        cap_offset = cap[:, 1:] / end_radius * normal
        cap_plus, cap_minus = centreline + cap_offset, centreline - cap_offset
        plus_chart = np.vstack((plus_chart, cap_plus))
        minus_chart = np.vstack((minus_chart, cap_minus))
        if rounded:
            # Exact shared seam, including nonzero wedges and signed widths.
            plus_chart[-1] = minus_chart[-1] = centreline[-1]
        side_chart = np.stack((plus_chart, minus_chart))
        side_u = section_map.u_from_prime(side_chart[..., 0])
        plus, minus = _xyz(section_map.point(side_u), side_chart[..., 1])
        prime = np.r_[prime, centreline[:, 0]]
        theta = np.r_[theta, centreline[:, 1]]
        beta = np.r_[beta, np.full(len(cap), angle)]
        u = prime / section_map.prime_length
        meridional_u = section_map.u_from_prime(prime)
        zr = section_map.point(meridional_u)
        radius = zr[:, 1]
        target = np.r_[target, 2 * cap[:, 1]]
        measured = np.linalg.norm(plus - minus, axis=-1)
        comparison = np.abs(target)
        active = comparison > np.max(comparison) * 1e-8
        relative_error = np.abs(measured[active] / comparison[active] - 1)
    elif not rounded:
        side_chart, source_parameters, cut_treatments = _cutoff_section_charts(
            section_map,
            control,
            u,
            integration_points,
            rake,
            context,
            camber_evaluator=camber_evaluator,
            prepared_camber=prepared_camber,
            prepared_thickness=prepared_thickness,
        )
        plus_chart, minus_chart = side_chart
        side_u = section_map.u_from_prime(side_chart[..., 0])
        plus, minus = _xyz(section_map.point(side_u), side_chart[..., 1])
        absolute_target = np.abs(target)
        active = absolute_target > np.max(absolute_target) * 1e-8
        relative_error = np.abs(measured[active] / absolute_target[active] - 1)
    else:
        side_u, plus, minus = source_side_u, source_plus, source_minus
        comparison = np.abs(target)
        active = comparison > np.max(comparison) * 1e-8
        relative_error = np.abs(measured[active] / comparison[active] - 1)
    diagnostics = {
        "rake": rake_details,
        "v": float(control["v"]),
        "meridional_length_m": section_map.length_m,
        "conformal_length": section_map.prime_length,
        "wrap_angle_deg": float(np.rad2deg(theta[-1] - theta[0])),
        "maximum_target_thickness_m": float(np.max(target)),
        "maximum_measured_thickness_m": float(np.max(measured)),
        "maximum_relative_thickness_error": (
            float(np.max(relative_error)) if relative_error.size else 0.0
        ),
        "maximum_absolute_thickness_error_m": float(
            np.max(np.abs(measured - np.abs(target)))
        ),
        "minimum_side_meridional_u": float(side_u.min()),
        "maximum_side_meridional_u": float(side_u.max()),
    }
    if family != "denton" and not rounded and not circular:
        diagnostics.update(
            thickness_family=family,
            thickness_measurement="matched source normal-offset pairs before trailing-edge cut",
            trailing_edge="constant_m_prime_cut",
            trailing_edge_cut_m_prime=float(section_map.prime_length),
            trailing_edge_cut_width_m=float(
                radius[-1] * abs(plus_chart[-1, 1] - minus_chart[-1, 1])
            ),
            trailing_edge_cut_chord_m=float(np.linalg.norm(plus[-1] - minus[-1])),
            trailing_edge_source_parameters=source_parameters[:, -1].tolist(),
            trailing_edge_cut_treatments=cut_treatments,
            leading_metric_m=float(context["leading_metric_m"]),
        )
    elif family != "denton":
        diagnostics.update(
            thickness_family=family,
            thickness_measurement="matched rounded normal-offset pairs",
            trailing_edge="rounded_cap",
            leading_metric_m=float(context["leading_metric_m"]),
        )
        if family == "naca":
            diagnostics["rounded_trailing_edge"] = rounded_edge_data(
                control["thickness"], **context
            )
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
        source_parameters,
        sample_u,
    )


def build_impeller(config, *, use_cache=True):
    """Build one blade over curved stream surfaces and sampled diagnostics.

    Span controls are interpolated as scalar parameters, then each section is
    constructed on its own surface. Result u is normalized conformal distance;
    mapping.point(u,v) instead uses normalized meridional footprint position.
    Rounded endpoints coincide exactly; finite-edge families retain both cut
    vertices at constant final m-prime. Caps and periodic copies are exports.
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
        if thickness_family_of(t) != "denton":
            # Sampling knots depend only on normalized law locations; no
            # physical thickness metric is used to construct this grid.
            extras.extend(thickness_sampling_grid(t, 41))
            continue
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
    # Preserve the exact body endpoint after ordinary station deduplication.
    u[0], u[-1] = 0.0, 1.0
    u = section_sampling_grid(u, controls)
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
    if max_error > 0.01 and all(
        thickness_family_of(s["thickness"]) == "denton" for s in config["sections"]
    ):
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
        "splitters": config["construction"]["splitters"],
        "streamwise_samples": len(u),
        "spanwise_samples": len(v),
        "sections": [s.diagnostics for s in sections],
        "warnings": warnings,
    }
    result = ImpellerGeometry(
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
    if config["construction"]["splitters"]:
        from .splitters import build_splitter

        result.splitter = build_splitter(result)
    return result
