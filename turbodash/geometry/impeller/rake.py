"""Explicit trailing-edge rake and independent leading-edge constraints.

Positive rake moves toward +theta while following the meridional trailing
edge from hub to shroud. At a radial outlet this is opposite to increasing z
for the standard channel orientation. Rake is independent of blade backsweep.
"""

from copy import deepcopy

import numpy as np
from scipy.integrate import cumulative_simpson
from scipy.interpolate import CubicSpline, PchipInterpolator

from ..blade_parametrization.thickness_models import (
    family_of as thickness_family,
    rounded_edge_data,
    trailing_edge_is_rounded,
)

from .angles import family_of, metal_angle, prepare_integrated_tangent


def _prepare_integral(parameters, integration_points):
    if family_of(parameters) != "turning":
        return prepare_integrated_tangent(parameters, integration_points)
    grid = np.linspace(0, 1, integration_points)
    integral = cumulative_simpson(
        np.tan(metal_angle(grid, parameters)), x=grid, initial=0.0
    )
    return PchipInterpolator(grid, integral)


def _legacy_camber(section_map, control, u, integration_points):
    parameters = control["camberline"]
    beta = metal_angle(u, parameters)
    values = _prepare_integral(parameters, integration_points)(u)
    theta = (
        np.deg2rad(control["stacking_offset_deg"]) + section_map.prime_length * values
    )
    return beta, theta


class PreparedSectionCamber:
    """One section's angle integral and placement, reused by cut root probes.

    The object is local to an evaluated section. It stores no global design
    cache and does not outlive or mutate the source inputs. The original
    integration grid, quadrature, interpolation and arithmetic order remain
    unchanged; queries merely reuse their prepared integral and rake shift.
    """

    def __init__(self, section_map, control, integration_points, *, rake=None):
        self.parameters = deepcopy(control["camberline"])
        self.integral = _prepare_integral(self.parameters, integration_points)
        self.prime_length = section_map.prime_length
        self.stacking = np.deg2rad(control["stacking_offset_deg"])
        self.controlled = rake is not None and rake.mode == "trailing_edge"
        self.tip_shift = (
            trailing_tip_data(section_map, control)[1]
            if _has_circular_cap(control["thickness"])
            else 0.0
        )
        self.nominal_end = float(self.stacking + self.prime_length * self.integral(1.0))
        self.target = float(rake.target(control["v"])) if self.controlled else None
        self.shift = (
            self.target - self.tip_shift - self.nominal_end if self.controlled else 0.0
        )
        family = family_of(self.parameters)
        self.details = dict(
            law="legacy_turning" if family == "turning" else family,
            inactive_camberline_controls=(
                [] if family == "turning"
                else ["turning_location", "turning_concentration", "interpolation"]
            ),
            mode=rake.mode if rake is not None else "free",
            target_te_azimuth_deg=(float(np.rad2deg(self.target)) if self.controlled else None),
            rounded_cap_azimuth_increment_deg=float(np.rad2deg(self.tip_shift)),
            interior_law="legacy_turning" if family == "turning" else family,
        )

    def angle(self, u):
        """Angle only; a source-side cut coordinate does not depend on azimuth."""
        return metal_angle(u, self.parameters)

    def points(self, u):
        """Angle and placed azimuth only; source-side probes need no metadata."""
        beta = self.angle(u)
        theta = self.stacking + self.prime_length * self.integral(u)
        if self.controlled:
            theta = theta + self.shift
        return beta, theta

    def __call__(self, u):
        beta, theta = self.points(u)
        end = self.nominal_end + self.shift if self.controlled else float(theta[-1])
        details = dict(self.details)
        details.update(
            actual_le_azimuth_deg=float(np.rad2deg(theta[0])),
            actual_te_azimuth_deg=float(np.rad2deg(end + self.tip_shift)),
            body_trailing_azimuth_deg=float(np.rad2deg(end)),
        )
        return beta, theta, details


def prepare_section_camber(section_map, control, integration_points, *, rake=None):
    """Return a section-local evaluator without any cross-design result cache."""
    return PreparedSectionCamber(section_map, control, integration_points, rake=rake)


def _has_circular_cap(parameters):
    if "_blend" in parameters:
        return any(
            _has_circular_cap(item["parameters"]) for item in parameters["_blend"]
        )
    field = (
        "trailing_edge_thickness_ratio"
        if parameters.get("specification") == "normalized"
        and "trailing_edge_thickness_ratio" in parameters
        else "trailing_edge_thickness_m"
    )
    return (
        thickness_family(parameters) == "naca"
        and trailing_edge_is_rounded(parameters)
        and parameters.get(field, 1.0) != 0
    )


def _cap_extension(parameters, length_m):
    if "_blend" in parameters:
        return sum(
            item["weight"] * _cap_extension(item["parameters"], length_m)
            for item in parameters["_blend"]
        )
    if _has_circular_cap(parameters):
        return rounded_edge_data(parameters, length_m)["tangent_extension_m"]
    return 0.0


def trailing_tip_data(section_map, control):
    """Actual terminal meridional point and appended-cap azimuth increment.

    The explicit NACA circle is drawn in the nominal trailing tangent frame.
    Its tangent extension contributes to both conformal coordinates before
    the existing stream-surface map places the final point in three dimensions.
    """
    extension = _cap_extension(control["thickness"], section_map.length_m)
    body = np.asarray(section_map.from_prime(section_map.prime_length))
    if extension == 0:
        return body, 0.0
    angle = float(metal_angle(np.array([1.0]), control["camberline"])[0])
    scale = extension / body[1]
    tip = section_map.from_prime(section_map.prime_length + scale * np.cos(angle))
    return np.asarray(tip), float(scale * np.sin(angle))


def _channel_end_tip_points(mapping, spans, controls=None, *, terminal_inputs=None):
    """Evaluate eligible cap tips with the map's analytic endpoint extension.

    The ordinary channel-end footprint needs no section arclength or inverse
    interpolation tables: after that endpoint, the map follows its tangent.
    Other footprints and reversed caps retain the general section inverse.
    """
    from .mapping import StreamSurfaceMap

    spans = np.asarray(spans, dtype=float)
    if type(mapping) is not StreamSurfaceMap or not np.all(
        mapping.edges.trailing(spans) == 1.0
    ):
        return None

    def dimensional(parameters):
        if "_blend" in parameters:
            return all(
                dimensional(item["parameters"])
                for item in parameters["_blend"]
                if item["weight"] != 0
            )
        return parameters.get("specification", "dimensional") != "normalized"

    if terminal_inputs is None and not all(
        dimensional(control["thickness"]) for control in controls
    ):
        return None
    body = np.asarray(mapping.point(1, spans))
    if np.any(body[:, 1] <= 0):
        return None
    # _SectionInterpolator resolves ratios at their own control sections
    # before interpolation. Only physical dimensions are used in this path.
    if terminal_inputs is None:
        extension = np.asarray(
            [_cap_extension(control["thickness"], 1.0) for control in controls]
        )
        angle = np.asarray(
            [
                metal_angle(np.array([1.0]), control["camberline"])[0]
                for control in controls
            ]
        )
    else:
        thickness, wedge, outlet = terminal_inputs
        # Same circle radius and sweep as rounded_edge_data, evaluated in
        # arrays after the section interpolator resolves physical dimensions.
        half_wedge = np.deg2rad(wedge) / 2
        cosine = np.cos(half_wedge)
        cosine = np.where(
            np.abs(cosine) < np.finfo(float).eps,
            np.copysign(np.finfo(float).eps, cosine),
            cosine,
        )
        extension = 0.5 * thickness / cosine * (1 - np.sin(half_wedge))
        angle = np.deg2rad(outlet)
    with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
        delta = extension / body[:, 1] * np.cos(angle)
    if np.any(~np.isfinite(delta)) or np.any(delta < 0):
        return None
    channel_end = np.ones_like(spans)
    endpoint = np.asarray(mapping.channel.point(channel_end, spans))
    derivative = np.asarray(mapping.channel.derivatives(channel_end, spans)[0])
    speed = np.linalg.norm(derivative, axis=-1)
    if np.any(~np.isfinite(speed)) or np.any(speed <= 0):
        return None
    tangent = derivative / speed[:, None]
    radial_slope = tangent[:, 1]
    radius = endpoint[:, 1]
    distance = np.empty_like(delta)
    axial = radial_slope == 0
    distance[axial] = radius[axial] * delta[axial]
    with np.errstate(over="ignore", invalid="ignore"):
        distance[~axial] = (
            radius[~axial]
            * np.expm1(radial_slope[~axial] * delta[~axial])
            / radial_slope[~axial]
        )
    points = endpoint + distance[:, None] * tangent
    points[extension == 0] = body[extension == 0]
    if np.any(~np.isfinite(points)) or np.any(points[:, 1] <= 0):
        # Let the established map retain its numerical-domain handling.
        return None
    return points


class RakeControl:
    """One prepared trailing-edge target, independent of display sampling.

    For the actual terminal meridional curve E(v), including a NACA cap,
    Q(v)=integral_0^v |E_v|/r dv and prescribed rake gamma
    gives theta_TE(v)=reference+tan(gamma)*Q(v). Q uses one regular span
    quadrature table. The target is evaluated at every requested section.

    Trailing-edge stacking rotates each section without changing its angle or
    thickness laws. Leading-edge lean is consequently an outcome. No spanwise
    feasibility screen or interior turning adjustment is performed.
    """

    def __init__(self, mapping, config, interpolate_section):
        self.mapping = mapping
        self.settings = config["rake"]
        self.mode = self.settings["mode"]
        if self.mode not in ("free", "trailing_edge"):
            raise ValueError(
                "Rake control supports only free and trailing_edge modes; preserve_le has been removed."
            )
        self.integration_points = config["numerics"]["integration_points"]
        self._control = interpolate_section
        self.reference = None
        self.feasible_interval = None
        self.feasibility_span_points = 0
        self.tangent = float(np.tan(np.deg2rad(self.settings["angle_deg"])))
        grid = np.linspace(0, 1, self.integration_points)
        circular = any(
            _has_circular_cap(item["thickness"]) for item in config["sections"]
        )
        if circular:
            # A compact meridional table is sufficient for this one-dimensional
            # edge locus. Temporary section maps avoid constructing blades or
            # retaining a dense span-by-stream grid in each geometry snapshot.
            from .mapping import StreamSurfaceSection

            samples = np.unique(
                np.r_[
                    np.linspace(0, 1, 129), [item["v"] for item in config["sections"]]
                ]
            )
            terminal = getattr(self._control, "terminal_cap_inputs", None)
            inputs = terminal(samples) if terminal is not None else None
            points = (
                _channel_end_tip_points(mapping, samples, terminal_inputs=inputs)
                if inputs is not None
                else None
            )
            if points is None:
                controls = [self._control(span) for span in samples]
                points = _channel_end_tip_points(mapping, samples, controls)
            if points is None:
                points = []
                for span, control in zip(samples, controls):
                    section = mapping._sections.get(float(span))
                    if section is None:
                        section = StreamSurfaceSection(mapping, float(span))
                    points.append(trailing_tip_data(section, control)[0])
            curve = CubicSpline(samples, points, axis=0)
            edge = curve(grid)
            speed = np.linalg.norm(curve(grid, 1), axis=-1)
        else:
            edge = mapping.point(1, grid)
            speed = np.linalg.norm(mapping.derivatives(1, grid)[1], axis=-1)
        if np.any(~np.isfinite(speed)) or np.any(speed <= 0):
            raise ValueError("Rake requires a regular meridional trailing edge.")
        cumulative = cumulative_simpson(speed / edge[:, 1], x=grid, initial=0.0)
        if np.any(np.diff(cumulative) <= 0):
            raise ValueError(
                "Trailing-edge distance must increase; refine integration_points."
            )
        self._edge_prime = PchipInterpolator(grid, cumulative, extrapolate=False)
        if self.mode == "free":
            return
        requested = self.settings["reference_azimuth_deg"]
        hub_map, hub_control = mapping.section(0), self._control(0)
        self.reference = (
            float(
                _legacy_camber(
                    hub_map, hub_control, np.array([0.0, 1.0]), self.integration_points
                )[1][-1]
            )
            + trailing_tip_data(hub_map, hub_control)[1]
            if requested is None
            else float(np.deg2rad(requested))
        )

    def edge_prime(self, v):
        """Conformal meridional trailing-edge distance from the hub."""
        return self._edge_prime(v)

    def target(self, v):
        if self.mode == "free":
            raise ValueError("Free rake has no prescribed trailing-edge azimuth.")
        return self.reference + self.tangent * self.edge_prime(v)

    def diagnostics(self, sections):
        v = np.array([s.v for s in sections])
        theta = np.array([s.theta[-1] for s in sections])
        measured = np.rad2deg(np.arctan(np.diff(theta) / np.diff(self.edge_prime(v))))
        controlled = self.mode != "free"
        return {
            "mode": self.mode,
            "angle_convention": "from hub-to-shroud meridional TE tangent toward +theta",
            "target_angle_deg": self.settings["angle_deg"] if controlled else None,
            "reference_azimuth_deg": (
                float(np.rad2deg(self.reference)) if controlled else None
            ),
            "measured_angle_deg_by_interval": measured.tolist(),
            "max_abs_rake_error_deg": (
                float(np.max(np.abs(measured - self.settings["angle_deg"])))
                if controlled
                else None
            ),
            "maximum_te_azimuth_error_deg": (
                float(np.max(np.abs(np.rad2deg(theta - self.target(v)))))
                if controlled
                else None
            ),
            "feasible_reference_interval_deg": self.feasible_interval,
            "feasibility_span_points": self.feasibility_span_points,
            "measurement": "secant angle in developed meridional-TE conformal coordinate; local differential definition in theory",
        }


def section_camber(
    section_map, control, u, integration_points, *, rake=None, _prepared=None
):
    """Evaluate the selected law and stacking, with the same per-span target."""
    if _prepared is not None:
        return _prepared(u)
    beta, theta = _legacy_camber(section_map, control, u, integration_points)
    family = family_of(control["camberline"])
    details = {
        "law": "legacy_turning" if family == "turning" else family,
        "inactive_camberline_controls": (
            []
            if family == "turning"
            else ["turning_location", "turning_concentration", "interpolation"]
        ),
    }
    tip_shift = (
        trailing_tip_data(section_map, control)[1]
        if _has_circular_cap(control["thickness"])
        else 0.0
    )
    nominal_end = float(theta[-1])
    if rake is not None and rake.mode == "trailing_edge":
        if np.asarray(u).ravel()[-1] != 1.0:
            nominal_end = float(
                _legacy_camber(
                    section_map, control, np.array([1.0]), integration_points
                )[1][0]
            )
        shift = rake.target(control["v"]) - tip_shift - nominal_end
        theta = theta + shift
        nominal_end += shift
    details.update(
        mode=rake.mode if rake is not None else "free",
        target_te_azimuth_deg=(
            float(np.rad2deg(rake.target(control["v"])))
            if rake is not None and rake.mode != "free"
            else None
        ),
        actual_le_azimuth_deg=float(np.rad2deg(theta[0])),
        actual_te_azimuth_deg=float(np.rad2deg(nominal_end + tip_shift)),
        body_trailing_azimuth_deg=float(np.rad2deg(nominal_end)),
        rounded_cap_azimuth_increment_deg=float(np.rad2deg(tip_shift)),
        interior_law=details["law"],
    )
    return beta, theta, details
