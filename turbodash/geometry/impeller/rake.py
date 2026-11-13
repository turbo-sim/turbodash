"""Explicit trailing-edge rake and independent leading-edge constraints.

Positive rake moves toward +theta while following the meridional trailing
edge from hub to shroud. At a radial outlet this is opposite to increasing z
for the standard channel orientation. Rake is independent of blade backsweep.
"""

import numpy as np
from scipy.integrate import cumulative_simpson
from scipy.interpolate import PchipInterpolator

from .angles import family_of, integrated_tangent, metal_angle


def _legacy_camber(section_map, control, u, integration_points):
    parameters = control["camberline"]
    beta = metal_angle(u, parameters)
    if family_of(parameters) == "turning":
        grid = np.linspace(0, 1, integration_points)
        integral = cumulative_simpson(np.tan(metal_angle(grid, parameters)), x=grid, initial=0.0)
        values = PchipInterpolator(grid, integral)(u)
    else:
        values = integrated_tangent(u, parameters, integration_points)
    theta = np.deg2rad(control["stacking_offset_deg"]) + section_map.prime_length * values
    return beta, theta


class RakeControl:
    """One prepared trailing-edge target, independent of display sampling.

    For E(v)=P(1,v), Q(v)=integral_0^v |E_v|/r dv, prescribed rake gamma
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
            raise ValueError("Rake control supports only free and trailing_edge modes; preserve_le has been removed.")
        self.integration_points = config["numerics"]["integration_points"]
        self._control = interpolate_section
        self.reference = None
        self.feasible_interval = None
        self.feasibility_span_points = 0
        self.tangent = float(np.tan(np.deg2rad(self.settings["angle_deg"])))
        grid = np.linspace(0, 1, self.integration_points)
        edge = mapping.point(1, grid)
        speed = np.linalg.norm(mapping.derivatives(1, grid)[1], axis=-1)
        if np.any(~np.isfinite(speed)) or np.any(speed <= 0):
            raise ValueError("Rake requires a regular meridional trailing edge.")
        cumulative = cumulative_simpson(speed / edge[:, 1], x=grid, initial=0.0)
        if np.any(np.diff(cumulative) <= 0):
            raise ValueError("Trailing-edge distance must increase; refine integration_points.")
        self._edge_prime = PchipInterpolator(grid, cumulative, extrapolate=False)
        if self.mode == "free":
            return
        requested = self.settings["reference_azimuth_deg"]
        self.reference = (float(_legacy_camber(mapping.section(0), self._control(0),
                                               np.array([0.0, 1.0]), self.integration_points)[1][-1])
                          if requested is None else float(np.deg2rad(requested)))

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
            "reference_azimuth_deg": float(np.rad2deg(self.reference)) if controlled else None,
            "measured_angle_deg_by_interval": measured.tolist(),
            "max_abs_rake_error_deg": float(np.max(np.abs(measured - self.settings["angle_deg"]))) if controlled else None,
            "maximum_te_azimuth_error_deg": float(np.max(np.abs(np.rad2deg(theta - self.target(v))))) if controlled else None,
            "feasible_reference_interval_deg": self.feasible_interval,
            "feasibility_span_points": self.feasibility_span_points,
            "measurement": "secant angle in developed meridional-TE conformal coordinate; local differential definition in theory",
        }


def section_camber(section_map, control, u, integration_points, *, rake=None):
    """Evaluate the selected law and stacking, with the same per-span target."""
    beta, theta = _legacy_camber(section_map, control, u, integration_points)
    family = family_of(control["camberline"])
    details = {"law": "legacy_turning" if family == "turning" else family,
               "inactive_camberline_controls": [] if family == "turning" else ["turning_location", "turning_concentration", "interpolation"]}
    if rake is not None and rake.mode == "trailing_edge":
        theta = theta + rake.target(control["v"]) - theta[-1]
    details.update(
        mode=rake.mode if rake is not None else "free",
        target_te_azimuth_deg=(float(np.rad2deg(rake.target(control["v"]))) if rake is not None and rake.mode != "free" else None),
        actual_le_azimuth_deg=float(np.rad2deg(theta[0])),
        actual_te_azimuth_deg=float(np.rad2deg(theta[-1])),
        interior_law=details["law"],
    )
    return beta, theta, details
