"""Hub/shroud channel mapping and geometric diagnostics."""

from dataclasses import dataclass

import numpy as np

from .curves import CubicWallCurve, EllipseWallCurve, QuinticWallCurve, WallCurve
from .editing import apply_displacements, normalize_displacements
from .parameters import MeanlineDimensions, WallShape, unit_interval


def _det(a, b):
    return a[..., 0] * b[..., 1] - a[..., 1] * b[..., 0]


@dataclass(frozen=True)
class _PreparedStreamwiseGrid:
    """Wall snapshots for affine span evaluation on one common sample grid."""

    hub: np.ndarray
    shroud: np.ndarray
    hub_derivative: np.ndarray
    shroud_derivative: np.ndarray

    def __post_init__(self):
        for array in (
            self.hub,
            self.shroud,
            self.hub_derivative,
            self.shroud_derivative,
        ):
            array.setflags(write=False)

    def __deepcopy__(self, memo):
        # A result may be edited by its caller. Keep cloned snapshots isolated
        # from a retained preparation template as well as nominally read-only.
        result = type(self)(
            self.hub.copy(),
            self.shroud.copy(),
            self.hub_derivative.copy(),
            self.shroud_derivative.copy(),
        )
        memo[id(self)] = result
        return result

    def evaluate(self, eta):
        """Return positions and streamwise tangents, preserving blend order."""
        eta = unit_interval(eta, "eta")
        if eta.ndim != 0:
            raise ValueError("Prepared grid eta must be a scalar.")
        return (
            self.hub + eta * (self.shroud - self.hub),
            (1 - eta) * self.hub_derivative + eta * self.shroud_derivative,
        )


class MeridionalChannel:
    """Linear span interpolation between independent, arclength-matched walls.

    ``s`` is fractional wall arclength and ``eta`` runs from hub (0) to shroud
    (1). These coordinates are geometric: they do not solve a streamline field.
    Construction accepts intersecting or folded walls. Optional diagnostics
    report the sampled geometry without imposing a feasibility criterion.
    """

    def __init__(
        self,
        dimensions,
        hub=WallShape(),
        shroud=WallShape(),
        *,
        control_point_displacements=None,
        family="smooth_bezier",
    ):
        if not isinstance(dimensions, MeanlineDimensions):
            raise TypeError("dimensions must be MeanlineDimensions.")
        curve_types = {
            "ellipse": EllipseWallCurve,
            "cubic_bezier": CubicWallCurve,
            "quintic_bezier": QuinticWallCurve,
            "smooth_bezier": WallCurve,
        }
        if not isinstance(family, str) or family not in curve_types:
            raise ValueError(
                "Select ellipse, cubic_bezier, quintic_bezier, or smooth_bezier."
            )
        curve_type = curve_types[family]
        self.family = family
        self.dimensions = dimensions
        self.hub_shape, self.shroud_shape = hub, shroud
        self.control_point_displacements = normalize_displacements(
            control_point_displacements
        )
        inlet, outlet = dimensions.inlet_points, dimensions.outlet_points
        self.hub = curve_type(
            inlet[0],
            outlet[0],
            hub,
            inlet_angle_deg=dimensions.inlet_flow_angle_deg,
            outlet_angle_deg=dimensions.outlet_flow_angle_deg,
        )
        self.shroud = curve_type(
            inlet[1],
            outlet[1],
            shroud,
            inlet_angle_deg=dimensions.inlet_flow_angle_deg,
            outlet_angle_deg=dimensions.outlet_flow_angle_deg,
        )
        if family == "smooth_bezier":
            self.hub = apply_displacements(
                self.hub, self.control_point_displacements.get("hub")
            )
            self.shroud = apply_displacements(
                self.shroud, self.control_point_displacements.get("shroud")
            )

    def point(self, s, eta):
        s, eta = np.broadcast_arrays(unit_interval(s, "s"), unit_interval(eta, "eta"))
        return self._point_validated(s, eta)

    def _point_validated(self, s, eta):
        """Evaluate broadcast, range-checked coordinate arrays."""
        hub, shroud = self.hub._point_at_validated(s), self.shroud._point_at_validated(
            s
        )
        return hub + eta[..., None] * (shroud - hub)

    def prepare_streamwise_grid(self, s):
        """Evaluate each wall once for repeated fixed-span table construction.

        The returned snapshot stores only this channel's positions and
        streamwise tangents on the supplied grid. Rebuild it after changing
        either wall. Span derivatives are deliberately not evaluated here.
        """
        s = unit_interval(s, "s")
        if s.ndim != 1 or s.size == 0:
            raise ValueError(
                "Prepared streamwise grid must be a nonempty one-dimensional array."
            )
        return _PreparedStreamwiseGrid(
            self.hub._point_at_validated(s).copy(),
            self.shroud._point_at_validated(s).copy(),
            self.hub._derivative_at_validated(s).copy(),
            self.shroud._derivative_at_validated(s).copy(),
        )

    def derivatives(self, s, eta):
        """Return partial derivatives with respect to (s, eta)."""
        s, eta = np.broadcast_arrays(unit_interval(s, "s"), unit_interval(eta, "eta"))
        return self._derivatives_validated(s, eta)

    def _streamwise_derivative_validated(self, s, eta):
        hub_derivative, shroud_derivative = self.hub._derivative_at_validated(
            s
        ), self.shroud._derivative_at_validated(s)
        return (1 - eta[..., None]) * hub_derivative + eta[
            ..., None
        ] * shroud_derivative

    def _derivatives_validated(self, s, eta):
        return (
            self._streamwise_derivative_validated(s, eta),
            self.shroud._point_at_validated(s) - self.hub._point_at_validated(s),
        )

    def jacobian(self, s, eta):
        """Signed determinant; positive means a locally unfolded channel map."""
        ds, deta = self.derivatives(s, eta)
        return _det(ds, deta)

    def diagnostics(self, n=201):
        """Return sampled geometry; cut area is not a blade throat area.

        ``area`` is the exact area of each revolved straight station connector.
        ``projected_area`` projects onto the local midpoint tangent, which is
        only a geometric direction estimate. No blockage or CFD is represented.
        """
        if not isinstance(n, (int, np.integer)) or n < 3:
            raise ValueError("n must be an integer >= 3.")
        s = np.linspace(0.0, 1.0, n)
        hub, shroud = self.hub.point_at(s), self.shroud.point_at(s)
        gap_vector = shroud - hub
        gap = np.linalg.norm(gap_vector, axis=-1)
        ds, _ = self.derivatives(s, 0.5)
        tangent = ds / np.linalg.norm(ds, axis=-1)[..., None]
        radius_sum = hub[:, 1] + shroud[:, 1]
        return {
            "s": s,
            "hub": hub,
            "shroud": shroud,
            "midline": 0.5 * (hub + shroud),
            "gap": gap,
            "area": np.pi * radius_sum * gap,
            "projected_area": np.pi * radius_sum * _det(tangent, gap_vector),
            "hub_curvature": self.hub.curvature(s),
            "shroud_curvature": self.shroud.curvature(s),
            "jacobian_hub": self.jacobian(s, 0),
            "jacobian_shroud": self.jacobian(s, 1),
        }
