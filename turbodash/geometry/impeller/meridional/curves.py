"""Smooth wall curves with internal control points derived from engineering inputs."""

from functools import lru_cache
from math import comb

import numpy as np
from scipy.integrate import cumulative_simpson
from scipy.interpolate import BSpline, PchipInterpolator

from .parameters import WallShape, unit_interval


@lru_cache(maxsize=32)
def _bernstein_constants(degree):
    """Small read-only integer arrays, independent of every geometry input."""
    powers = np.arange(degree + 1)
    coefficients = np.array([comb(degree, int(k)) for k in powers])
    complement = degree - powers
    for values in (powers, coefficients, complement):
        values.setflags(write=False)
    return powers, coefficients, complement


def _bezier(control, u):
    degree = len(control) - 1
    powers, coefficients, complement = (
        _bernstein_constants(degree) if degree < 32
        else _bernstein_constants.__wrapped__(degree)
    )
    basis = (
        coefficients
        * u[..., None] ** powers
        * (1 - u[..., None]) ** complement
    )
    return basis @ control


class WallCurve:
    """Quintic wall with zero endpoint curvature and optional smooth bow.

    Polynomial coordinate ``u`` and physical normalized arclength ``s`` are
    distinct. ``point_at`` inverts a 4097-point Simpson arclength table with a
    monotone cubic interpolator, built only when physical arclength is used.
    Polynomial previews need neither that table nor channel feasibility checks.
    No control-point coordinates are inputs.
    """

    family = "smooth_bezier"

    def __init__(
        self,
        start,
        end,
        shape=WallShape(),
        *,
        inlet_angle_deg=0.0,
        outlet_angle_deg=90.0,
    ):
        start, end = np.asarray(start, dtype=float), np.asarray(end, dtype=float)
        if (
            start.shape != (2,)
            or end.shape != (2,)
            or not np.all(np.isfinite([start, end]))
        ):
            raise ValueError("Wall endpoints must be finite (z, r) pairs.")
        if not isinstance(shape, WallShape):
            raise TypeError("shape must be a WallShape.")
        start_angle = (
            inlet_angle_deg if shape.inlet_angle_deg is None else shape.inlet_angle_deg
        )
        end_angle = (
            outlet_angle_deg
            if shape.outlet_angle_deg is None
            else shape.outlet_angle_deg
        )
        if not np.all(np.isfinite([start_angle, end_angle])):
            raise ValueError("Endpoint angles must be finite.")
        angles = np.radians([start_angle, end_angle])
        directions = np.column_stack((np.cos(angles), np.sin(angles)))
        chord = end - start
        self._chord_length = float(np.linalg.norm(chord))
        projections = directions @ chord
        reach0 = shape.inlet_tangent_fraction * projections[0] * directions[0]
        reach1 = shape.outlet_tangent_fraction * projections[1] * directions[1]
        # Explicit lengths are adjacent Cartesian control-point distances in
        # each family's exported polygon. The baseline quintic has half-reach
        # coefficients; its degree-six bow representation elevates them once.
        reach_scale = {"cubic_bezier": 1.0, "quintic_bezier": 2.0}.get(
            self.family, 12 / 5
        )
        if shape.inlet_tangent_length_m is not None:
            reach0 = reach_scale * shape.inlet_tangent_length_m * directions[0]
        if shape.outlet_tangent_length_m is not None:
            reach1 = reach_scale * shape.outlet_tangent_length_m * directions[1]
        self._control = np.array(
            [
                start,
                start + 0.5 * reach0,
                start + reach0,
                end - reach1,
                end - 0.5 * reach1,
                end,
            ]
        )
        self._bow_vector = shape.bow * np.array([-chord[1], chord[0]])
        self.shape = shape
        self.start, self.end = start.copy(), end.copy()
        self._arclength_ready = False

    @property
    def length(self):
        """Physical wall length, prepared on first physical-coordinate use."""
        self._ensure_arclength_map()
        return self._length

    def _ensure_arclength_map(self):
        if not self._arclength_ready:
            self._build_arclength_map()

    def _build_arclength_map(self):
        """Build the shared physical-coordinate map for either wall evaluator."""
        table_u = np.linspace(0.0, 1.0, 4097)
        speed = np.linalg.norm(self._derivative_validated(table_u), axis=-1)
        if not np.all(np.isfinite(speed)) or np.any(speed <= 0):
            raise ValueError(
                "Wall curve has a vanishing tangent; reduce bow or tangent reaches."
            )
        table_length = cumulative_simpson(speed, x=table_u, initial=0.0)
        length = float(table_length[-1])
        if not np.isfinite(length) or length <= 0:
            raise ValueError("Physical wall arclength must be finite and nonzero.")
        table_s = table_length / length
        if np.any(np.diff(table_s) <= 0):
            raise ValueError("Wall arclength map is not strictly increasing.")
        self._u_from_s = PchipInterpolator(table_s, table_u, extrapolate=False)
        self._s_from_u = PchipInterpolator(table_u, table_s, extrapolate=False)
        self._length = length
        self._arclength_ready = True

    def point(self, u):
        """Return points with trailing coordinate axis (z, r)."""
        return self._point_validated(unit_interval(u, "u"))

    def _point_validated(self, u):
        """Evaluate an already validated ndarray of polynomial coordinates."""
        envelope = 64 * u**3 * (1 - u) ** 3
        return _bezier(self._control, u) + envelope[..., None] * self._bow_vector

    def derivative(self, u, order=1):
        """Analytical derivative with respect to polynomial coordinate u."""
        return self._derivative_validated(unit_interval(u, "u"), order)

    def _derivative_validated(self, u, order=1):
        """Differentiate an already validated polynomial-coordinate array."""
        if order == 1:
            control = 5 * np.diff(self._control, axis=0)
            envelope = 192 * u**2 * (1 - u) ** 2 * (1 - 2 * u)
        elif order == 2:
            control = 20 * np.diff(self._control, n=2, axis=0)
            envelope = 384 * u * (1 - u) * (1 - 5 * u + 5 * u**2)
        else:
            raise ValueError("Derivative order must be 1 or 2.")
        return _bezier(control, u) + envelope[..., None] * self._bow_vector

    def normalized_arclength(self, u):
        # Clip only internal interpolation roundoff, never user coordinates.
        u = unit_interval(u, "u")
        self._ensure_arclength_map()
        return np.clip(self._s_from_u(u), 0.0, 1.0)

    def polynomial_coordinate(self, s):
        return self._polynomial_coordinate_validated(unit_interval(s, "s"))

    def _polynomial_coordinate_validated(self, s):
        self._ensure_arclength_map()
        return np.clip(self._u_from_s(s), 0.0, 1.0)

    def as_bspline(self):
        """Export an exact clamped degree-six B-spline in polynomial u.

        The quintic is degree elevated once and the bow is added to its middle
        Bernstein coefficient. Control points are an export implementation
        detail; engineering parameters remain the public geometry inputs.
        """
        control = np.empty((7, 2))
        control[0], control[-1] = self._control[0], self._control[-1]
        for i in range(1, 6):
            fraction = i / 6
            control[i] = (
                fraction * self._control[i - 1] + (1 - fraction) * self._control[i]
            )
        control[3] += 3.2 * self._bow_vector
        return BSpline(np.r_[np.zeros(7), np.ones(7)], control, 6, extrapolate=False)

    def as_nurbs(self):
        """Return exact rational-spline data in geometry length units."""
        spline = self.as_bspline()
        return {
            "control_points": spline.c.copy(),
            "weights": np.ones(len(spline.c)),
            "degree": spline.k,
            "knots": spline.t.copy(),
        }

    def point_at(self, s):
        """Evaluate using normalized physical wall arclength."""
        return self._point_at_validated(unit_interval(s, "s"))

    def _point_at_validated(self, s):
        return self._point_validated(self._polynomial_coordinate_validated(s))

    def derivative_at(self, s, order=1):
        """Derivative with respect to normalized physical wall arclength."""
        return self._derivative_at_validated(unit_interval(s, "s"), order)

    def _derivative_at_validated(self, s, order=1):
        u = self._polynomial_coordinate_validated(s)
        first = self._derivative_validated(u)
        speed = np.linalg.norm(first, axis=-1)
        if order == 1:
            return first * (self.length / speed)[..., None]
        if order == 2:
            second = self._derivative_validated(u, order=2)
            tangential = np.sum(first * second, axis=-1) / speed**2
            return (second - first * tangential[..., None]) * (
                self.length**2 / speed**2
            )[..., None]
        raise ValueError("Derivative order must be 1 or 2.")

    def curvature(self, s):
        """Signed curvature (positive for turning from +z towards +r)."""
        u = self._polynomial_coordinate_validated(unit_interval(s, "s"))
        first, second = self._derivative_validated(u), self._derivative_validated(
            u, order=2
        )
        return (
            first[..., 0] * second[..., 1] - first[..., 1] * second[..., 0]
        ) / np.linalg.norm(first, axis=-1) ** 3


class QuinticWallCurve(WallCurve):
    """Six-point Bezier wall with zero endpoint second derivatives.

    Tangent lengths are the actual endpoint-to-adjacent-control distances.
    Stored bow values are inactive; all six coefficients follow from endpoint
    positions, angles, lengths, and the zero-curvature boundary conditions.
    """

    family = "quintic_bezier"

    def __init__(self, start, end, shape=WallShape(), **kwargs):
        super().__init__(start, end, shape, **kwargs)
        self._bow_vector = np.zeros(2)

    def as_bspline(self):
        return BSpline(
            np.r_[np.zeros(6), np.ones(6)],
            self._control.copy(),
            5,
            extrapolate=False,
        )


class CubicWallCurve(WallCurve):
    """Four-point Bezier wall with independent tangent slopes and proportions.

    Stored bow values are inactive in this family. Explicit lengths are the
    endpoint-to-adjacent-control-point Cartesian distances. Historical files
    without lengths retain their projected-chord proportion definition.
    """

    family = "cubic_bezier"

    def __init__(self, start, end, shape=WallShape(), **kwargs):
        super().__init__(start, end, shape, **kwargs)
        self._control = np.array(
            [self.start, self._control[2], self._control[3], self.end]
        )
        self._bow_vector = np.zeros(2)

    def _point_validated(self, u):
        return _bezier(self._control, u)

    def _derivative_validated(self, u, order=1):
        if order == 1:
            control = 3 * np.diff(self._control, axis=0)
        elif order == 2:
            control = 6 * np.diff(self._control, n=2, axis=0)
        else:
            raise ValueError("Derivative order must be 1 or 2.")
        return _bezier(control, u)

    def as_bspline(self):
        return BSpline(
            np.r_[np.zeros(4), np.ones(4)],
            self._control.copy(),
            3,
            extrapolate=False,
        )


class EllipseWallCurve(WallCurve):
    """Exact quarter ellipse derived only from endpoints and station directions.

    Its two conjugate radius vectors follow the inherited station tangents.
    Parallel station tangent lines do not determine that construction; their
    deterministic fallback is the axis-aligned quarter ellipse through the
    same endpoints. A circle results when the orthogonal radius vectors have
    equal lengths. Shape-angle, reach, bow, and free-point inputs are inactive.
    """

    family = "ellipse"

    def __init__(
        self,
        start,
        end,
        shape=WallShape(),
        *,
        inlet_angle_deg=0.0,
        outlet_angle_deg=90.0,
    ):
        if not isinstance(shape, WallShape):
            raise TypeError("shape must be a WallShape.")
        super().__init__(
            start,
            end,
            WallShape(),
            inlet_angle_deg=inlet_angle_deg,
            outlet_angle_deg=outlet_angle_deg,
        )
        self.shape = shape
        angles = np.radians([inlet_angle_deg, outlet_angle_deg])
        directions = np.column_stack((np.cos(angles), np.sin(angles)))
        chord = self.end - self.start
        self.tangent_fallback = abs(np.linalg.det(directions)) < 1e-10
        if self.tangent_fallback:
            self._axis0 = np.array([chord[0], 0.0])
            self._axis1 = np.array([0.0, chord[1]])
        else:
            reaches = np.linalg.solve(directions.T, chord)
            self._axis0 = reaches[0] * directions[0]
            self._axis1 = reaches[1] * directions[1]

    def _point_validated(self, u):
        angle = 0.5 * np.pi * u
        point = (
            self.start
            + np.sin(angle)[..., None] * self._axis0
            + (1 - np.cos(angle))[..., None] * self._axis1
        )
        point = np.where((u == 0)[..., None], self.start, point)
        return np.where((u == 1)[..., None], self.end, point)

    def _derivative_validated(self, u, order=1):
        angle = 0.5 * np.pi * u
        if order == 1:
            return (
                0.5
                * np.pi
                * (
                    np.cos(angle)[..., None] * self._axis0
                    + np.sin(angle)[..., None] * self._axis1
                )
            )
        if order == 2:
            return (0.5 * np.pi) ** 2 * (
                -np.sin(angle)[..., None] * self._axis0
                + np.cos(angle)[..., None] * self._axis1
            )
        raise ValueError("Derivative order must be 1 or 2.")

    def as_bspline(self):
        raise TypeError("An exact ellipse requires rational weights; use as_nurbs().")

    def as_nurbs(self):
        return {
            "control_points": np.array(
                [self.start, self.start + self._axis0, self.end]
            ),
            "weights": np.array([1.0, np.sqrt(0.5), 1.0]),
            "degree": 2,
            "knots": np.r_[np.zeros(3), np.ones(3)],
        }


class SplineWallCurve(WallCurve):
    """Exact edited wall using the existing arclength and diagnostic machinery.

    The engineering baseline remains available so total displacements can be
    replaced without accumulating previous edits. Endpoint position and tangent
    constraints are enforced by the displacement adapter before construction.
    """

    def __init__(self, baseline, spline):
        self.baseline = baseline
        self._spline = BSpline(
            spline.t.copy(), spline.c.copy(), spline.k, extrapolate=False
        )
        self._spline_derivatives = {
            order: self._spline.derivative(order) for order in (1, 2)
        }
        self.shape = baseline.shape
        self.start, self.end = baseline.start.copy(), baseline.end.copy()
        self._chord_length = baseline._chord_length
        self._arclength_ready = False

    def _point_validated(self, u):
        return self._spline(u)

    def _derivative_validated(self, u, order=1):
        if order not in (1, 2):
            raise ValueError("Derivative order must be 1 or 2.")
        return self._spline_derivatives[order](u)

    def as_bspline(self):
        return BSpline(
            self._spline.t.copy(),
            self._spline.c.copy(),
            self._spline.k,
            extrapolate=False,
        )
