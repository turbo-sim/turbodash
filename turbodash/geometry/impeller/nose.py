"""Explicit quintic nose and curvature-matched upstream hub continuation.

Lengths are metres and signed curvature uses the (z,r) orientation. All control
points are derived from two nose inputs: axial length and physical tip radius.
"""

from math import comb

import numpy as np

_LEGACY_FACTOR = 4 * (np.sqrt(2) - 1) / 3


def _length(value, name, *, zero=False):
    if isinstance(value, (bool, np.bool_)) or not np.isscalar(value):
        raise ValueError(
            f"{name} must be a finite {'nonnegative' if zero else 'positive'} length."
        )
    value = float(value)
    if not np.isfinite(value) or (value < 0 if zero else value <= 0):
        raise ValueError(
            f"{name} must be a finite {'nonnegative' if zero else 'positive'} length."
        )
    return value


def _point(value, name):
    value = np.asarray(value, dtype=float)
    if value.shape != (2,) or not np.isfinite(value).all():
        raise ValueError(f"{name} must be a finite (z,r) pair.")
    return value


def _unit(value):
    tangent = _point(value, "Nose join tangent")
    speed = float(np.linalg.norm(tangent))
    if speed == 0:
        raise ValueError("Nose join tangent must be nonzero.")
    return tangent / speed


def bezier_points(controls, u, order=0):
    """Evaluate a Bezier curve or its analytical derivative in its parameter."""
    controls = np.asarray(controls, dtype=float)
    degree = len(controls) - 1
    if order not in (0, 1, 2):
        raise ValueError("Derivative order must be 0, 1 or 2.")
    for _ in range(order):
        controls = degree * np.diff(controls, axis=0)
        degree -= 1
    u = np.asarray(u, dtype=float)
    basis = np.stack(
        [comb(degree, i) * u**i * (1 - u) ** (degree - i) for i in range(degree + 1)],
        axis=-1,
    )
    return basis @ controls


def default_nose_tip_radius(join, length):
    """Retain the previous cubic cap's local tip radius as the automatic seed."""
    radius = _length(_point(join, "Nose join")[1], "Nose join radius")
    length = _length(length, "nose_length_m", zero=True)
    if length == 0:
        return radius
    return float(
        3 * _LEGACY_FACTOR**2 * radius**2 / (2 * (1 - _LEGACY_FACTOR) * length)
    )


def nose_profile(join, tangent, curvature, length, tip_radius=None, samples=81):
    """Return exact quintic nose samples, six coefficients, and join metadata.

    The tip has radial tangent and signed curvature -1/tip_radius. At the hub,
    position, tangent and signed curvature match exactly. Endpoint tangential
    accelerations vanish. Parameter speeds are deterministic geometric scales:
    v0=(5/4)*sqrt(L*rho), with no upper bound on the radial tip handle,
    v1=1.5/sqrt((Tz/L)^2+(Tr/R)^2).
    """
    join = _point(join, "Nose join")
    radius = _length(join[1], "Nose join radius")
    tangent = _unit(tangent)
    curvature = float(curvature)
    if not np.isfinite(curvature):
        raise ValueError("Nose join curvature must be finite.")
    length = _length(length, "nose_length_m", zero=True)
    tip_radius = (
        default_nose_tip_radius(join, length)
        if tip_radius is None
        else _length(tip_radius, "nose_tip_radius_m")
    )
    if (
        isinstance(samples, (bool, np.bool_))
        or not isinstance(samples, (int, np.integer))
        or samples < 5
    ):
        raise ValueError("nose_samples must be an integer >= 5.")
    tip = np.array([join[0] - length, 0.0])
    metadata = {
        "nose_kind": "quintic_g2",
        "nose_tip_radius_m": float(tip_radius),
        "nose_join_point_zr_m": join.tolist(),
        "nose_join_tangent": tangent.tolist(),
        "nose_join_curvature_per_m": curvature,
        "nose_tip_signed_curvature_per_m": -1 / float(tip_radius),
    }
    if length == 0:
        metadata.update(
            nose_parameter_speeds_m=[0.0, 0.0], nose_control_points_zr_m=None
        )
        return np.array([tip, join]), None, metadata
    speed0 = 1.25 * np.sqrt(length) * np.sqrt(tip_radius)
    speed1 = 1.5 / np.hypot(tangent[0] / length, tangent[1] / radius)
    tip_tangent = np.array([0.0, 1.0])
    tip_normal = np.array([-1.0, 0.0])
    join_normal = np.array([-tangent[1], tangent[0]])
    controls = np.empty((6, 2))
    controls[0], controls[5] = tip, join
    controls[1] = tip + speed0 / 5 * tip_tangent
    controls[2] = 2 * controls[1] - tip - speed0**2 / (20 * tip_radius) * tip_normal
    controls[4] = join - speed1 / 5 * tangent
    controls[3] = 2 * controls[4] - join + curvature * speed1**2 / 20 * join_normal
    points = bezier_points(controls, np.linspace(0, 1, samples))
    points[0], points[-1] = tip, join
    metadata.update(
        nose_parameter_speeds_m=[float(speed0), float(speed1)],
        nose_control_points_zr_m=controls.tolist(),
    )
    return points, controls, metadata


def nose_tip_radius_from_handle(join, length, position):
    """Invert the first coefficient's radial distance into the physical radius."""
    join = _point(join, "Nose join")
    _length(join[1], "Nose join radius")
    length = _length(length, "nose_length_m")
    position = _point(position, "Nose radius handle")
    distance = _length(position[1], "Nose radius handle distance")
    return 16 * distance * (distance / length)


def hub_continuation(start, end, tangent, curvature, samples=41):
    """Replace an upstream straight segment with a G2 quintic continuation.

    Positions and tangent lines remain unchanged. Curvature is zero at start
    and equals the actual hub curvature at end; no independent shape input is
    added. The construction is exactly the original line when curvature is zero.
    """
    start, end = _point(start, "Hub continuation start"), _point(
        end, "Hub continuation end"
    )
    tangent = _unit(tangent)
    curvature = float(curvature)
    if not np.isfinite(curvature):
        raise ValueError("Hub continuation curvature must be finite.")
    distance = float(np.linalg.norm(end - start))
    controls = np.array(
        [
            start,
            start + distance / 5 * tangent,
            start + 2 * distance / 5 * tangent,
            end - 2 * distance / 5 * tangent,
            end - distance / 5 * tangent,
            end,
        ]
    )
    controls[3] += curvature * distance**2 / 20 * np.array([-tangent[1], tangent[0]])
    points = bezier_points(controls, np.linspace(0, 1, samples))
    points[0], points[-1] = start, end
    return points, controls
