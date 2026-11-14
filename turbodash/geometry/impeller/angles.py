"""Metal-angle laws in normalized conformal distance.

The established turning law is unchanged. Five-point Bezier control locations
are unrestricted. If the horizontal curve folds, the first forward branch
defines the single-valued angle distribution. All evaluation stays in Python.
"""

from functools import lru_cache
from copy import deepcopy
from math import comb
from numbers import Integral, Real

import numpy as np

from ..blade_parametrization.geometry import turning_angle
from ..blade_parametrization.parameters import DEFAULTS, _validate_value

FAMILIES = ("turning", "quartic_bezier")
SELECTABLE_FAMILIES = FAMILIES
CUBIC_FIELDS = (
    "inlet_slope_deg",
    "outlet_slope_deg",
    "inlet_tangent_fraction",
    "outlet_tangent_fraction",
)
QUARTIC_FIELDS = tuple(
    field
    for i in range(1, 4)
    for field in (f"control_{i}_location", f"control_{i}_angle_deg")
)
EXTRA_FIELDS = ("family",) + CUBIC_FIELDS + QUARTIC_FIELDS
CAMBER_FIELDS = set(DEFAULTS["camberline"]) | set(EXTRA_FIELDS)


def family_of(camber):
    """Return the selected family, retaining the historical omitted default."""
    return "blended" if "_blend" in camber else camber.get("family", "turning")


def resolved_camber(camber):
    """Return complete display/interpolation values without mutating inputs."""
    if camber.get("family") == "cubic_bezier":
        return resolved_camber(elevate_cubic_camber(camber))
    result = dict(DEFAULTS["camberline"]) | dict(camber)
    incoming, outgoing = (
        result["inlet_metal_angle_deg"],
        result["outlet_metal_angle_deg"],
    )
    defaults = dict(
        control_1_location=0.25,
        control_1_angle_deg=incoming,
        control_2_location=0.5,
        control_2_angle_deg=0.5 * (incoming + outgoing),
        control_3_location=0.75,
        control_3_angle_deg=outgoing,
        family="turning",
    )
    return defaults | result


def _number(value, name):
    if (
        isinstance(value, (bool, np.bool_))
        or not isinstance(value, Real)
        or not np.isfinite(value)
    ):
        raise ValueError(f"camberline.{name} must be a finite real number.")
    return 0.0 if value == 0 else float(value)


def normalize_camber(camber):
    """Validate one law, materializing only the selected family's defaults.

    Legacy data gains no family marker or inactive Bezier values, preserving
    configuration identity. Supplied inactive settings remain available when
    switching families again.
    """
    unknown = set(camber) - CAMBER_FIELDS
    if unknown:
        raise ValueError(f"Unknown camberline fields: {sorted(unknown)}.")
    if camber.get("family") == "cubic_bezier":
        return elevate_cubic_camber(camber)
    result = dict(DEFAULTS["camberline"]) | {
        key: value for key, value in camber.items() if key not in CUBIC_FIELDS
    }
    family = family_of(result)
    if not isinstance(family, str) or family not in FAMILIES:
        raise ValueError("camberline.family must be turning or quartic_bezier.")
    for name in DEFAULTS["camberline"]:
        result[name] = _validate_value("camberline." + name, result[name])
    resolved = resolved_camber(result)
    active = QUARTIC_FIELDS if family == "quartic_bezier" else ()
    for name in active:
        result.setdefault(name, resolved[name])
    for name in QUARTIC_FIELDS:
        if name in result:
            result[name] = _number(result[name], name)
    return result


def elevate_cubic_camber(camber):
    """Convert a legacy four-point law to five coefficients without reshaping.

    Degree elevation changes the representation, including its independent
    horizontal coefficients, but preserves the complete parametric curve.
    """
    if family_of(camber) != "cubic_bezier":
        return deepcopy(camber)
    p = dict(DEFAULTS["camberline"]) | dict(camber)
    incoming = _number(p["inlet_metal_angle_deg"], "inlet_metal_angle_deg")
    outgoing = _number(p["outlet_metal_angle_deg"], "outlet_metal_angle_deg")
    f0 = _number(p.get("inlet_tangent_fraction", 1 / 3), "inlet_tangent_fraction")
    f1 = _number(p.get("outlet_tangent_fraction", 1 / 3), "outlet_tangent_fraction")
    slope0 = _number(p.get("inlet_slope_deg", 0.0), "inlet_slope_deg")
    slope1 = _number(p.get("outlet_slope_deg", 0.0), "outlet_slope_deg")
    source = np.array(
        [
            [0.0, incoming],
            [f0, incoming + f0 * slope0],
            [1 - f1, outgoing - f1 * slope1],
            [1.0, outgoing],
        ]
    )
    elevated = np.vstack(
        (
            source[0],
            *(i / 4 * source[i - 1] + (1 - i / 4) * source[i] for i in range(1, 4)),
            source[-1],
        )
    )
    result = {key: value for key, value in camber.items() if key not in CUBIC_FIELDS}
    result["family"] = "quartic_bezier"
    for index in range(1, 4):
        result[f"control_{index}_location"] = float(elevated[index, 0])
        result[f"control_{index}_angle_deg"] = float(elevated[index, 1])
    return normalize_camber(result)


def migrate_legacy_config(config):
    """Return an independent app configuration using the two selectable laws.

    Only the two current laws are retained after canonicalization.
    """
    result = deepcopy(config)
    for section in result.get("sections", []):
        if family_of(section["camberline"]) == "cubic_bezier":
            section["camberline"] = elevate_cubic_camber(section["camberline"])
    return result


def control_points(camber):
    """Return actual (xi, beta-degrees) coefficients; turning has no polygon."""
    p = resolved_camber(camber)
    family = family_of(p)
    incoming, outgoing = p["inlet_metal_angle_deg"], p["outlet_metal_angle_deg"]
    if family in ("turning", "blended"):
        return np.empty((0, 2), dtype=float)
    if family == "quartic_bezier":
        return np.array(
            [
                [0.0, incoming],
                *[
                    [p[f"control_{i}_location"], p[f"control_{i}_angle_deg"]]
                    for i in range(1, 4)
                ],
                [1.0, outgoing],
            ],
            dtype=float,
        )
    raise ValueError("Select turning or quartic_bezier angle parametrization.")


def _bezier(points, t):
    t = np.asarray(t, dtype=float)
    degree = len(points) - 1
    basis = np.stack(
        [comb(degree, i) * t**i * (1 - t) ** (degree - i) for i in range(degree + 1)],
        axis=-1,
    )
    return basis @ points


@lru_cache(maxsize=512)
def _prepared(points):
    result = np.asarray(points, dtype=float).reshape(-1, 2)
    if not np.isfinite(result).all():
        raise ValueError("Bezier angle controls must remain finite.")
    result.setflags(write=False)
    return result


@lru_cache(maxsize=512)
def _horizontal_segments(points):
    """Split X(t) into its actual monotone pieces, without restricting points."""
    points = _prepared(points)
    x = points[:, 0] / max(1.0, float(np.max(np.abs(points[:, 0]))))
    degree = len(x) - 1
    power = np.array(
        [
            comb(degree, k)
            * sum(comb(k, i) * (-1) ** (k - i) * x[i] for i in range(k + 1))
            for k in range(degree + 1)
        ]
    )
    roots = np.polynomial.polynomial.polyroots(np.arange(1, degree + 1) * power[1:])
    critical = sorted(
        float(root.real)
        for root in roots
        if abs(root.imag) <= 1e-10 and 0 < root.real < 1
    )
    knots = np.unique(np.r_[0.0, critical, 1.0])
    values = _bezier(points[:, 0], knots)
    return tuple(
        (float(a), float(b), float(xa), float(xb))
        for a, b, xa, xb in zip(knots[:-1], knots[1:], values[:-1], values[1:])
    )


def _inverse_segment(target, points, segment):
    """Invert one monotone piece with bracketed Newton iteration."""
    start, end, x0, x1 = segment
    target = np.asarray(target, dtype=float)
    lower, upper = np.full_like(target, start), np.full_like(target, end)
    direction = 1 if x1 > x0 else -1
    t = start + np.clip((target - x0) / (x1 - x0), 0, 1) * (end - start)
    derivative = (len(points) - 1) * np.diff(points[:, 0])
    for _ in range(60):
        residual = _bezier(points[:, 0], t) - target
        done = np.abs(residual) <= 4 * np.finfo(float).eps
        if np.all(done):
            break
        lower = np.where(residual * direction < 0, t, lower)
        upper = np.where(residual * direction > 0, t, upper)
        speed = _bezier(derivative, t)
        with np.errstate(divide="ignore", invalid="ignore"):
            candidate = t - residual / speed
        inside = np.isfinite(candidate) & (candidate > lower) & (candidate < upper)
        t = np.where(done, t, np.where(inside, candidate, 0.5 * (lower + upper)))
    return np.where(target == x0, start, np.where(target == x1, end, t))


def _first_parameter(target, points):
    """Use the first curve passage through each horizontal coordinate."""
    flat = np.asarray(target, dtype=float).ravel()
    result = np.full(flat.shape, np.nan)
    for segment in _horizontal_segments(tuple(points.ravel())):
        _, _, x0, x1 = segment
        if x0 == x1:
            continue
        mask = np.isnan(result) & (flat >= min(x0, x1)) & (flat <= max(x0, x1))
        if np.any(mask):
            result[mask] = _inverse_segment(flat[mask], points, segment)
    # The fixed endpoint values remain authoritative even when another branch
    # crosses x=0 or x=1 first. Endpoint angles carry no horizontal freedom.
    result[flat == 0], result[flat == 1] = 0.0, 1.0
    if not np.isfinite(result).all():
        raise ValueError("Bezier horizontal inversion exceeds numerical resolution.")
    return result.reshape(np.shape(target))


def metal_angle(u, camber):
    """Evaluate beta in radians as a function of conformal fraction xi."""
    if family_of(camber) == "blended":
        x = np.asarray(u, dtype=float)
        angle = sum(
            item["weight"] * metal_angle(x, item["parameters"])
            for item in camber["_blend"]
        )
        return angle + np.deg2rad(camber.get("_inlet_angle_correction_deg", 0.0)) * (
            1 - x
        )
    if family_of(camber) == "turning":
        return turning_angle(u, camber)
    points = _prepared(tuple(control_points(camber).ravel()))
    target = np.clip(np.asarray(u, dtype=float), 0, 1)
    t = _first_parameter(target, points)
    angle = _bezier(points[:, 1], t)
    angle = np.where(
        target == 0, points[0, 1], np.where(target == 1, points[-1, 1], angle)
    )
    return np.deg2rad(angle)


def sampling_grid(camber, count=201):
    """Resolve both physical xi and Bezier parameter scales for display."""
    t = 0.5 * (1 - np.cos(np.linspace(0, np.pi, count)))
    if family_of(camber) == "blended":
        return np.unique(
            np.concatenate(
                [sampling_grid(item["parameters"], count) for item in camber["_blend"]]
            )
        )
    points = control_points(camber)
    if not len(points):
        from scipy.special import expit

        parameters = resolved_camber(camber)
        # Seed in transition fraction as well as physical xi. This remains
        # responsive for highly concentrated turning with a narrow xi scale.
        fraction = np.clip(t, 1e-12, 1 - 1e-12)
        location = parameters["turning_location"]
        concentration = parameters["turning_concentration"]
        log_odds = (np.log(fraction) - np.log1p(-fraction)) / concentration
        log_odds += np.log(location) - np.log1p(-location)
        return np.unique(np.r_[t, expit(log_odds), location])
    return np.unique(np.clip(np.r_[t, _bezier(points[:, 0], t), points[:, 0]], 0, 1))


@lru_cache(maxsize=128)
def _integral_table(points, count):
    from scipy.integrate import cumulative_simpson
    from scipy.interpolate import PchipInterpolator

    points = _prepared(points)
    segments = _horizontal_segments(tuple(points.ravel()))
    if any(segment[3] < segment[2] for segment in segments):
        return _folded_integral_table(points, segments, count)
    t = np.linspace(0, 1, count)
    xy = _bezier(points, t)
    dx = _bezier((len(points) - 1) * np.diff(points[:, 0]), t)
    integral = cumulative_simpson(np.tan(np.deg2rad(xy[:, 1])) * dx, x=t, initial=0.0)
    # Preserve the last cumulative value when floating-point x values coincide.
    xy[:, 0] = np.maximum.accumulate(np.clip(xy[:, 0], 0.0, 1.0))
    _, reverse = np.unique(xy[::-1, 0], return_index=True)
    keep = np.sort(len(t) - 1 - reverse)
    return PchipInterpolator(xy[keep, 0], integral[keep], extrapolate=False)


def _folded_integral_table(points, segments, count):
    """Integrate the same first-forward graph used by metal_angle and plots."""
    from scipy.integrate import cumulative_simpson
    from scipy.interpolate import PchipInterpolator

    breaks = np.unique(
        np.clip([value for part in segments for value in part[2:]], 0, 1)
    )
    coordinates, integrals, offset = [], [], 0.0
    for a, b in zip(breaks[:-1], breaks[1:]):
        middle = 0.5 * (a + b)
        segment = next(
            part for part in segments if min(part[2:]) <= middle <= max(part[2:])
        )
        ta, tb = _inverse_segment(np.array([a, b]), points, segment)
        t = np.linspace(ta, tb, max(17, int(np.ceil(count * (b - a)))))
        xy = _bezier(points, t)
        xy[0, 0], xy[-1, 0] = a, b
        dx = _bezier((len(points) - 1) * np.diff(points[:, 0]), t)
        integral = cumulative_simpson(
            np.tan(np.deg2rad(xy[:, 1])) * dx, x=t, initial=0.0
        )
        take = slice(None) if not coordinates else slice(1, None)
        coordinates.extend(xy[take, 0])
        integrals.extend((offset + integral)[take])
        offset += integral[-1]
    x, y = np.asarray(coordinates), np.asarray(integrals)
    x = np.maximum.accumulate(x)
    _, reverse = np.unique(x[::-1], return_index=True)
    keep = np.sort(len(x) - 1 - reverse)
    return PchipInterpolator(x[keep], y[keep], extrapolate=False)


def prepare_integrated_tangent(camber, count=2001):
    """Prepare the established non-turning integral for repeated queries.

    The change of variable dxi=X'(t)dt resolves narrow horizontal reaches
    without a dense sequence of inverse evaluations. The historical turning
    family intentionally retains its original integration path in rake.py.
    """
    if family_of(camber) == "blended":
        from scipy.integrate import cumulative_simpson
        from scipy.interpolate import PchipInterpolator

        grid = np.unique(
            np.r_[
                np.linspace(0, 1, int(count)),
                sampling_grid(camber, max(51, int(count) // 8)),
            ]
        )
        integral = cumulative_simpson(
            np.tan(metal_angle(grid, camber)), x=grid, initial=0.0
        )
        return PchipInterpolator(grid, integral)
    if family_of(camber) == "turning":
        raise ValueError(
            "The legacy turning integral is evaluated by the existing rake path."
        )
    if (
        isinstance(count, (bool, np.bool_))
        or not isinstance(count, Integral)
        or count < 3
    ):
        raise ValueError(
            "The angle integration grid requires an integer count of at least 3."
        )
    points = tuple(control_points(camber).ravel())
    return _integral_table(points, int(count))


def integrated_tangent(u, camber, count=2001):
    """Evaluate the unchanged integral of tan(beta) against conformal distance."""
    return prepare_integrated_tangent(camber, count)(u)
