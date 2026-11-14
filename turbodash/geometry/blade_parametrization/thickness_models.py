"""Reusable dimensional blade thickness laws for rotating and stationary vanes.

The independent coordinate is normalized conformal distance. A caller supplies
its physical length scale and, for a prescribed leading-edge radius, the local
physical camber metric ds/dxi. The laws do not depend on an impeller, diffuser,
GUI, or surface mapping. Full signed thickness is returned in metres.
"""

from numbers import Real

import numpy as np

from .geometry import denton_thickness
from .parameters import DEFAULTS
from .naca import modified_naca_coefficients, modified_naca_half_thickness

FAMILIES = ("naca", "denton")
EXTRA_FIELDS = (
    "family",
    "specification",
    "leading_edge_radius_m",
    "leading_edge_radius_ratio",
    "maximum_thickness_ratio",
    "leading_edge_thickness_ratio",
    "trailing_edge_thickness_ratio",
    "trailing_edge_wedge_angle_deg",
    "trailing_edge_shape",
)
DEFAULT_LEADING_EDGE_RADIUS_M = 0.0002

_LENGTH_KEYS = (
    "maximum_thickness",
    "leading_edge_thickness",
    "trailing_edge_thickness",
)
DENTON_FIELDS = tuple(
    key if not key.endswith("_ratio") else key[:-6] + "_m"
    for key in DEFAULTS["thickness"]
)
ACTIVE_FIELDS = {
    "denton": DENTON_FIELDS,
    "naca": (
        "leading_edge_radius_m",
        "maximum_thickness_m",
        "maximum_thickness_location",
        "trailing_edge_thickness_m",
        "trailing_edge_wedge_angle_deg",
    ),
}


def family_of(thickness):
    """Return the selected law without materializing a legacy family marker."""
    if "_blend" in thickness:
        return "blended"
    family = thickness.get("family", "denton")
    if family == "impeller":
        family = "naca"
    if not isinstance(family, str) or family not in FAMILIES:
        raise ValueError("thickness.family must be naca or denton.")
    return family


def trailing_edge_is_rounded(thickness):
    """Return whether this evaluated distribution closes at one rounded tip.

    Mixed distributions close only when every contributing law closes. A
    mixed finite/rounded section is handled by the finite-face tessellator.
    """
    family = family_of(thickness)
    if family == "blended":
        return all(
            trailing_edge_is_rounded(item["parameters"])
            for item in thickness["_blend"]
            if item["weight"] != 0
        )
    return family == "denton" or (
        family == "naca"
        and thickness.get("trailing_edge_shape", "cut_off") == "rounded"
    )


def _number(value, name):
    if (
        isinstance(value, (bool, np.bool_))
        or not isinstance(value, Real)
        or not np.isfinite(value)
    ):
        raise ValueError(f"{name} must be a finite real number.")
    return float(value)


def _positive(value, name):
    value = _number(value, name)
    if value <= 0:
        raise ValueError(f"{name} must be positive.")
    return value


def _metric(length_m, leading_metric_m):
    length_m = _positive(length_m, "length_m")
    metric = (
        length_m
        if leading_metric_m is None
        else _positive(leading_metric_m, "leading_metric_m")
    )
    return length_m, metric


def _denton_parameters(thickness, length_m):
    # Preserve exactly the old divide / evaluate / multiply sequence.
    if thickness.get("specification") == "normalized":
        thickness = resolved_thickness(thickness, length_m)
    parameters = dict(DEFAULTS["thickness"])
    parameters.update(thickness)
    for name in _LENGTH_KEYS:
        if name + "_m" in thickness:
            parameters[name + "_ratio"] = thickness[name + "_m"] / length_m
    return parameters


def denton_signed_thickness(xi, parameters):
    """Evaluate finite signed Denton offsets using the maintained kernel.

    Ordinary inputs follow its original arithmetic exactly. For a crossing
    body, its affine dependence on the three thickness scales supplies the
    signed continuation from three nonnegative reference profiles. The
    original scalar kernel and its singularity checks remain unchanged.
    """
    try:
        return denton_thickness(xi, parameters)
    except ValueError as error:
        if str(error) != "The Denton parameters produce negative body thickness.":
            raise
    leading = parameters["leading_edge_thickness_ratio"]
    trailing = parameters["trailing_edge_thickness_ratio"]
    maximum = parameters["maximum_thickness_ratio"]
    bases = []
    # These profiles are 1, 1-x+mu*W and x+(1-mu)*W before rounding.
    # Each stays nonnegative on the normalized body interval, so evaluating
    # them never requires bypassing the maintained kernel's domains.
    for first, last in ((1.0, 1.0), (1.0, 0.0), (0.0, 1.0)):
        trial = dict(parameters)
        trial.update(
            leading_edge_thickness_ratio=first,
            trailing_edge_thickness_ratio=last,
            maximum_thickness_ratio=1.0,
        )
        bases.append(denton_thickness(xi, trial))
    weights = (leading + trailing - maximum, maximum - trailing, maximum - leading)
    return tuple(
        sum(weight * basis[index] for weight, basis in zip(weights, bases))
        for index in (0, 1)
    )


def default_leading_edge_radius(thickness, leading_metric_m):
    """Seed a radius from the existing rounded Denton leading coefficient.

    If full thickness T ~ t_LE sqrt(p_LE*xi/f_LE), the local developed
    leading radius is t_LE^2*p_LE/(8*f_LE*ds_dxi). Missing dimensional
    shoulder data uses the documented 0.2 mm fallback.
    """
    metric = _positive(leading_metric_m, "leading_metric_m")
    if "leading_edge_thickness_m" not in thickness:
        return DEFAULT_LEADING_EDGE_RADIUS_M
    shoulder = _number(
        thickness["leading_edge_thickness_m"], "leading_edge_thickness_m"
    )
    fraction = _number(
        thickness.get("leading_edge_fraction", 0.08), "leading_edge_fraction"
    )
    exponent = _number(
        thickness.get("leading_edge_rounding_exponent", 3.0),
        "leading_edge_rounding_exponent",
    )
    if fraction <= 0 or exponent <= 0:
        return DEFAULT_LEADING_EDGE_RADIUS_M
    return shoulder**2 * exponent / (8 * fraction * metric)


def resolved_thickness(
    thickness, length_m=1.0, leading_metric_m=None, trailing_metric_m=None
):
    """Resolve active physical values; normalized fields scale with this section.

    The dimensional values may remain as inactive snapshots in normalized
    configurations. Explicit ratio fields then define the geometry.
    """
    length, metric = _metric(length_m, leading_metric_m)
    family = family_of(thickness)
    result = {
        key: value
        for key, value in DEFAULTS["thickness"].items()
        if not key.endswith("_ratio")
    }
    for name in _LENGTH_KEYS:
        result[name + "_m"] = thickness.get(
            name + "_m", DEFAULTS["thickness"][name + "_ratio"] * length
        )
    result.update(thickness)
    result["family"] = family
    result.setdefault("trailing_edge_wedge_angle_deg", 0.0)
    if family == "naca":
        result.setdefault("trailing_edge_shape", "cut_off")
    result.setdefault(
        "leading_edge_radius_m",
        (
            default_leading_edge_radius(thickness, metric)
            if leading_metric_m is not None and family == "denton"
            else DEFAULT_LEADING_EDGE_RADIUS_M
        ),
    )
    if thickness.get("specification", "dimensional") == "normalized":
        for name in _LENGTH_KEYS + ("leading_edge_radius",):
            if name + "_ratio" in thickness:
                result[name + "_m"] = thickness[name + "_ratio"] * length
    if family == "naca" and not {
        "trailing_edge_thickness_m",
        "trailing_edge_thickness_ratio",
    } & set(thickness):
        result["trailing_edge_thickness_m"] = 0.1 * result["maximum_thickness_m"]
    return result


def rounded_edge_data(
    thickness, length_m, leading_metric_m=None, trailing_metric_m=None
):
    """Return the original NACA circular trailing-edge construction.

    The polynomial ends at normalized body station one with the specified
    full thickness and wedge. A circular arc is appended there; a zero wedge
    gives a semicircle. The radius is signed with the entered thickness.
    """
    p = resolved_thickness(thickness, length_m, leading_metric_m, trailing_metric_m)
    location = _number(p["maximum_thickness_location"], "maximum_thickness_location")
    if not 0 < location < 1:
        raise ValueError(
            "maximum_thickness_location must lie strictly between 0 and 1."
        )
    half = 0.5 * _number(p["trailing_edge_thickness_m"], "trailing_edge_thickness_m")
    metric = _number(
        length_m if trailing_metric_m is None else trailing_metric_m,
        "trailing_metric_m",
    )
    wedge = _number(p["trailing_edge_wedge_angle_deg"], "trailing_edge_wedge_angle_deg")
    angle = np.deg2rad(wedge) / 2
    cosine = np.cos(angle)
    # Only protect the numerical singularity of a 180-degree wedge.
    if abs(cosine) < np.finfo(float).eps:
        cosine = np.copysign(np.finfo(float).eps, cosine)
    radius = half / cosine
    extension = radius * (1 - np.sin(angle))
    return dict(
        junction_location=1.0,
        cap_fraction=extension / metric,
        junction_thickness_m=2 * half,
        junction_slope_m=-metric * np.tan(np.deg2rad(wedge) / 2),
        trailing_metric_m=metric,
        radius_m=radius,
        half_wedge_angle_rad=angle,
        arc_half_angle_rad=np.pi / 2 - angle,
        tangent_extension_m=extension,
    )


def rounded_cap_samples(
    thickness,
    length_m,
    leading_metric_m=None,
    trailing_metric_m=None,
    *,
    progress=None,
    count=41,
):
    """Sample the circular cap in physical tangent/normal coordinates.

    Each row is (distance from the nominal body end along its tangent,
    signed half-width). Progress zero is the body connection and one the
    common terminal tip. This parametric form also retains folded arcs.
    """
    cap = rounded_edge_data(thickness, length_m, leading_metric_m, trailing_metric_m)
    progress = np.linspace(0, 1, count) if progress is None else np.asarray(progress)
    angle = cap["arc_half_angle_rad"] * (1 - progress)
    radius = cap["radius_m"]
    points = np.column_stack(
        (
            radius * (np.cos(angle) - np.sin(cap["half_wedge_angle_rad"])),
            radius * np.sin(angle),
        )
    )
    points[progress == 0] = (0, 0.5 * cap["junction_thickness_m"])
    points[progress == 1, 1] = 0.0
    return points


def thickness_curve(thickness, count=401, **context):
    """Return a body distribution and, for rounded NACA, its appended arc.

    Cap abscissae use physical tangent distance divided by the endpoint
    camber metric. Section geometry constructs the exact circle in chart
    coordinates, rather than offsetting a changing camber normal.
    """
    grid = sampling_grid(thickness, count, **context)
    curve = np.column_stack((grid, full_thickness(grid, thickness, **context)))
    if family_of(thickness) == "naca" and trailing_edge_is_rounded(thickness):
        cap = rounded_cap_samples(thickness, **context, count=max(41, count // 5))
        data = rounded_edge_data(thickness, **context)
        tail = np.column_stack(
            (1 + cap[:, 0] / data["trailing_metric_m"], 2 * cap[:, 1])
        )
        curve = np.vstack((curve, tail[1:]))
    return curve


def thickness_distribution(
    xi, thickness, length_m, leading_metric_m=None, trailing_metric_m=None
):
    """Evaluate the full signed body thickness in metres.

    Denton returns the historical body and rounded law unchanged. NACA
    returns its original finite-ended polynomial in both modes. A rounded
    NACA cap is a separate circular arc, sampled by ``rounded_cap_samples``.
    Constant-distance trailing-edge cuts are constructed by the caller from
    the normal-offset profile, not here.
    """
    length, _ = _metric(length_m, leading_metric_m)
    family = family_of(thickness)
    if family == "blended":
        values = [
            thickness_distribution(
                xi, item["parameters"], length_m, leading_metric_m, trailing_metric_m
            )
            for item in thickness["_blend"]
        ]
        return tuple(
            sum(
                item["weight"] * value[index]
                for item, value in zip(thickness["_blend"], values)
            )
            for index in (0, 1)
        )
    if family == "denton":
        body, full = denton_signed_thickness(xi, _denton_parameters(thickness, length))
        return length * body, length * full
    x = np.asarray(xi, dtype=float)
    if not np.isfinite(x).all() or np.any(x < 0):
        raise ValueError("Thickness coordinates must be finite and nonnegative.")
    p = resolved_thickness(thickness, length, leading_metric_m)
    if family == "naca":
        location = _number(
            p["maximum_thickness_location"], "maximum_thickness_location"
        )
        radius = _number(p["leading_edge_radius_m"], "leading_edge_radius_m")
        if not 0 < location < 1:
            raise ValueError(
                "maximum_thickness_location must lie strictly between 0 and 1."
            )
        if radius < 0:
            raise ValueError(
                "leading_edge_radius_m must be nonnegative for the square-root law."
            )
        maximum = _number(p["maximum_thickness_m"], "maximum_thickness_m")
        trailing = _number(p["trailing_edge_thickness_m"], "trailing_edge_thickness_m")
        wedge = _number(
            p["trailing_edge_wedge_angle_deg"], "trailing_edge_wedge_angle_deg"
        )
        body = 2 * modified_naca_half_thickness(
            x,
            length,
            location,
            maximum,
            trailing,
            np.deg2rad(wedge),
            radius,
            leading_metric_m=leading_metric_m,
            trailing_metric_m=trailing_metric_m,
        )
        body = np.where(x == location, p["maximum_thickness_m"], body)
        full = np.where(x == 1, p["trailing_edge_thickness_m"], body)
    return full, full.copy()


def full_thickness(
    xi, thickness, length_m, leading_metric_m=None, trailing_metric_m=None
):
    """Evaluate full signed body thickness in metres using the selected law."""
    return thickness_distribution(
        xi, thickness, length_m, leading_metric_m, trailing_metric_m
    )[1]


def prepare_full_thickness(
    thickness, length_m, leading_metric_m=None, trailing_metric_m=None
):
    """Prepare one immutable section law for repeated source-side queries.

    A square cut queries the same body polynomial repeatedly while finding
    its two side intersections. Coefficients and physical dimensions do not
    change between those queries. Their preparation belongs to the section,
    rather than each scalar root probe. Query domains and signed ordinates
    retain the ordinary evaluator's behavior.
    """
    length, leading_metric = _metric(length_m, leading_metric_m)
    family = family_of(thickness)
    if family == "blended":
        parts = tuple(
            (
                item["weight"],
                prepare_full_thickness(
                    item["parameters"], length, leading_metric_m, trailing_metric_m
                ),
            )
            for item in thickness["_blend"]
        )

        def blended(xi):
            return sum(weight * evaluate(xi) for weight, evaluate in parts)

        return blended
    if family == "denton":
        parameters = _denton_parameters(thickness, length)

        def denton(xi):
            return length * denton_signed_thickness(xi, parameters)[1]

        return denton
    p = resolved_thickness(thickness, length, leading_metric_m)
    location = _number(p["maximum_thickness_location"], "maximum_thickness_location")
    radius = _number(p["leading_edge_radius_m"], "leading_edge_radius_m")
    if not 0 < location < 1:
        raise ValueError("maximum_thickness_location must lie strictly between 0 and 1.")
    if radius < 0:
        raise ValueError("leading_edge_radius_m must be nonnegative for the square-root law.")
    maximum = _number(p["maximum_thickness_m"], "maximum_thickness_m")
    trailing = _number(p["trailing_edge_thickness_m"], "trailing_edge_thickness_m")
    wedge = _number(p["trailing_edge_wedge_angle_deg"], "trailing_edge_wedge_angle_deg")
    trailing_metric = length if trailing_metric_m is None else trailing_metric_m
    coeff = modified_naca_coefficients(
        np.asarray(location),
        np.asarray(maximum),
        np.asarray(trailing),
        np.sqrt(2 * radius * leading_metric),
        -trailing_metric * np.tan(np.deg2rad(wedge) / 2),
    )
    coeff.setflags(write=False)
    a, b, c, d, e = coeff

    def naca(xi):
        x = np.asarray(xi, dtype=float)
        if not np.isfinite(x).all() or np.any(x < 0):
            raise ValueError("Thickness coordinates must be finite and nonnegative.")
        body = 2 * (a * np.sqrt(x) + x * (b + x * (c + x * (d + x * e))))
        body = np.where(x == location, maximum, body)
        return np.where(x == 1, trailing, body)

    return naca


def leading_edge_radius(
    thickness, length_m, leading_metric_m=None, trailing_metric_m=None
):
    """Return the local developed leading radius implied by the chosen law."""
    length, metric = _metric(length_m, leading_metric_m)
    if family_of(thickness) == "blended":
        coefficient = sum(
            item["weight"]
            * np.sqrt(leading_edge_radius(item["parameters"], length, metric))
            for item in thickness["_blend"]
        )
        return coefficient**2
    p = resolved_thickness(thickness, length, leading_metric_m)
    family = family_of(p)
    if family == "naca":
        return _number(p["leading_edge_radius_m"], "leading_edge_radius_m")
    return default_leading_edge_radius(p, metric)


def sampling_grid(
    thickness, count=201, *, length_m=1.0, leading_metric_m=None, trailing_metric_m=None
):
    """Resolve the square-root leading edge and each law's significant station."""
    if isinstance(count, bool) or not isinstance(count, (int, np.integer)) or count < 3:
        raise ValueError("count must be an integer of at least 3.")
    base = 0.5 * (1 - np.cos(np.linspace(0, np.pi, count)))
    family = family_of(thickness)
    if family == "blended":
        return np.unique(
            np.concatenate(
                [
                    sampling_grid(
                        item["parameters"],
                        count,
                        length_m=length_m,
                        leading_metric_m=leading_metric_m,
                        trailing_metric_m=trailing_metric_m,
                    )
                    for item in thickness["_blend"]
                ]
            )
        )
    location = float(thickness.get("maximum_thickness_location", 0.3))
    if family == "naca":
        # These laws have no Denton edge-rounding fractions. Sampling their
        # dormant legacy fields can multiply the display grid across the span.
        points = np.r_[
            base, location * base, location + (1 - location) * base, location
        ]
        return np.unique(points)
    leading = float(thickness.get("leading_edge_fraction", 0.08))
    trailing = float(thickness.get("trailing_edge_fraction", 0.08))
    return np.unique(
        np.r_[
            base, leading * base, 1 - trailing * base, location, leading, 1 - trailing
        ]
    )
