"""Turbodash's modified NACA four-series thickness polynomial.

The scalar kernel is shared by the archived JAX blade generator and the
NumPy impeller/diffuser evaluators. No surface construction is duplicated.
"""

import numpy as np


def modified_naca_coefficients(
    location,
    maximum,
    trailing,
    leading_coefficient,
    trailing_slope,
    *,
    trailing_location=1.0,
    xp=np
):
    """Return dimensional half-thickness coefficients for normalized position.

    h(x)=A*sqrt(x)+B*x+C*x**2+D*x**3+E*x**4. The constraints
    are the original Turbodash five-coefficient system, expressed in physical
    half-thickness so a curved-surface caller may supply its local metric.
    The trailing constraint is normally at one; a rounded-edge caller places
    it at the derived upstream cap junction with ``trailing_location``.
    """
    z, one = xp.asarray(0.0), xp.asarray(1.0)
    root = xp.sqrt(location)
    end = xp.asarray(trailing_location)
    matrix = xp.stack(
        (
            xp.stack((one, z, z, z, z)),
            xp.stack((root, location, location**2, location**3, location**4)),
            xp.stack((0.5 / root, one, 2 * location, 3 * location**2, 4 * location**3)),
            xp.stack((xp.sqrt(end), end, end**2, end**3, end**4)),
            xp.stack((0.5 / xp.sqrt(end), one, 2 * end, 3 * end**2, 4 * end**3)),
        )
    )
    rhs = xp.stack(
        (leading_coefficient, 0.5 * maximum, z, 0.5 * trailing, trailing_slope)
    )
    return xp.linalg.solve(matrix, rhs)


def modified_naca_half_thickness(
    x_norm,
    chord,
    loc_max,
    thickness_max,
    thickness_trailing,
    wedge_trailing,
    radius_leading,
    *,
    leading_metric_m=None,
    trailing_metric_m=None,
    trailing_location=1.0,
    xp=np
):
    """Evaluate the existing modified NACA law; wedge is in radians.

    With no supplied metrics, this is the archived chordwise construction.
    For a normalized conformal coordinate, the caller supplies physical
    camber arclength per coordinate at each end to retain radius and wedge.
    The result is physical half-thickness, in the chord's length units.
    """
    location = xp.asarray(loc_max)
    leading_metric = chord if leading_metric_m is None else leading_metric_m
    trailing_metric = chord if trailing_metric_m is None else trailing_metric_m
    coeff = modified_naca_coefficients(
        location,
        xp.asarray(thickness_max),
        xp.asarray(thickness_trailing),
        xp.sqrt(2 * radius_leading * leading_metric),
        -trailing_metric * xp.tan(wedge_trailing / 2),
        trailing_location=trailing_location,
        xp=xp,
    )
    x = xp.asarray(x_norm)
    a, b, c, d, e = coeff
    return a * xp.sqrt(x) + x * (b + x * (c + x * (d + x * e)))
