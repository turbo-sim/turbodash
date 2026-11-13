"""Surface-independent square cuts of parametrically defined blade sides.

Each supplied curve is expressed in conformal (m-prime, theta) coordinates.
The returned aft samples follow the source side and, where necessary, its
endpoint tangent continuation, ending exactly at a constant m-prime cut.
"""

import numpy as np
from scipy.optimize import brentq


def square_trailing_edge(source_side, stations, cut, transition=0.3):
    """Cut two normal-offset side curves without relocating a lone endpoint.

    ``source_side(sign, xi)`` evaluates the untrimmed side, for sign +1 or -1.
    The leading samples through ``transition`` remain unchanged for ordinary
    cuts. Only the aft sampling is reparameterized to the actual intersection.
    No geometric feasibility or shape-quality screen is applied.
    """
    stations = np.asarray(stations, dtype=float)
    charts, parameters, treatments = [], [], []
    for sign in (1, -1):
        endpoint = np.asarray(source_side(sign, np.array([1.0])))[0]
        delta = float(cut - endpoint[0])
        if delta < 0:
            end = brentq(
                lambda x: float(source_side(sign, np.array([x]))[0, 0] - cut),
                0.0,
                1.0,
                xtol=2e-14,
                rtol=1e-14,
            )
            tangent = None
            treatment = "trimmed source side"
        elif delta > 0:
            step = 1e-5
            probes = np.asarray(source_side(sign, 1.0 - step * np.arange(5)))
            tangent = (
                25 * probes[0]
                - 48 * probes[1]
                + 36 * probes[2]
                - 16 * probes[3]
                + 3 * probes[4]
            ) / (12 * step)
            # A folded profile can have an upstream endpoint tangent. The
            # same tangent line still supplies a finite exploratory closure.
            if tangent[0] < 0:
                tangent = -tangent
            if abs(tangent[0]) <= np.finfo(float).eps * max(1.0, abs(cut)):
                tangent = np.array([max(abs(cut), 1e-12), tangent[1]])
            end = 1.0 + delta / tangent[0]
            treatment = "side tangent continuation"
        else:
            end, tangent, treatment = 1.0, None, "source endpoint"
        if end >= transition:
            source_u = np.where(
                stations <= transition,
                stations,
                transition
                + (end - transition) * (stations - transition) / (1 - transition),
            )
        else:
            source_u = stations * end
        chart = np.asarray(source_side(sign, np.minimum(source_u, 1.0)))
        outside = source_u > 1.0
        if np.any(outside):
            chart[outside] = endpoint + (source_u[outside, None] - 1) * tangent
        chart[-1, 0] = cut  # Only root-solve/floating-point roundoff is removed.
        charts.append(chart)
        parameters.append(source_u)
        treatments.append(treatment)
    return np.stack(charts), np.stack(parameters), treatments
