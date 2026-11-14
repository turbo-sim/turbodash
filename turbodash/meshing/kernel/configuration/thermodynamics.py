"""Thermodynamic input conversion for historical mesh-case files; no nozzle solver."""
import numpy as np
import jaxprop as jxp
from scipy.optimize import brentq
from ..reporting import format_pressure

def _inlet_state(fluid, P0, T0, Q0):
    if Q0 is None or (isinstance(Q0, float) and np.isnan(Q0)):
        if T0 is None:
            raise ValueError("T0 is required when Q0 is not given (subcooled-liquid or single-phase inlet).")
        return fluid.get_state(jxp.PT_INPUTS, P0, T0)
    if not (0.0 <= Q0 <= 1.0):
        raise ValueError(f"Q0={Q0} out of range -- must be in [0, 1] for a saturated two-phase inlet.")
    return fluid.get_state(jxp.PQ_INPUTS, P0, Q0)

def pressure_for_mach(fluid, state_0, mach, n_scan=400, p_min_ratio=1e-4):
    if mach is None or not np.isfinite(mach) or mach <= 1:
        raise ValueError(f"The exit Mach number must be larger than 1, got {mach!r}.")
    P0 = float(state_0.p)

    def mach_at(p):
        state = fluid.get_state(jxp.PSmass_INPUTS, float(p), state_0.s)
        return float(np.sqrt(abs(2 * (state_0.h - state.h))) / state.a)

    pressures = np.geomspace(0.999 * P0, p_min_ratio * P0, n_scan)
    previous = None
    for p in pressures:
        value = mach_at(p) - mach
        if np.isfinite(value) and value >= 0:
            if previous is None:
                return float(p)
            return float(brentq(lambda q: mach_at(q) - mach, p, previous[0], xtol=1e-9 * P0))
        if np.isfinite(value):
            previous = (p, value)
    raise ValueError(f"Exit Mach {mach:.4f} is not reached on the isentrope above "
                            f"{format_pressure(p_min_ratio * P0)}.")
