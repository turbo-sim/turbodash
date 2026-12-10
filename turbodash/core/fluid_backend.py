"""Thermodynamic property backends selectable from YAML and the apps.

``fluid_backend`` is optional in the YAML ``inputs`` block; when omitted the
CoolProp Helmholtz-energy backend ``HEOS`` is used. ``REFPROP`` requires a
local REFPROP installation visible to CoolProp and is needed for fluids such as
Novec 649 whose HEOS model is unavailable or unreliable.
"""

import math

import jaxprop as jxp
from scipy.optimize import brentq

DEFAULT_FLUID_BACKEND = "HEOS"

FLUID_BACKENDS = {
    "HEOS": "CoolProp HEOS (default)",
    "REFPROP": "REFPROP (requires local installation)",
}


def validate_fluid_backend(value):
    """Return a backend name, defaulting ``None``/blank to ``HEOS``."""
    if value is None or (isinstance(value, str) and not value.strip()):
        return DEFAULT_FLUID_BACKEND
    if not isinstance(value, str):
        raise ValueError("fluid_backend must be a string such as 'HEOS' or 'REFPROP'.")
    value = value.strip()
    upper = value.upper()
    return upper if upper in FLUID_BACKENDS else value


def fluid_backend_options():
    """Dash dropdown options for the supported backends."""
    return [{"label": label, "value": key} for key, label in FLUID_BACKENDS.items()]


def _pressure_limits(fluid):
    """Return deterministic ``(p_min, p_max, p_anchor)`` bounds in Pa for bracketing."""
    p_min = 1.0
    p_max = 1.0e8
    p_anchor = 1.0e5
    try:
        p_triple = float(fluid.triple_point_liquid.p)
        if math.isfinite(p_triple) and p_triple > 0.0:
            p_min = max(p_triple * 1.05, 1.0)
    except Exception:
        pass
    try:
        abstract_state = getattr(fluid, "abstract_state", None)
        if abstract_state is not None:
            p_hi = float(abstract_state.pmax())
            if math.isfinite(p_hi) and p_hi > p_min:
                p_max = p_hi * 0.99
    except Exception:
        pass
    try:
        p_crit = float(fluid.critical_point.p)
        if math.isfinite(p_crit) and p_crit > 0.0:
            p_anchor = p_crit * 0.1
    except Exception:
        pass
    p_anchor = min(max(p_anchor, p_min * 10.0), p_max * 0.1)
    if p_anchor <= p_min or p_anchor >= p_max:
        p_anchor = math.sqrt(p_min * p_max)
    return p_min, p_max, p_anchor


def resolve_hs_via_ph(fluid, h_target, s_target):
    """Resolve an ``(h, s)`` state via 1-D root finding on ``HmassP_INPUTS``.

    Used as a fallback when a backend's native ``HmassSmass_INPUTS`` flash
    fails to converge (for example REFPROP ``SHFLSH error 248`` near the dry
    saturated vapor boundary of retrograde fluids such as Novec 649).

    Along constant enthalpy, ``(ds/dp)_h = -1/(rho * T) < 0`` everywhere, so
    ``s(h_target, p) - s_target`` is strictly decreasing in ``ln(p)`` across
    both single-phase and two-phase regions.
    """
    h_val = float(h_target)
    s_val = float(s_target)
    if not (math.isfinite(h_val) and math.isfinite(s_val)):
        raise ValueError("Enthalpy and entropy targets must be finite.")

    p_min, p_max, p_anchor = _pressure_limits(fluid)
    lnp_min = math.log(p_min)
    lnp_max = math.log(p_max)
    lnp_anchor = math.log(p_anchor)
    abstract_state = getattr(fluid, "abstract_state", None)

    def entropy_residual(lnp):
        p = math.exp(lnp)
        if abstract_state is not None:
            abstract_state.update(jxp.HmassP_INPUTS, h_val, p)
            s_calc = float(abstract_state.smass())
        else:
            s_calc = float(fluid.get_state(jxp.HmassP_INPUTS, h_val, p).s)
        if not math.isfinite(s_calc):
            raise ValueError(f"Non-finite entropy at h={h_val}, p={p}.")
        return s_calc - s_val

    def try_residual(lnp):
        try:
            return entropy_residual(lnp)
        except (ValueError, RuntimeError):
            return None

    bracket = None
    step = math.log(4.0)
    r0 = try_residual(lnp_anchor)
    if r0 is not None:
        if r0 == 0.0:
            bracket = (lnp_anchor, lnp_anchor)
        elif r0 > 0.0:
            # Need higher pressure to decrease entropy.
            lnp_lo, lnp_hi = lnp_anchor, lnp_anchor
            for _ in range(20):
                if lnp_hi >= lnp_max:
                    break
                lnp_next = min(lnp_hi + step, lnp_max)
                r_next = try_residual(lnp_next)
                if r_next is None:
                    break
                if r_next <= 0.0:
                    bracket = (lnp_lo, lnp_next)
                    break
                lnp_lo = lnp_next
                lnp_hi = lnp_next
        else:
            # Need lower pressure to increase entropy.
            lnp_lo, lnp_hi = lnp_anchor, lnp_anchor
            for _ in range(20):
                if lnp_lo <= lnp_min:
                    break
                lnp_next = max(lnp_lo - step, lnp_min)
                r_next = try_residual(lnp_next)
                if r_next is None:
                    break
                if r_next >= 0.0:
                    bracket = (lnp_next, lnp_hi)
                    break
                lnp_lo = lnp_next
                lnp_hi = lnp_next

    if bracket is None:
        # Fallback deterministic log-spaced scan across the full pressure range.
        n_grid = 25
        prev_lnp = None
        prev_r = None
        for i in range(n_grid):
            lnp = lnp_min + (lnp_max - lnp_min) * (i / (n_grid - 1))
            r = try_residual(lnp)
            if r is None:
                continue
            if r == 0.0:
                bracket = (lnp, lnp)
                break
            if prev_r is not None and prev_r * r < 0.0:
                bracket = (prev_lnp, lnp)
                break
            prev_lnp, prev_r = lnp, r

    if bracket is None:
        raise ValueError(
            f"Could not bracket (h={h_val}, s={s_val}) via HmassP_INPUTS within "
            f"[{p_min:.3g}, {p_max:.3g}] Pa."
        )

    lnp_lo, lnp_hi = bracket
    if lnp_lo == lnp_hi:
        lnp_sol = lnp_lo
    else:
        lnp_sol = brentq(
            entropy_residual, lnp_lo, lnp_hi, xtol=1e-12, rtol=1e-12, maxiter=100
        )

    state = fluid.get_state(jxp.HmassP_INPUTS, h_val, math.exp(lnp_sol))
    s_final = float(state.s)
    if not math.isfinite(s_final) or abs(s_final - s_val) > 1e-6 * max(1.0, abs(s_val)):
        raise ValueError(
            f"HmassP_INPUTS fallback failed entropy tolerance: target={s_val}, got={s_final}."
        )
    return state


def get_state_with_hs_fallback(fluid, input_pair, property_1, property_2):
    """Evaluate ``fluid.get_state`` with an ``HmassP_INPUTS`` fallback for failed ``(h, s)`` calls."""
    try:
        return fluid.get_state(input_pair, property_1, property_2)
    except RuntimeError:
        if input_pair != jxp.HmassSmass_INPUTS:
            raise
        try:
            return resolve_hs_via_ph(fluid, property_1, property_2)
        except Exception:
            pass
        raise
