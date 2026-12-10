"""Tests for fluid backend validation and the H-S fallback via H-P root finding."""

import jaxprop as jxp
import pytest

from turbodash.core.fluid_backend import (
    get_state_with_hs_fallback,
    resolve_hs_via_ph,
    validate_fluid_backend,
)


def test_validate_fluid_backend_defaults_and_normalizes():
    assert validate_fluid_backend(None) == "HEOS"
    assert validate_fluid_backend("") == "HEOS"
    assert validate_fluid_backend("   ") == "HEOS"
    assert validate_fluid_backend("heos") == "HEOS"
    assert validate_fluid_backend("refprop") == "REFPROP"
    with pytest.raises(ValueError, match="fluid_backend must be a string"):
        validate_fluid_backend(123)


def test_resolve_hs_via_ph_matches_native_heos_state():
    fluid = jxp.Fluid("Air", backend="HEOS")
    expected = fluid.get_state(jxp.PT_INPUTS, 5.0e5, 600.0)
    resolved = resolve_hs_via_ph(fluid, expected.h, expected.s)
    assert float(resolved.p) == pytest.approx(float(expected.p), rel=1e-9)
    assert float(resolved.T) == pytest.approx(float(expected.T), rel=1e-9)
    assert float(resolved.s) == pytest.approx(float(expected.s), rel=1e-9)


def test_get_state_with_hs_fallback_recovers_from_failed_hs_call():
    fluid = jxp.Fluid("Air", backend="HEOS")
    expected = fluid.get_state(jxp.PT_INPUTS, 2.5e5, 450.0)

    class FailingHSFluid:
        def __init__(self, inner):
            self._inner = inner
            self.abstract_state = inner.abstract_state
            self.triple_point_liquid = getattr(inner, "triple_point_liquid", None)
            self.critical_point = getattr(inner, "critical_point", None)

        def get_state(self, input_pair, p1, p2):
            if input_pair == jxp.HmassSmass_INPUTS:
                raise RuntimeError("Simulated SHFLSH error 248") from ValueError(
                    "SHFLSH error 248: did not converge"
                )
            return self._inner.get_state(input_pair, p1, p2)

    wrapped = FailingHSFluid(fluid)
    resolved = get_state_with_hs_fallback(
        wrapped, jxp.HmassSmass_INPUTS, expected.h, expected.s
    )
    assert float(resolved.p) == pytest.approx(float(expected.p), rel=1e-9)
    assert float(resolved.s) == pytest.approx(float(expected.s), rel=1e-9)


def test_novec649_refprop_shflsh_dead_zone_resolves():
    try:
        fluid = jxp.Fluid("Novec649", backend="REFPROP")
    except Exception:
        pytest.skip("Local REFPROP installation not available")

    h_target = 339907.7386283563
    s_target = 1453.5913442475874
    state = get_state_with_hs_fallback(fluid, jxp.HmassSmass_INPUTS, h_target, s_target)
    assert float(state.p) == pytest.approx(81497.55, rel=1e-4)
    assert float(state.s) == pytest.approx(s_target, rel=1e-7)
