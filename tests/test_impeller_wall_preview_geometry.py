"""Polynomial wall previews avoid physical-coordinate preparation and screening."""

import numpy as np
from numpy.testing import assert_allclose
import pytest

from turbodash.geometry.impeller.meridional import (
    MeanlineDimensions,
    MeridionalChannel,
    WallCurve,
    WallShape,
    apply_displacements,
)


@pytest.mark.parametrize("edited", [False, True], ids=["polynomial", "edited_spline"])
def test_polynomial_preview_does_not_build_wall_arclength(monkeypatch, edited):
    import turbodash.geometry.impeller.meridional.curves as curves

    def unexpected(*args, **kwargs):
        raise AssertionError("A polynomial wall preview must not integrate arclength.")

    monkeypatch.setattr(curves, "cumulative_simpson", unexpected)
    channel = MeridionalChannel(
        MeanlineDimensions.from_ratios(),
        hub=WallShape(bow=0.3),
        shroud=WallShape(bow=-0.3),
        control_point_displacements={"hub": {3: [0.002, -0.001]}} if edited else None,
    )
    u = np.linspace(0, 1, 121)
    for wall in (channel.hub, channel.shroud):
        points = wall.point(u)
        assert np.isfinite(points).all()
        assert_allclose(wall.as_bspline()(u), points, atol=5e-17)
        assert np.isfinite(wall.derivative(u)).all()


@pytest.mark.parametrize("edited", [False, True], ids=["polynomial", "edited_spline"])
def test_physical_arclength_is_built_once_when_first_used(monkeypatch, edited):
    import turbodash.geometry.impeller.meridional.curves as curves

    original = curves.cumulative_simpson
    calls = []

    def counted(*args, **kwargs):
        calls.append(True)
        return original(*args, **kwargs)

    monkeypatch.setattr(curves, "cumulative_simpson", counted)
    wall = WallCurve((0, 0.025), (0.06, 0.1), WallShape(bow=0.01))
    if edited:
        wall = apply_displacements(wall, {3: [0.002, -0.001]})
    assert calls == []
    assert wall.length > 0
    assert calls == [True]
    s = np.linspace(0, 1, 37)
    u = wall.polynomial_coordinate(s)
    assert_allclose(wall.normalized_arclength(u), s, atol=1e-10)
    assert_allclose(wall.point_at(s), wall.point(u), atol=1e-16)
    assert np.isfinite(wall.derivative_at(s)).all()
    assert np.isfinite(wall.curvature(s)).all()
    assert calls == [True]


def test_folded_crossing_channel_remains_available_to_geometry_calculations():
    channel = MeridionalChannel(
        MeanlineDimensions.from_ratios(),
        hub=WallShape(bow=0.3),
        shroud=WallShape(bow=-0.3),
    )
    diagnostics = channel.diagnostics()
    assert np.min(diagnostics["jacobian_hub"]) < 0
    assert np.min(diagnostics["jacobian_shroud"]) < 0
    assert np.isfinite(channel.point(np.linspace(0, 1, 31), 0.5)).all()


def test_nonpositive_wall_radius_is_reported_without_feasibility_rejection():
    channel = MeridionalChannel(
        MeanlineDimensions.from_ratios(),
        shroud=WallShape(bow=-2.0),
    )
    diagnostics = channel.diagnostics()
    assert np.min(diagnostics["shroud"][:, 1]) < 0
    assert np.isfinite(diagnostics["shroud"]).all()


@pytest.mark.parametrize("width", [0, -0.008])
def test_zero_or_negative_station_width_is_not_rejected(width):
    channel = MeridionalChannel(
        MeanlineDimensions(0.025, 0.065, 0.1, width, axial_length=0.06)
    )
    assert np.isfinite(channel.hub.point(np.linspace(0, 1, 11))).all()
    assert np.isfinite(channel.shroud.point(np.linspace(0, 1, 11))).all()


def test_reversed_radius_order_and_tangent_projection_are_plottable():
    channel = MeridionalChannel(
        MeanlineDimensions(0.12, 0.065, 0.1, -0.008, axial_length=-0.06),
        hub=WallShape(inlet_angle_deg=190, outlet_angle_deg=-100),
    )
    assert np.isfinite(channel.hub.point(np.linspace(0, 1, 11))).all()
    wall = WallCurve((0, 0.1), (0.06, 0.1), WallShape(inlet_angle_deg=180))
    assert wall.derivative(0)[0] > 0
    assert np.isfinite(wall.point(0.5)).all()


def test_collapsed_wall_can_be_plotted_but_has_no_physical_arclength():
    wall = WallCurve((0, 0.1), (0, 0.1))
    assert_allclose(wall.point([0, 0.5, 1]), [[0, 0.1]] * 3)
    assert_allclose(wall.as_bspline()([0, 0.5, 1]), [[0, 0.1]] * 3)
    with pytest.raises(ValueError, match="vanishing tangent"):
        wall.point_at(0.5)


def test_math_input_guards_remain_for_nonfinite_and_singular_station_values():
    with pytest.raises(ValueError, match="finite"):
        MeanlineDimensions(0.025, 0.065, 0.1, np.nan)
    with pytest.raises(ValueError, match="radial inlet"):
        MeanlineDimensions(0.025, 0.065, 0.1, 0.008, inlet_flow_angle_deg=90)
    with pytest.raises(ValueError, match="positive"):
        WallShape(inlet_tangent_fraction=0)
