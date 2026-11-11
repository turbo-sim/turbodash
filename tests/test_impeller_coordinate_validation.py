"""Public coordinate guards stay intact while nested evaluations reuse checks."""

import numpy as np
from numpy.testing import assert_array_equal
import pytest

from turbodash.geometry.impeller.mapping import StreamSurfaceMap
from turbodash.geometry.impeller.meridional import MeanlineDimensions, MeridionalChannel
from turbodash.geometry.impeller.meridional.parameters import unit_interval


@pytest.fixture(params=[False, True], ids=["polynomial", "edited_spline"])
def channel(request):
    return MeridionalChannel(
        MeanlineDimensions.from_ratios(),
        control_point_displacements=(
            {"hub": {3: [0.002, -0.001]}} if request.param else None
        ),
    )


@pytest.mark.parametrize(
    "value", [0.0, 1.0, 0.43, [0.0, 0.4, 1.0], [[0.2], [0.8]], [], np.empty((2, 0))]
)
def test_unit_interval_retains_shape_dtype_and_values(value):
    expected = np.asarray(value, dtype=float)
    result = unit_interval(value, "coordinate")
    assert result.dtype == expected.dtype
    assert result.shape == expected.shape
    assert_array_equal(result, expected)


@pytest.mark.parametrize(
    "value",
    [
        np.nan,
        np.inf,
        -np.inf,
        -0.00001,
        1.00001,
        [0.0, np.nan],
        [1.0, np.inf],
        [[-0.01]],
        [[1.01]],
        [0.0, np.nan, np.inf, -np.inf],
    ],
)
def test_unit_interval_rejects_every_nonfinite_or_outside_value(value):
    with pytest.raises(ValueError, match="finite values in"):
        unit_interval(value, "coordinate")


@pytest.mark.parametrize("invalid", [-0.001, 1.001, np.nan, np.inf, -np.inf])
def test_public_wall_and_channel_entry_points_keep_range_guards(channel, invalid):
    wall = channel.hub
    for name in (
        "point",
        "derivative",
        "normalized_arclength",
        "polynomial_coordinate",
        "point_at",
        "derivative_at",
        "curvature",
    ):
        with pytest.raises(ValueError, match="finite values in"):
            getattr(wall, name)(invalid)
    for name in ("point", "derivatives", "jacobian"):
        method = getattr(channel, name)
        with pytest.raises(ValueError, match="finite values in"):
            method(invalid, 0.5)
        with pytest.raises(ValueError, match="finite values in"):
            method(0.5, invalid)


def test_wall_arclength_methods_validate_once(channel, monkeypatch):
    import turbodash.geometry.impeller.meridional.curves as curves

    calls = []
    original = curves.unit_interval

    def checked(value, name):
        calls.append(name)
        return original(value, name)

    monkeypatch.setattr(curves, "unit_interval", checked)
    for method, args in (
        ("point_at", ()),
        ("derivative_at", ()),
        ("derivative_at", (2,)),
        ("curvature", ()),
    ):
        calls.clear()
        result = getattr(channel.hub, method)(np.array([0.0, 0.3, 1.0]), *args)
        assert np.all(np.isfinite(result))
        assert calls == ["s"]


def test_channel_validates_each_coordinate_once_before_both_walls(channel, monkeypatch):
    import turbodash.geometry.impeller.meridional.channel as channels
    import turbodash.geometry.impeller.meridional.curves as curves

    calls = []
    original = channels.unit_interval

    def checked(value, name):
        calls.append(name)
        return original(value, name)

    monkeypatch.setattr(channels, "unit_interval", checked)
    monkeypatch.setattr(curves, "unit_interval", checked)
    for method in ("point", "derivatives"):
        calls.clear()
        getattr(channel, method)(
            np.array([0.0, 0.3, 1.0])[:, None], np.array([0.0, 0.5, 1.0])[None, :]
        )
        assert calls == ["s", "eta"]


def test_section_reuses_already_clipped_coordinates_but_keeps_finite_guards(
    channel, monkeypatch
):
    import turbodash.geometry.impeller.meridional.channel as channels
    import turbodash.geometry.impeller.meridional.curves as curves

    section = StreamSurfaceMap(channel).section(0.417)
    u = np.array([-0.01, 0.0, 0.3, 1.0, 1.01])
    expected_point, expected_tangent = section.point(u), section.derivative(u)

    def redundant(*args):
        raise AssertionError("Internal channel/wall range check repeated.")

    monkeypatch.setattr(channels, "unit_interval", redundant)
    monkeypatch.setattr(curves, "unit_interval", redundant)
    assert_array_equal(section.point(u), expected_point)
    assert_array_equal(section.derivative(u), expected_tangent)
    for name in ("point", "derivative"):
        with pytest.raises(ValueError, match="finite"):
            getattr(section, name)(np.nan)


def test_public_wall_derivative_orders_still_checked(channel):
    for method in ("derivative", "derivative_at"):
        with pytest.raises(ValueError, match="order must be 1 or 2"):
            getattr(channel.hub, method)(0.5, 3)
