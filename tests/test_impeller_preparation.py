"""Shared wall preparation preserves the original mapper's numerical path."""

from dataclasses import FrozenInstanceError

import numpy as np
from numpy.testing import assert_allclose, assert_array_equal
import pytest

from turbodash.geometry.impeller.mapping import StreamSurfaceMap
from turbodash.geometry.impeller.meridional import (
    BladeEdges,
    MeanlineDimensions,
    MeridionalChannel,
    WallShape,
)


class ProtocolOnlyChannel:
    """Reference path exposing only the original generic channel protocol."""

    def __init__(self, channel):
        self.channel = channel
        self.point_calls = self.derivative_calls = 0

    def point(self, u, v):
        self.point_calls += 1
        return self.channel.point(u, v)

    def derivatives(self, u, v):
        self.derivative_calls += 1
        return self.channel.derivatives(u, v)


def channel(edited=False):
    return MeridionalChannel(
        MeanlineDimensions.from_ratios(0.1),
        WallShape(bow=-0.012),
        WallShape(bow=0.018),
        control_point_displacements={"hub": {2: [0.003, 0.002]}} if edited else None,
    )


@pytest.mark.parametrize("edited", [False, True])
@pytest.mark.parametrize("integration_points", [201, 2001])
def test_prepared_sections_keep_original_grid_quadrature_and_interpolants(
    edited, integration_points
):
    walls = channel(edited)
    edges = BladeEdges(0.08, 0.17, 0.91, 0.98, 0.027, -0.018)
    prepared = StreamSurfaceMap(walls, edges, integration_points=integration_points)
    legacy = StreamSurfaceMap(
        ProtocolOnlyChannel(walls), edges, integration_points=integration_points
    )
    for span in (0.0, 0.173, 0.5, 0.817, 1.0):
        actual, expected = prepared.section(span), legacy.section(span)
        # Exact comparison to the generic path detects any change of grid,
        # arithmetic order, quadrature or PCHIP construction, not just a loose
        # downstream point tolerance.
        for name in ("_m", "_prime", "_inverse"):
            assert_array_equal(getattr(actual, name).x, getattr(expected, name).x)
            assert_array_equal(getattr(actual, name).c, getattr(expected, name).c)
        assert actual.length_m == expected.length_m
        assert actual.prime_length == expected.prime_length
        assert_array_equal(actual._endpoints, expected._endpoints)
        assert_array_equal(actual._tangents, expected._tangents)
        u = np.array([-0.1, 0.0, 0.1732, 0.7231, 1.0, 1.12])
        assert_allclose(actual.point(u), expected.point(u), rtol=0, atol=1e-15)
        assert_allclose(actual.prime(u), expected.prime(u), rtol=0, atol=1e-15)
        assert_allclose(
            actual.from_prime(actual.prime(u)),
            expected.from_prime(expected.prime(u)),
            rtol=0,
            atol=1e-15,
        )


def test_wall_grid_is_lazy_and_evaluated_once_for_all_spans(monkeypatch):
    walls = channel()
    counts = {
        "hub_point": 0,
        "shroud_point": 0,
        "hub_derivative": 0,
        "shroud_derivative": 0,
    }
    for name in ("hub", "shroud"):
        wall = getattr(walls, name)
        for method, suffix in (
            ("_point_at_validated", "point"),
            ("_derivative_at_validated", "derivative"),
        ):
            original = getattr(wall, method)
            key = f"{name}_{suffix}"

            def counted(*args, original=original, key=key, **kwargs):
                counts[key] += 1
                return original(*args, **kwargs)

            monkeypatch.setattr(wall, method, counted)

    def unused_derivatives(*args):
        raise AssertionError("Section preparation must not compute unused channel dv.")

    monkeypatch.setattr(walls, "derivatives", unused_derivatives)
    mapping = StreamSurfaceMap(walls)
    assert mapping._channel_grid is None
    assert all(count == 0 for count in counts.values())
    for span in np.linspace(0, 1, 17):
        mapping.section(span)
    assert counts == dict(
        hub_point=1, shroud_point=1, hub_derivative=1, shroud_derivative=1
    )
    assert mapping.section(0.5) is mapping.section(0.5)
    assert counts == dict(
        hub_point=1, shroud_point=1, hub_derivative=1, shroud_derivative=1
    )


def test_generic_channel_still_uses_unchanged_protocol():
    generic = ProtocolOnlyChannel(channel())
    mapping = StreamSurfaceMap(generic, integration_points=201)
    mapping.section(0.2)
    mapping.section(0.7)
    mapping.section(0.2)
    assert generic.point_calls == generic.derivative_calls == 2
    assert mapping._prepared_channel is None


def test_preparation_is_read_only_and_grid_local_to_mapping():
    walls = channel()
    a, b = StreamSurfaceMap(walls, integration_points=201), StreamSurfaceMap(
        walls, integration_points=401
    )
    a.section(0.3)
    b.section(0.3)
    assert a._prepared_channel is not b._prepared_channel
    assert len(a._channel_grid) == 201
    assert len(b._channel_grid) == 401
    for array in (
        a._channel_grid,
        a._prepared_channel.hub,
        a._prepared_channel.shroud,
        a._prepared_channel.hub_derivative,
        a._prepared_channel.shroud_derivative,
    ):
        assert not array.flags.writeable
        with pytest.raises(ValueError, match="read-only"):
            array.flat[0] = 0
    with pytest.raises(FrozenInstanceError):
        a._prepared_channel.hub = np.zeros((201, 2))
    with pytest.raises(ValueError, match="scalar"):
        a._prepared_channel.evaluate([0.2, 0.5])


def test_mapping_clone_rebinds_sections_and_isolates_mutable_geometry_and_tables():
    template = StreamSurfaceMap(channel())
    original = template.section(0.417)
    clone = template.copy_for_new_design()
    copied = clone.section(0.417)
    assert copied is not original
    assert copied._mapping is clone
    assert clone.channel is not template.channel
    assert clone.channel.hub is not template.channel.hub
    assert clone._prepared_channel is not template._prepared_channel
    assert not clone._channel_grid.flags.writeable
    assert not clone._prepared_channel.hub.flags.writeable
    assert not np.shares_memory(
        clone._prepared_channel.hub, template._prepared_channel.hub
    )
    assert not np.shares_memory(copied._inverse.c, original._inverse.c)
    assert_array_equal(copied._inverse.c, original._inverse.c)
    clone.channel.hub._control[0, 0] += 0.123
    copied._inverse.c[0, 0] += 0.456
    assert clone.channel.hub._control[0, 0] != template.channel.hub._control[0, 0]
    assert copied._inverse.c[0, 0] != original._inverse.c[0, 0]


@pytest.mark.parametrize("invalid", [[], [[0.0, 1.0]], [-0.1, 0.5], [0.0, np.nan]])
def test_preparation_rejects_invalid_grid(invalid):
    with pytest.raises(ValueError):
        channel().prepare_streamwise_grid(invalid)
