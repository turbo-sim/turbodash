"""The downstream channel is a physical radial domain, not a chord extension."""

from copy import deepcopy

import numpy as np
import pytest

from turbodash.apps.app_impeller.model import default_config
from turbodash.geometry.impeller.meshing import build_design


@pytest.fixture(scope="module")
def pinched():
    pytest.importorskip("turbo_moc")
    return build_design(
        default_config(),
        options={
            "interspace_length_mm": 30.0,
            "diffuser_length_mm": 60.0,
            "pinch_ratio": 0.6,
            "pinch_side": "shroud",
        },
    )


def test_common_physical_radius_does_not_follow_each_blade_chord(pinched):
    mapping = pinched.meridional_channel
    target = 1000 * pinched.geometry.config["dimensions"]["outlet_radius"] + 90.0
    chords = []
    for eta in np.linspace(0.0, 1.0, 9):
        blade, curves = pinched.section(float(eta))
        points = mapping.map_points(curves["outlet"], float(eta))
        np.testing.assert_allclose(
            np.linalg.norm(points[:, :2], axis=1), target, atol=1e-9, rtol=0
        )
        chords.append(mapping.prime_chord(eta))
    assert np.ptp(chords) > 0.1


def test_shroud_pinch_keeps_hub_fixed_and_sets_diffuser_width(pinched):
    domain = pinched.meridional_channel.downstream
    hub, shroud = domain.section(0.0), domain.section(1.0)
    radius = np.linspace(domain.radius, domain.outlet_radius, 301)
    np.testing.assert_allclose(hub.z(radius), hub.z0, atol=1e-14)
    width = hub.z(radius) - shroud.z(radius)
    assert np.all(np.diff(width) <= 1e-13)
    assert width[-1] == pytest.approx(width[0] * 0.6, rel=1e-12)
    diffuser = np.linspace(domain.interspace_radius, domain.outlet_radius, 11)
    np.testing.assert_allclose(
        hub.z(diffuser) - shroud.z(diffuser), width[-1], atol=1e-14
    )
    for boundary in (shroud.rc, shroud.r1):
        assert shroud.dz_dr(boundary) == pytest.approx(shroud.slope, abs=1e-12)
        delta = 1e-7
        second = (shroud.dz_dr(boundary + delta) - shroud.dz_dr(boundary - delta)) / (
            2 * delta
        )
        assert abs(second) < 0.002


def test_blade_and_upstream_mapping_are_unchanged_by_pinching(pinched):
    mapping = pinched.meridional_channel
    for eta in np.linspace(0.0, 1.0, 9):
        source = pinched.geometry.section(float(eta))
        for side in ("plus", "minus"):
            chart = getattr(source, side + "_chart")
            np.testing.assert_allclose(
                mapping.map_points(-mapping.reference_radius * chart[:, ::-1], eta),
                getattr(source, side) * 1000,
                atol=2e-10,
                rtol=0,
            )
        u = np.linspace(
            source.mapping.channel_u_bounds[0] - 0.05,
            source.mapping.channel_u_bounds[1],
            31,
        )
        np.testing.assert_allclose(
            mapping.meridional_points(u, eta),
            source.mapping.point(u)[:, ::-1] * 1000,
            atol=2e-10,
            rtol=0,
        )


def test_physical_and_conformal_maps_include_pinch_and_diffuser(pinched):
    mapping = pinched.meridional_channel
    for eta in (0.0, 0.5, 1.0):
        section = mapping.downstream.section(eta)
        radius = np.linspace(section.r0, mapping.downstream.outlet_radius, 401)
        prime = section.prime_at_radius(radius)
        u = mapping.parameter_from_prime(prime, eta)
        mapped = mapping.meridional_points(u, eta)
        np.testing.assert_allclose(mapped[:, 0], radius * 1000, atol=5e-8, rtol=0)
        np.testing.assert_allclose(
            mapping.prime_from_parameter(u, eta), prime, atol=1e-10, rtol=0
        )
        distance = mapping.physical_distance_from_prime(prime, eta)
        assert np.all(np.diff(distance) > 0)
        assert distance[-1] - distance[0] >= (radius[-1] - radius[0]) * 1000 - 1e-10
    interfaces = mapping.domain_interfaces()
    np.testing.assert_allclose(
        np.diff([item["radius_mm"] for item in interfaces]), [30, 60], atol=1e-10
    )


def test_bowed_blade_footprint_cannot_move_physical_outlet():
    config = deepcopy(default_config())
    config["blade_edges"].update(
        trailing_hub=0.71, trailing_shroud=1.0, trailing_bow=-0.095
    )
    config["rake"]["angle_deg"] = 5.0
    design = build_design(
        config, options={"interspace_length_mm": 15.0, "diffuser_length_mm": 40.0}
    )
    mapping = design.meridional_channel
    radius = config["dimensions"]["outlet_radius"] * 1000 + 55.0
    for eta in (0.0, 0.25, 0.5, 0.75, 1.0):
        _, curves = design.section(eta)
        xyz = mapping.map_points(curves["outlet"], eta)
        np.testing.assert_allclose(
            np.linalg.norm(xyz[:, :2], axis=1), radius, atol=1e-9, rtol=0
        )
