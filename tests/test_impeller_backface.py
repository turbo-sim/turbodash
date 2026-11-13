"""Dimension-driven backface equations, solid volume and permissive editing."""

from copy import deepcopy
from pathlib import Path
from types import SimpleNamespace

import numpy as np
from numpy.testing import assert_allclose, assert_array_equal
import pytest

from turbodash.geometry.impeller import build_impeller, load_config, normalize_config
from turbodash.geometry.impeller.backface import backface_scene
from turbodash.geometry.impeller.disk import build_disk


def context():
    return {
        "front_boundary_zr_m": [[0.0, 1.0], [2.0, 2.0]],
        "hub_reference_z_m": 2.0,
        "legacy_reference_z_m": 2.0,
        "outer_radius_m": 2.0,
        "bore_radius_m": 0.4,
        "hub_start_z_m": 0.0,
        "nose_active": False,
        "resolved_rim_thickness_m": 0.3,
    }


def linear_hub_result():
    mapper = SimpleNamespace(
        channel_prime_bounds=(0.0, 1.0),
        from_prime=lambda u: np.column_stack((2 * np.asarray(u), 1 + np.asarray(u))),
        u_from_prime=lambda u: np.asarray(u),
        derivative=lambda u: np.broadcast_to(np.array([2.0, 1.0]), np.shape(u) + (2,)),
    )
    root = np.array([[0.0, 0.0], [1.0, 0.0]])
    return SimpleNamespace(
        v=np.array([0.0, 1.0]),
        sections=[SimpleNamespace(plus_chart=root, minus_chart=root.copy())],
        mapping=SimpleNamespace(section=lambda v: mapper),
        channel=SimpleNamespace(
            dimensions=SimpleNamespace(outlet_width=0.2, outlet_radius=2.0)
        ),
    )


def test_derived_quintic_coefficients_match_equation_and_flat_end_tangents():
    settings = dict(
        back_thickness_m=0.3,
        backface_center_depth_m=0.7,
        backface_transition_radius_m=1.5,
    )
    packet = backface_scene(settings, context(), samples=33)
    controls = np.asarray(packet["backface_control_points_zr_m"])
    assert_allclose(controls[:3, 0], 2.3)
    assert_allclose(controls[3:, 0], 2.7)
    assert_allclose(controls[:, 1], np.linspace(1.5, 0.4, 6))
    assert_allclose(5 * np.diff(controls, axis=0)[[0, -1], 0], 0)
    assert_allclose(20 * np.diff(controls, n=2, axis=0)[[0, -1], 0], 0)
    back = np.asarray(packet["backface_profile_zr_m"])
    t = np.linspace(0, 1, 33)
    expected = np.column_stack(
        (2.3 + 0.4 * (10 * t**3 - 15 * t**4 + 6 * t**5), 1.5 - 1.1 * t)
    )
    assert_allclose(back[1:], expected, atol=2e-15)
    assert_allclose(back[0], [2.3, 2])
    assert packet["backface_center_z_m"] == 2.7
    assert packet["back_face_z_m"] == 2.3


def test_shaped_reference_uses_actual_outlet_and_legacy_uses_maximum_hub():
    source = context()
    source["legacy_reference_z_m"] = 2.5
    flat = backface_scene({"back_thickness_m": 0.3}, source)
    shaped = backface_scene(
        {"back_thickness_m": 0.3, "backface_center_depth_m": 0.7}, source
    )
    assert flat["backface_kind"] == "flat"
    assert flat["back_face_z_m"] == 2.8
    assert shaped["backface_reference_z_m"] == 2
    assert shaped["back_face_z_m"] == 2.3
    assert shaped["backface_transition_radius_m"] == 1


def test_scene_uses_cached_front_without_mutating_inputs_or_aliasing_context():
    source, settings = context(), {"backface_center_depth_m": 0.7}
    saved = deepcopy(source)
    packet = backface_scene(settings, source)
    assert source == saved
    assert settings == {"backface_center_depth_m": 0.7}
    packet["backface_context"]["front_boundary_zr_m"][0][0] = 100
    assert source == saved
    assert packet["back_thickness_m"] == 0.3
    assert packet["backface_transition_radius_m"] == 1


def test_revolved_shaped_disk_matches_independent_analytic_volume():
    count, bore, rim, centre, transition = 32, 0.4, 0.3, 0.7, 1.5
    disk = build_disk(
        linear_hub_result(),
        bore_radius_m=bore,
        back_thickness_m=rim,
        backface_center_depth_m=centre,
        backface_transition_radius_m=transition,
        stream_samples=257,
        angular_samples=count,
    )
    planar = np.pi * (2 * (1 + 2 + 4) / 3 + rim * 4 - (2 + rim) * bore**2)
    width = transition - bore
    extra = 2 * np.pi * (centre - rim) * width * (transition / 2 - 5 * width / 14)
    polygon_factor = np.sin(2 * np.pi / count) / (2 * np.pi / count)
    assert disk.mesh.signed_volume == pytest.approx(
        (planar + extra) * polygon_factor, rel=3e-7
    )
    assert disk.mesh.validate(closed=True, positive_volume=True)["closed"]
    assert disk.metadata["backface_kind"] == "quintic_smoothstep"
    assert set(disk.face_regions) == {0, 1, 2, 3, 4}
    assert len(disk.metadata["profile_edge_regions"]) == len(disk.profile_zr)


@pytest.mark.parametrize(
    "rim,centre,transition",
    [
        (0, -0.2, 0.4),
        (-0.1, -0.2, 0),
        (0.3, 5.0, 3.0),
        (0.3, 0.1, -1.0),
        (0.3, 0.7, 2.0),
    ],
)
def test_finite_reversed_and_folded_backfaces_remain_editable(rim, centre, transition):
    disk = build_disk(
        linear_hub_result(),
        bore_radius_m=0.4,
        back_thickness_m=rim,
        backface_center_depth_m=centre,
        backface_transition_radius_m=transition,
        stream_samples=17,
        angular_samples=16,
        validate_geometry=False,
    )
    assert np.isfinite(disk.profile_zr).all()
    assert np.isfinite(disk.mesh.vertices).all()
    assert disk.metadata["back_thickness_m"] == rim
    assert disk.metadata["backface_center_depth_m"] == centre
    assert disk.metadata["backface_transition_radius_m"] == transition
    assert disk.metadata["geometry_validated"] is False


def test_disk_configuration_roundtrip_and_aerodynamic_independence():
    source = load_config(
        Path(__file__).parents[1]
        / "development/impeller/examples/reversible_impeller_zero_rake.yaml"
    )
    source["numerics"].update(
        streamwise_points=41, spanwise_points=3, integration_points=301
    )
    original = build_impeller(source)
    shaped = deepcopy(source)
    shaped["disk"].update(
        back_thickness_m=0.01,
        backface_center_depth_m=0.035,
        backface_transition_radius_m=0.15,
    )
    candidate = normalize_config(shaped)
    assert normalize_config(candidate) == candidate
    changed = build_impeller(candidate)
    for name in ("u", "v", "plus", "minus", "camber"):
        assert_array_equal(getattr(changed, name), getattr(original, name))
    assert changed.fingerprint != original.fingerprint
    disk = build_disk(changed, stream_samples=81, angular_samples=32)
    assert disk.mesh.validate(closed=True, positive_volume=True)["closed"]


@pytest.mark.parametrize(
    "name,value",
    [
        ("backface_center_depth_m", np.nan),
        ("backface_transition_radius_m", np.inf),
        ("backface_center_depth_m", True),
    ],
)
def test_nonfinite_and_boolean_backface_values_are_numerical_errors(name, value):
    with pytest.raises(ValueError, match=name):
        backface_scene({name: value}, context())
