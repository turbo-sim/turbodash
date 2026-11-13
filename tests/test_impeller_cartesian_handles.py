"""Cartesian arm lengths remain independent from tangent angle and chord."""

from copy import deepcopy

import numpy as np
import pytest

from turbodash.apps.app_impeller import model, wall_handles, walls
from turbodash.geometry.impeller import (
    MeanlineDimensions,
    MeridionalChannel,
    WallShape,
    load_config,
)


def test_app_starts_with_cubic_and_explicit_lengths():
    config = model.default_config()
    assert config["meridional_family"] == "cubic_bezier"
    assert config["disk"]["nose_length_m"] == 0.09
    assert config["disk"]["nose_tip_radius_m"] == 0.28
    assert config["disk"]["bore_radius_m"] == 0
    for name in ("hub", "shroud"):
        for end in ("inlet", "outlet"):
            assert config[name][f"{end}_tangent_length_m"] > 0


@pytest.mark.parametrize("family", ["cubic_bezier", "quintic_bezier", "smooth_bezier"])
@pytest.mark.parametrize("angle", [0, 40, 120, 210])
def test_angle_rotation_preserves_entered_and_actual_cartesian_distance(family, angle):
    config = model.default_config()
    config["meridional_family"] = family
    config["hub"]["inlet_tangent_length_m"] = 0.031234567891
    handle = next(
        h for h in wall_handles.descriptors(config)["hub"] if h.get("end") == "inlet"
    )
    changed = wall_handles.edit(
        config,
        "hub",
        handle["index"],
        handle["position"],
        mode="angle",
        angle_deg=angle,
    )
    actual = next(
        h for h in wall_handles.descriptors(changed)["hub"] if h.get("end") == "inlet"
    )
    assert (
        changed["hub"]["inlet_tangent_length_m"]
        == config["hub"]["inlet_tangent_length_m"]
    )
    assert actual["value"] == 31.234567891
    assert np.linalg.norm(
        np.array(actual["position"]) - actual["pivot"]
    ) == pytest.approx(31.234567891)
    direction = (np.array(actual["position"]) - actual["pivot"]) / actual["value"]
    np.testing.assert_allclose(
        direction, [np.cos(np.deg2rad(angle)), np.sin(np.deg2rad(angle))], atol=1e-14
    )


def test_dimension_changes_do_not_redefine_entered_lengths():
    config = model.default_config()
    before = deepcopy(config["hub"])
    point = next(
        h for h in wall_handles.descriptors(config)["hub"] if h["kind"] == "axial"
    )
    changed = wall_handles.edit(
        config, "hub", point["index"], np.array(point["position"]) + [25, 0]
    )
    assert changed["hub"] == before
    for handle in wall_handles.descriptors(changed)["hub"]:
        if handle["kind"] == "tangent":
            assert np.linalg.norm(
                np.array(handle["position"]) - handle["pivot"]
            ) == pytest.approx(handle["value"])


@pytest.mark.parametrize("family", ["cubic_bezier", "quintic_bezier", "smooth_bezier"])
@pytest.mark.parametrize("angle", [0, 180])
def test_loading_legacy_file_promotes_actual_distances_without_changing_curve(angle, family):
    config = load_config(model.DEFAULT_CASE)
    config["meridional_family"] = family
    config["hub"]["inlet_angle_deg"] = angle
    original = deepcopy(config)
    channel = MeridionalChannel(
        MeanlineDimensions(**config["dimensions"]),
        WallShape(**config["hub"]),
        WallShape(**config["shroud"]),
        family=family,
    )
    promoted, actual, _, _ = walls._ChannelModel.build_geometry(config)
    assert config == original
    for name in ("hub", "shroud"):
        np.testing.assert_allclose(
            getattr(channel, name).point(np.linspace(0, 1, 91)),
            getattr(actual, name).point(np.linspace(0, 1, 91)),
            atol=2e-16,
        )
    assert all(
        key in promoted["hub"]
        for key in ["inlet_tangent_length_m", "outlet_tangent_length_m"]
    )
    if angle == 180:
        assert promoted["hub"]["inlet_angle_deg"] == 360


def test_explicit_path_keeps_saved_family():
    config = model.default_config(model.DEFAULT_CASE)
    assert config.get("meridional_family", "smooth_bezier") == "smooth_bezier"
    source = load_config(model.DEFAULT_CASE)
    assert config["disk"] == source["disk"]
