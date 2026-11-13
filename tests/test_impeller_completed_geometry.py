"""Completed edits share one Python blade/disk calculation across app outputs."""

from copy import deepcopy

import numpy as np
import pytest

from turbodash.apps.app_impeller import model


@pytest.fixture
def counted_builds(monkeypatch):
    model.clear_completed_geometry_cache()
    counts = {"blade": 0, "disk": 0}
    blade, disk = model.build_impeller, model.build_disk

    def build_blade(*args, **kwargs):
        counts["blade"] += 1
        return blade(*args, **kwargs)

    def build_disk(*args, **kwargs):
        counts["disk"] += 1
        return disk(*args, **kwargs)

    monkeypatch.setattr(model, "build_impeller", build_blade)
    monkeypatch.setattr(model, "build_disk", build_disk)
    yield counts
    model.clear_completed_geometry_cache()


def config():
    result = model.default_config()
    result["numerics"].update(
        streamwise_points=61, spanwise_points=5, integration_points=501
    )
    return result


def test_release_plots_and_viewer_share_one_completed_build(counted_builds):
    candidate = config()
    accepted = model.validate_config(candidate)
    plots = model.evaluate(accepted.config, 11, include_viewer=False)
    viewer = model.preview(accepted.config, 11)
    assert plots["valid"] and viewer["valid"]
    assert plots["fingerprint"] == viewer["fingerprint"] == accepted.fingerprint
    assert counted_builds == {"blade": 1, "disk": 1}
    changed = deepcopy(candidate)
    changed["hub"]["inlet_tangent_length_m"] *= 1.01
    assert model.evaluate(changed, 12, include_viewer=False)["valid"]
    assert counted_builds == {"blade": 2, "disk": 2}


def test_completed_templates_are_isolated_from_callers(counted_builds):
    candidate = config()
    first = model.validate_config(candidate)
    plus = first.plus.copy()
    profile = first._app_disk.profile_zr.copy()
    first.plus[:] = -100
    first._app_disk.profile_zr[:] = -100
    first.config["hub"]["bow"] = 123
    second = model.validate_config(candidate)
    np.testing.assert_array_equal(second.plus, plus)
    np.testing.assert_array_equal(second._app_disk.profile_zr, profile)
    assert second.config == candidate
    assert counted_builds == {"blade": 1, "disk": 1}


def test_resolving_automatic_disk_dimensions_does_not_rebuild_blade(counted_builds):
    candidate = config()
    candidate.pop("disk")
    result = model.validate_config(candidate)
    assert all(value is not None for value in result.config["disk"].values())
    assert result.section(0).v == 0
    assert model.preview(result.config, 1)["valid"]
    assert counted_builds == {"blade": 1, "disk": 1}
