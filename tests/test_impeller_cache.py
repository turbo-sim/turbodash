"""Preparation reuse must never reuse design laws or leak mutable snapshots."""

from copy import deepcopy
from pathlib import Path

import numpy as np
import pytest

from turbodash.geometry.impeller import (
    build_impeller,
    clear_geometry_cache,
    geometry_cache_info,
    load_config,
)


@pytest.fixture(autouse=True)
def empty_cache():
    clear_geometry_cache()
    yield
    clear_geometry_cache()


@pytest.fixture
def config():
    result = load_config(
        Path(__file__).parents[1]
        / "development/impeller/examples/reversible_impeller_zero_rake.yaml"
    )
    result["numerics"].update(
        streamwise_points=61, spanwise_points=5, integration_points=501
    )
    return result


def test_blade_law_edits_reuse_preparation_but_rebuild_geometry(config):
    initial = build_impeller(config)
    changed = deepcopy(config)
    changed["rake"]["angle_deg"] = 8.0
    changed["sections"][-1]["camberline"]["outlet_metal_angle_deg"] -= 7.0
    changed["sections"][0]["thickness"]["maximum_thickness_m"] *= 1.1
    result = build_impeller(changed)
    assert geometry_cache_info().hits == 1
    assert geometry_cache_info().misses == 1
    uncached = build_impeller(changed, use_cache=False)
    for field in ("plus", "minus", "camber"):
        np.testing.assert_allclose(
            getattr(result, field), getattr(uncached, field), rtol=0, atol=1e-14
        )
    assert np.max(np.abs(result.plus - initial.plus)) > 1e-4
    assert result.config == changed
    assert result.fingerprint != initial.fingerprint
    assert (
        max(
            abs(
                np.array(result.diagnostics["rake"]["measured_angle_deg_by_interval"])
                - 8
            )
        )
        < 1e-9
    )


@pytest.mark.parametrize(
    "edit",
    [
        "dimensions",
        "hub",
        "shroud",
        "control_point_displacements",
        "blade_edges",
        "integration",
        "spans",
        "middle_span",
    ],
)
def test_mapping_dependencies_invalidate_cache(config, edit):
    baseline = build_impeller(config)
    changed = deepcopy(config)
    if edit == "dimensions":
        changed["dimensions"]["outlet_radius"] *= 1.01
    elif edit in ("hub", "shroud"):
        changed[edit]["bow"] += 0.001
    elif edit == "control_point_displacements":
        changed[edit] = {"hub": {2: [0.001, 0.001]}}
    elif edit == "blade_edges":
        changed[edit]["leading_shroud"] = 0.01
    elif edit == "integration":
        changed["numerics"]["integration_points"] = 601
    elif edit == "spans":
        changed["numerics"]["spanwise_points"] = 7
    else:
        middle = deepcopy(changed["sections"][0])
        middle["v"] = 0.43
        changed["sections"].insert(1, middle)
    actual = build_impeller(changed)
    assert geometry_cache_info().misses == 2
    expected = build_impeller(changed, use_cache=False)
    np.testing.assert_allclose(actual.plus, expected.plus, rtol=0, atol=1e-14)
    assert actual.fingerprint != baseline.fingerprint


def test_metadata_disk_count_and_output_grid_do_not_invalidate_meridional_maps(config):
    build_impeller(config)
    changed = deepcopy(config)
    changed["name"] = "renamed"
    changed["source"]["note"] = "new description"
    changed["disk"]["nose_length_m"] *= 1.1
    changed["blade_count"] += 1
    changed["numerics"]["streamwise_points"] += 20
    geometry = build_impeller(changed)
    assert geometry_cache_info().hits == 1
    assert geometry_cache_info().misses == 1
    assert geometry.blade_count == changed["blade_count"]
    assert geometry.config == changed


def test_mutable_result_does_not_poison_cache_or_other_designs(config):
    first = build_impeller(config)
    expected = first.section(0.413).plus.copy()
    second = build_impeller(config)
    first.plus[:] = -123
    first.channel.hub._control[:] = -999
    first.mapping.section(0)._inverse.c[:] = -456
    first.mapping.section(0.413)._prime.c[:] = -789
    first.config["sections"][0]["camberline"]["outlet_metal_angle_deg"] += 5
    third = build_impeller(config)
    for result in (second, third):
        np.testing.assert_allclose(
            result.section(0.413).plus, expected, rtol=0, atol=1e-14
        )
        assert result.mapping is not first.mapping
        assert result.channel is not first.channel
        assert not np.shares_memory(
            result.mapping.section(0)._inverse.c, first.mapping.section(0)._inverse.c
        )
        assert result.mapping.section(0)._mapping is result.mapping


def test_cache_remains_bounded_and_clearable(config):
    for index in range(7):
        changed = deepcopy(config)
        changed["hub"]["bow"] += index * 0.0001
        build_impeller(changed)
    assert geometry_cache_info().currsize == geometry_cache_info().maxsize == 4
    clear_geometry_cache()
    assert geometry_cache_info().currsize == geometry_cache_info().hits == 0


def test_cached_path_accepts_folded_channels_without_blade_checks(config, monkeypatch):
    import turbodash.geometry.blade_parametrization.geometry as shared_kernel

    def not_called(*args, **kwargs):
        raise AssertionError("automatic blade collision check")

    monkeypatch.setattr(shared_kernel, "curves_intersect", not_called)
    result = build_impeller(config)
    result.section(0.413)
    assert not result.diagnostics["warnings"]
    folded = deepcopy(config)
    folded["hub"]["bow"] = 10
    changed = build_impeller(folded)
    cached = build_impeller(folded)
    assert np.isfinite(changed.plus).all()
    np.testing.assert_array_equal(cached.plus, changed.plus)
    invalid = deepcopy(config)
    invalid["hub"]["bow"] = np.nan
    with pytest.raises(ValueError, match="finite"):
        build_impeller(invalid)
