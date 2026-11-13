"""New geometry must match immutable arrays generated from the archived old API.

These tests only read references. A missing/tampered artifact fails loudly;
running pytest never creates or refreshes a reference.
"""
import importlib.util
from pathlib import Path

import numpy as np
import pytest

import turbodash.geometry.impeller as api

_path = Path(__file__).resolve().parents[1] / "development/impeller/benchmark/reference_tools.py"
_spec = importlib.util.spec_from_file_location("impeller_reference_tools", _path)
reference = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(reference)


@pytest.fixture(scope="module")
def frozen_manifest():
    return reference.load_manifest()


@pytest.mark.parametrize("name", ["default", "positive_rake", "negative_rake", "free_stacking", "channel_footprint", "varied_sections", "multi_span", "wall_displacement", "alternate_numerics"])
@pytest.mark.parametrize("cache_mode", ["uncached", "cold_cache", "warm_cache"])
def test_geometry_matches_pristine_reference(name, cache_mode, frozen_manifest):
    case = next(c for c in frozen_manifest["cases"] if c["name"] == name)
    if cache_mode == "cold_cache":
        api.clear_geometry_cache()
    elif cache_mode == "warm_cache":
        api.build_impeller(case["config"])
    geometry = api.build_impeller(case["config"], use_cache=cache_mode != "uncached")
    with np.load(reference.REFERENCE / case["array_file"], allow_pickle=False) as expected:
        reference.compare_arrays(reference.evaluated_arrays(api, geometry), dict(expected))


def test_reference_archive_is_pinned(frozen_manifest):
    assert frozen_manifest["archive_sha256"] == reference.ARCHIVE_SHA256
    assert frozen_manifest["commit"] == reference.REFERENCE_COMMIT
    assert all(case["checks"] for case in frozen_manifest["cases"])


def test_probe_query_matches_actual_full_section(frozen_manifest):
    """Catch a harness query's last point being mistaken for the physical TE."""
    config = next(c["config"] for c in frozen_manifest["cases"] if c["name"] == "default")
    geometry = api.build_impeller(config)
    indices = np.searchsorted(geometry.u, reference.PROBE_U)
    full = geometry.section(0.53)
    queried = reference._section_at(api, geometry, 0.53, geometry.u[indices])
    for name in ("plus", "minus", "camber", "beta", "theta", "target_thickness_m", "measured_thickness_m"):
        np.testing.assert_allclose(getattr(queried, name), getattr(full, name)[indices], rtol=1e-12, atol=1e-13, err_msg=name)


def test_frozen_dependencies_ignore_later_optional_modules(frozen_manifest):
    pinned = frozen_manifest["shared_dependencies"]
    assert reference.shared_hashes(pinned) == pinned
    added = set(reference.shared_hashes()) - set(pinned)
    assert "turbodash/geometry/blade_parametrization/thickness_models.py" in added
    assert "turbodash/geometry/blade_parametrization/edges.py" in added


def test_frozen_dependency_changes_still_fail(monkeypatch, frozen_manifest):
    pinned_path = reference.ROOT / next(iter(frozen_manifest["shared_dependencies"]))
    original_sha256 = reference.sha256

    def tampered_sha256(path):
        return "0" * 64 if Path(path) == pinned_path else original_sha256(path)

    monkeypatch.setattr(reference, "sha256", tampered_sha256)
    with pytest.raises(AssertionError, match="Shared scalar dependencies changed"):
        reference.load_manifest()


def test_frozen_dependency_paths_stay_within_scalar_package():
    with pytest.raises(AssertionError, match="leaves the scalar package"):
        reference.shared_hashes(["turbodash/geometry/impeller/geometry.py"])
