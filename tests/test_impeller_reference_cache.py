"""Reference reuse follows 2D dependencies and verifies complete immutable bytes."""

import json
import pytest

from turbodash.apps.app_impeller.model import default_config
from turbodash.geometry.impeller.meshing import resolve_options
from turbodash.meshing import reference_cache as cache


@pytest.mark.parametrize(
    "change",
    [
        {"deformation_method": "harmonic"},
        {"span_layers": 40},
        {"endwall_hub_first_height_mm": 0.4},
        {"endwall_linked": False},
        {"endwall_hub_mode": "layers", "endwall_hub_layers": 12},
    ],
)
def test_only_volume_settings_reuse_the_reference(change):
    config = default_config()
    assert cache.fingerprint(config, resolve_options(config)) == cache.fingerprint(
        config, resolve_options(config, change)
    )


@pytest.mark.parametrize(
    "change",
    [
        {"target_size_mm": 10},
        {"first_height_mm": 0.03},
        {"profile_points": 301},
        {"curvature_elements": 30},
        {"inflation_growth": 1.15},
        {"core_quality_optimization": False},
        {"pinch_ratio": 0.8},
    ],
)
def test_reference_settings_invalidate_the_reference(change):
    config = default_config()
    assert cache.fingerprint(config, resolve_options(config)) != cache.fingerprint(
        config, resolve_options(config, change)
    )


def test_geometry_and_backend_policy_invalidate_the_reference(monkeypatch):
    config = default_config()
    options = resolve_options(config)
    before = cache.fingerprint(config, options)
    config["construction"]["splitters"] = True
    assert cache.fingerprint(config, options) != before
    config["construction"]["splitters"] = False
    monkeypatch.setattr(cache, "REFERENCE_REVISION", "next-policy")
    assert cache.fingerprint(config, options) != before


def test_external_optimizer_source_changes_invalidate_only_the_controlled_policy(
    monkeypatch,
):
    config = default_config()
    options = resolve_options(config)
    monkeypatch.setattr(
        cache, "backend_signature", lambda: {"optimizer": "first-source"}
    )
    first = cache.fingerprint(config, options)
    native = cache.fingerprint(
        config, resolve_options(config, {"core_quality_optimization": False})
    )
    monkeypatch.setattr(
        cache, "backend_signature", lambda: {"optimizer": "changed-source"}
    )
    assert cache.fingerprint(config, options) != first
    assert (
        cache.fingerprint(
            config, resolve_options(config, {"core_quality_optimization": False})
        )
        == native
    )


def test_cache_copies_verified_artifacts_and_rejects_partial_or_corrupt_entries(
    tmp_path,
):
    root, source, target = (tmp_path / name for name in ("cache", "source", "target"))
    source.mkdir()
    target.mkdir()
    key = "a" * 64
    assert cache.publish(root, key, source) is False
    for name in cache.FILES:
        (source / name).write_bytes(name.encode())
    assert cache.publish(root, key, source)
    assert cache.restore(root, key, target)["hit"]
    for name in cache.FILES:
        assert (source / name).read_bytes() == (target / name).read_bytes()
        assert (source / name).stat().st_ino != (target / name).stat().st_ino
    (target / cache.FILES[0]).write_bytes(b"changed destination")
    assert cache.restore(root, key, target)["hit"]
    (root / key / cache.FILES[0]).write_bytes(b"corrupt source")
    assert cache.restore(root, key, target) is None
    assert cache.restore(root, "../outside", target) is None
    assert cache.publish(root, "../outside", source) is False
    (root / key / "cache.json").write_text("bad json")
    assert cache.restore(root, key, target) is None
