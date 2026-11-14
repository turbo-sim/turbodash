"""The initial Python design survives browser JSON number serialization."""

from copy import deepcopy
from importlib.util import find_spec
import json
from pathlib import Path
import shutil
import subprocess

import pytest

from turbodash.apps.app_impeller import model, profile_view


@pytest.mark.parametrize("include_viewer", [False, True])
def test_initial_python_design_remains_available_for_view_only_span_sampling(include_viewer):
    node = shutil.which("node")
    if not node:
        module = find_spec("playwright")
        candidate = Path(module.origin).parent / "driver/node.exe" if module else None
        node = str(candidate) if candidate and candidate.is_file() else None
    if not node:
        pytest.skip("Node is needed for the browser JSON transport check")
    config = model.default_config()
    config["numerics"].update(streamwise_points=41, spanwise_points=5, integration_points=501)
    config["source"]["transport"] = {"blade_count": 20.0, "zero": -0.0, "enabled": True}
    model.clear_completed_geometry_cache()
    packet = model.evaluate(config, 0, include_viewer=include_viewer)
    assert packet["valid"]
    if include_viewer:
        assert packet["viewer"]["fingerprint"] == packet["fingerprint"]
    else:
        assert "viewer" not in packet
    original = deepcopy(packet["config"])
    result = subprocess.run(
        [node, "-e", "let s='';process.stdin.on('data',c=>s+=c);process.stdin.on('end',()=>process.stdout.write(JSON.stringify(JSON.parse(s))));"],
        input=json.dumps(packet["config"]), text=True, capture_output=True, check=True,
    )
    browser_config = json.loads(result.stdout)
    assert type(browser_config["source"]["transport"]["blade_count"]) is int
    assert type(original["source"]["transport"]["blade_count"]) is float
    # No second validate_config/preview request primes a browser-spelled alias.
    selected = profile_view.section_view(browser_config, 0.45, packet["fingerprint"])
    assert selected["span"] == 0.45
    assert selected["fingerprint"] == packet["fingerprint"]
    assert packet["config"] == original
    assert type(packet["config"]["source"]["transport"]["blade_count"]) is float
    changed = deepcopy(browser_config)
    changed["sections"][0]["thickness"]["maximum_thickness_m"] += 0.001
    with pytest.raises(ValueError, match="Wait for the current geometry"):
        profile_view.section_view(changed, 0.45)
    changed = deepcopy(browser_config)
    changed["source"]["transport"]["note"] = "different metadata"
    with pytest.raises(ValueError, match="Wait for the current geometry"):
        profile_view.section_view(changed, 0.45)


def test_transport_cache_key_preserves_boolean_and_large_integer_identity():
    assert model._completed_key({"source": {"value": True}}) != model._completed_key({"source": {"value": 1}})
    large = 2**60 + 1
    assert model._completed_key({"source": {"value": large}}) != model._completed_key({"source": {"value": float(large)}})


def test_optional_display_failure_preserves_valid_native_scenes(monkeypatch):
    from turbodash.apps.app_impeller import viewer

    def failed_display(*args, **kwargs):
        raise ValueError("Could not sample this display surface")

    monkeypatch.setattr(viewer, "payload", failed_display)
    packet = model.evaluate(model.default_config(), 13, include_viewer=True)
    assert packet["valid"]
    assert packet["plots"]["profiles"]["fingerprint"] == packet["fingerprint"]
    assert packet["meridional"]["revision"] == 13
    assert packet["viewer_error"] == "Could not sample this display surface"
    assert "viewer" not in packet
