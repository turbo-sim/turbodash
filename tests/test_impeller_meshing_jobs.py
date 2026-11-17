"""Background meshes cannot be mistaken for an edited impeller design."""

from copy import deepcopy
import json
from types import SimpleNamespace

import pytest
from dash import no_update

from turbodash.apps.app_impeller import model
from turbodash.apps.app_impeller import meshing
from turbodash.apps.shared import mesh_jobs
from turbodash.geometry.impeller.config import config_fingerprint


@pytest.fixture
def accepted():
    config = model.default_config()
    return {"config": config, "revision": 3, "fingerprint": config_fingerprint(config)}


def test_revision_and_content_must_match_before_mesh_submission(accepted):
    assert meshing.current_geometry(accepted, 3) == accepted["config"]
    with pytest.raises(ValueError, match="valid"):
        meshing.current_geometry(accepted, 4)
    changed = deepcopy(accepted)
    changed["config"]["blade_count"] += 1
    with pytest.raises(ValueError, match="inconsistent"):
        meshing.current_geometry(changed, 3)


def test_edit_keeps_running_job_cancellable_but_not_current(accepted, monkeypatch):
    monkeypatch.setattr(meshing, "mesh_identity", lambda *args: "new-design")
    handle = {"id": "previous", "fingerprint": "old-design"}
    jobs = SimpleNamespace(
        job_status=lambda _: {"state": "running", "message": "Meshing"}
    )
    result, status, disabled, current = meshing.advance(
        "edit", accepted, 3, {}, handle, jobs=jobs
    )
    assert result == handle and not disabled and not current
    assert "changed" in status["stale_reason"]


def test_completed_older_mesh_never_becomes_current(accepted, monkeypatch):
    monkeypatch.setattr(meshing, "mesh_identity", lambda *args: "new-design")
    handle = {"id": "previous", "fingerprint": "old-design"}
    jobs = SimpleNamespace(
        job_status=lambda _: {"state": "complete", "message": "Done"}
    )
    result, status, disabled, current = meshing.advance(
        "poll", accepted, 3, {}, handle, jobs=jobs
    )
    assert result == handle and disabled and not current
    assert status["state"] == "complete" and status["stale_reason"]


def test_only_explicit_generate_launches_worker(accepted, monkeypatch):
    calls = []
    monkeypatch.setattr(meshing, "mesh_identity", lambda *args: "current-design")
    handle = {"id": "new", "fingerprint": "current-design"}
    jobs = SimpleNamespace(
        start_impeller_job=lambda *args: calls.append(args) or handle
    )
    assert (
        meshing.advance("edit", accepted, 3, {}, None, jobs=jobs)[1]["state"] == "idle"
    )
    assert not calls
    result = meshing.advance("generate", accepted, 3, {}, None, jobs=jobs)
    assert result == (
        handle,
        {
            "state": "running",
            "message": "Starting midspan mesh worker...",
            "fraction": 0.0,
        },
        False,
        True,
    )
    assert len(calls) == 1


def test_invalid_draft_cannot_start_mesh(accepted):
    jobs = SimpleNamespace(
        start_impeller_job=lambda *args: pytest.fail("Invalid mesh launched")
    )
    result = meshing.advance("generate", accepted, 4, {}, None, jobs=jobs)
    assert result[1]["state"] == "failed" and not result[3]


def test_unused_mesh_pane_publishes_nothing_during_pending_and_accepted_edits(
    accepted, monkeypatch
):
    def unexpected(*args, **kwargs):
        pytest.fail("An idle geometry edit must not calculate a mesh identity or inspect jobs")

    monkeypatch.setattr(meshing, "current_geometry", unexpected)
    jobs = SimpleNamespace(job_status=unexpected, start_impeller_job=unexpected)
    for status in (None, {
        "state": "idle",
        "message": "Select Generate mesh to mesh the current impeller.",
    }):
        for revision in (4, 3):
            updates = meshing.managed_updates(
                "edit", accepted, revision, {"span_layers": 17},
                None, status, True, False, jobs=jobs,
            )
            assert all(value is no_update for value in updates)


def test_unused_mesh_submission_error_clears_once_on_next_edit(accepted):
    failed = {"state": "failed", "message": "Worker could not start"}
    updates = meshing.managed_updates(
        "edit", accepted, 4, {}, None, failed, True, False,
    )
    assert updates[0] is no_update and updates[2] is no_update and updates[3] is no_update
    assert updates[1]["state"] == "idle"
    assert "Worker" not in updates[1]["message"]
    repeated = meshing.managed_updates(
        "edit", accepted, 3, {}, None, updates[1], True, False,
    )
    assert all(value is no_update for value in repeated)


def test_existing_mesh_edit_still_invalidates_without_republishing_job(accepted, monkeypatch):
    monkeypatch.setattr(meshing, "mesh_identity", lambda *args: "new-design")
    handle = {"id": "previous", "fingerprint": "old-design"}
    status = {"state": "complete", "message": "Done"}
    jobs = SimpleNamespace(job_status=lambda _: dict(status))
    updates = meshing.managed_updates(
        "edit", accepted, 3, {}, handle, status, True, True, jobs=jobs,
    )
    assert updates[0] is no_update
    assert updates[1]["state"] == "complete" and updates[1]["stale_reason"]
    assert updates[2] is no_update
    assert updates[3] is False


def test_running_mesh_poll_and_invalidation_keep_worker_observable(accepted, monkeypatch):
    monkeypatch.setattr(meshing, "mesh_identity", lambda *args: "current-design")
    handle = {"id": "worker", "fingerprint": "current-design"}
    previous = {"state": "running", "message": "Meshing", "fraction": 0.2}
    status = {**previous, "fraction": 0.4}
    jobs = SimpleNamespace(job_status=lambda _: dict(status))
    updates = meshing.managed_updates(
        "poll", accepted, 3, {}, handle, previous, False, True, jobs=jobs,
    )
    assert updates[0] is no_update and updates[1] == status
    assert updates[2] is no_update and updates[3] is no_update
    unchanged = meshing.managed_updates(
        "poll", accepted, 3, {}, handle, status, False, True, jobs=jobs,
    )
    assert all(value is no_update for value in unchanged)
    pending = meshing.managed_updates(
        "edit", accepted, 4, {}, handle, status, False, True, jobs=jobs,
    )
    assert pending[0] is no_update and pending[2] is no_update
    assert pending[1]["state"] == "running" and pending[1]["stale_reason"]
    assert pending[3] is False


def test_impeller_job_identity_separates_turbine_backend(accepted):
    assert mesh_jobs.impeller_fingerprint(accepted["config"]) != mesh_jobs.fingerprint(
        accepted["config"]
    )


def test_browser_numeric_roundtrip_preserves_geometry_identity(accepted):
    def javascript_numbers(value):
        if isinstance(value, dict):
            return {key: javascript_numbers(item) for key, item in value.items()}
        if isinstance(value, list):
            return [javascript_numbers(item) for item in value]
        return int(value) if isinstance(value, float) and value.is_integer() else value

    browser = javascript_numbers(accepted)
    assert meshing.current_geometry(browser, 3) == accepted["config"]


def test_atomic_status_retries_temporary_windows_reader_lock(tmp_path, monkeypatch):
    from pathlib import Path

    replace = Path.replace
    attempts = []

    def temporarily_locked(source, destination):
        attempts.append(destination)
        if len(attempts) < 3:
            raise PermissionError("Windows sharing violation")
        return replace(source, destination)

    monkeypatch.setattr(Path, "replace", temporarily_locked)
    monkeypatch.setattr(mesh_jobs.time, "sleep", lambda _: None)
    target = tmp_path / "status.json"
    mesh_jobs._write_json(target, {"state": "complete"})
    assert len(attempts) == 3
    assert json.loads(target.read_text()) == {"state": "complete"}


def test_shared_worker_dispatches_impeller_without_turbine_adapter(
    tmp_path, monkeypatch
):
    from turbodash.geometry.impeller import meshing as backend

    request = {
        "results": {"test": True},
        "row": "impeller",
        "stage_index": 0,
        "options": {"span_layers": 4},
    }
    path = tmp_path / "request.json"
    path.write_text(json.dumps(request), encoding="utf-8")
    calls = []

    def generate(config, folder, *, options, progress, reference_cache):
        calls.append((config, folder, options, reference_cache))
        progress("Sweeping real sections", 0.5)
        return {"cells": 42, "backend": "impeller"}

    monkeypatch.setattr(backend, "generate_mesh", generate)
    mesh_jobs._run_worker(path)
    assert calls == [(
        request["results"], tmp_path.resolve(), request["options"],
        mesh_jobs.CACHE_ROOT / "_impeller_references",
    )]
    assert json.loads((tmp_path / "status.json").read_text())["state"] == "complete"
    assert json.loads((tmp_path / "manifest.json").read_text())["backend"] == "impeller"
