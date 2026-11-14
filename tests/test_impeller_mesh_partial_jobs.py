"""A failed volume must retain the validated 2D reference as a usable result."""

import json
from io import BytesIO
import time
from zipfile import ZipFile

import pytest

from turbodash.apps.shared import mesh_jobs as jobs
from turbodash.apps.app_impeller import meshing as app_mesh


def reference_job(tmp_path, monkeypatch, state="failed"):
    monkeypatch.setattr(jobs, "CACHE_ROOT", tmp_path)
    monkeypatch.setattr(jobs, "_PROCESSES", {})
    handle = {
        "id": "f" * 32,
        "fingerprint": "current",
        "geometry_fingerprint": "geometry",
    }
    folder = tmp_path / handle["id"]
    folder.mkdir()
    jobs._write_json(folder / "identity.json", {**handle, "created": time.time()})
    jobs._write_json(
        folder / "status.json", {"state": state, "message": "Volume rejected"}
    )
    jobs._write_json(
        folder / "manifest.json",
        {
            "stage": "reference",
            "reference_available": True,
            "reference_summary": {"section_cells": 12},
            "volume_error": "Invalid cells",
            "paths": {"reference": "reference_mesh.msh"},
        },
    )
    (folder / "reference_mesh.msh").write_bytes(b"reference")
    (folder / "reference_mesh.npz").write_bytes(b"immutable topology")
    (folder / "README.txt").write_text("Reference mesh", encoding="utf-8")
    return handle, folder


@pytest.mark.parametrize("state", ["running", "failed"])
def test_reference_is_inspectable_before_or_without_volume(
    tmp_path, monkeypatch, state
):
    handle, folder = reference_job(tmp_path, monkeypatch, state)
    status = jobs.job_status(handle)
    assert status["state"] == state
    assert status["reference_available"]
    assert status["manifest"]["reference_summary"]["section_cells"] == 12
    assert app_mesh.completed_directory(handle) == folder


def test_reference_archive_never_exports_failed_volume_files(tmp_path, monkeypatch):
    handle, folder = reference_job(tmp_path, monkeypatch)
    (folder / "reference_report.json").write_text(
        '{"area_ratio": 1.5}', encoding="utf-8"
    )
    (folder / "reference_cell_data.npz").write_bytes(b"validated 2D cell metrics")
    (folder / "volume_data.npz").write_bytes(b"invalid volume")
    (folder / "stator_mesh_3d.msh").write_bytes(b"invalid volume")
    (folder / "browser_surfaces.json").write_text("{}", encoding="utf-8")
    with pytest.raises(ValueError, match="successful mesh"):
        jobs.mesh_archive(handle)
    with ZipFile(BytesIO(jobs.mesh_archive(handle, reference_only=True))) as archive:
        assert "reference_mesh.msh" in archive.namelist()
        assert "reference_report.json" in archive.namelist()
        assert "reference_cell_data.npz" in archive.namelist()
        assert "volume_data.npz" not in archive.namelist()
        assert "stator_mesh_3d.msh" not in archive.namelist()
        assert "browser_surfaces.json" not in archive.namelist()
        assert json.loads(archive.read("manifest.json"))["stage"] == "reference"
        assert b"No 3D volume" in archive.read("README.txt")


def test_worker_failure_preserves_published_reference(tmp_path, monkeypatch):
    from turbodash.geometry.impeller import meshing as backend

    handle, folder = reference_job(tmp_path, monkeypatch, "running")
    jobs._write_json(
        folder / "request.json", {"row": "impeller", "results": {}, "options": {}}
    )
    monkeypatch.setattr(
        backend,
        "generate_mesh",
        lambda *args, **kwargs: (_ for _ in ()).throw(ValueError("3D failed")),
    )
    jobs._run_worker(folder / "request.json")
    status = jobs.job_status(handle)
    assert status["state"] == "failed" and status["reference_available"]
    assert status["manifest"]["reference_summary"]["section_cells"] == 12
