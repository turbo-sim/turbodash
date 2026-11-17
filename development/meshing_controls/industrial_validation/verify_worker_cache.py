"""Exercise the actual app subprocess/cache route without opening the web app."""

from pathlib import Path
import json
import os
import sys
import tempfile
import time

ROOT = Path(__file__).resolve().parents[3]
OUT = ROOT / "build/impeller_cfd_validation"
private = OUT / "worker_temp"
private.mkdir(exist_ok=True)
os.environ.update(TEMP=str(private), TMP=str(private))
tempfile.tempdir = str(private)
sys.path.insert(0, str(ROOT))

from turbodash.apps.shared import mesh_jobs
from turbodash.geometry.impeller.meshing import resolve_options
from turbodash.meshing.reference_cache import publish, fingerprint


def main():
    cold = OUT / "main_level_0_cold_changed_3d"
    inputs = json.loads((cold / "study_inputs.json").read_text(encoding="utf-8"))
    config, options = inputs["config"], inputs["options"]
    key = fingerprint(config, resolve_options(config, options))
    assert mesh_jobs.CACHE_ROOT.is_relative_to(private)
    publish(mesh_jobs.CACHE_ROOT / "_impeller_references", key, cold)
    handle = mesh_jobs.start_impeller_job(config, options=options)
    started = time.perf_counter()
    while True:
        status = mesh_jobs.job_status(handle)
        if status["state"] != "running":
            break
        if time.perf_counter() - started > 180:
            raise TimeoutError("App cache worker exceeded the check budget")
        time.sleep(0.5)
    assert status["state"] == "complete", status
    assert status["manifest"]["reference_cache"]["hit"] is True
    folder = mesh_jobs.job_directory(handle)
    import numpy as np

    exact = {}
    for filename in ("reference_mesh.npz", "volume_data.npz", "spanwise_grid.npz"):
        with np.load(cold / filename) as a, np.load(folder / filename) as b:
            exact[filename] = set(a.files) == set(b.files) and all(
                np.array_equal(a[k], b[k]) for k in a.files
            )
    assert all(exact.values()), exact
    record = {
        "job": handle,
        "directory": str(folder),
        "reference_cache": status["manifest"]["reference_cache"],
        "timings": status["manifest"]["timings"],
        "all_arrays_exact": exact,
    }
    (OUT / "worker_cache_verification.json").write_text(
        json.dumps(record, indent=2), encoding="utf-8"
    )
    print(
        json.dumps(
            {"actual_app_worker_cache_hit": True, "all_arrays_exact": exact}, indent=2
        )
    )


if __name__ == "__main__":
    main()
