"""Explicit, non-overwriting capture from the pinned pristine source archive."""
from datetime import datetime, timezone
import argparse
import json
import os
from pathlib import Path
import platform
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
import numpy as np
import scipy
from reference_tools import (
    ARCHIVE_SHA256, FD_STEP, HERE, PROBE_U, PROBE_V, REFERENCE,
    REFERENCE_COMMIT, TOLERANCES, case_configs, evaluated_arrays, frozen_api,
    sha256, shared_hashes, workspace_temporary_directory,
)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=REFERENCE, help="Explicit staging destination; existing artifacts are never overwritten.")
    args = parser.parse_args()
    destination = args.output.resolve()
    destination.mkdir(parents=True, exist_ok=True)
    if (destination / "manifest.json").exists() or list(destination.glob("case_*.npz")):
        raise SystemExit("Reference already exists. Capture never overwrites or implicitly updates a baseline.")
    manifest = {
        "schema_version": 2, "commit": REFERENCE_COMMIT,
        "reference_revision_reason": "Correct off-grid probe anchoring: include physical u=0 and u=1 before evaluating old TE-stacked sections, then select interior queries. Original full-grid arrays were correct; v1 derivative probes were evaluated with their final query treated as TE.",
        "superseded_v1_manifest_sha256": "6dd6bb91fb2d3b381cf3b5b8bac586500e137273cb801342222f4f4698179c83",
        "archive_sha256": ARCHIVE_SHA256,
        "captured_utc": datetime.now(timezone.utc).isoformat(),
        "python": sys.version, "numpy": np.__version__, "scipy": scipy.__version__,
        "platform": platform.platform(), "shared_dependencies": shared_hashes(),
        "probe": {"u": PROBE_U.tolist(), "v": PROBE_V.tolist(), "central_difference_step": FD_STEP,
                  "meaning": "Common off-grid samples and consistent finite-difference surface normals/mean and Gaussian curvature; equivalence check, not a smoothness certificate."},
        "tolerances": TOLERANCES, "cases": [],
    }
    with workspace_temporary_directory("capture") as directory, frozen_api() as old:
        staging = Path(directory)
        for name, config in case_configs(old).items():
            geometry = old.build_impeller(config)  # pristine default includes checks
            arrays = evaluated_arrays(old, geometry)
            filename = "case_" + name + ".npz"
            np.savez_compressed(staging / filename, **arrays)
            manifest["cases"].append({"name": name, "config": geometry.config,
                "array_file": filename, "array_sha256": sha256(staging / filename),
                "shape": list(geometry.plus.shape), "fingerprint": geometry.fingerprint,
                "checks": geometry.diagnostics["intersections_checked"]})
            print(f"Captured {name}: {geometry.plus.shape}", flush=True)
        # Write a complete staging manifest only after every frozen case succeeds.
        (staging / "manifest.json").write_text(json.dumps(manifest, indent=2)+"\n", encoding="utf-8")
        for path in staging.iterdir():
            target = destination / path.name
            if target.exists():
                raise RuntimeError("Refusing to overwrite reference artifact " + str(target))
            os.replace(path, target)
    print("Frozen source, configs, arrays, hashes and probe tolerances captured.")


if __name__ == "__main__":
    main()
