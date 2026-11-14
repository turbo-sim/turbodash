"""Time the current Python impeller API with real edits and warm preparation.

Run ``python development/impeller/benchmark_current.py --help`` for options.
Only ``build_impeller`` is timed: configuration loading, imports, warmups,
statistics and output are excluded. No app result cache or renderer is used.
"""

from __future__ import annotations

import argparse
from copy import deepcopy
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import platform
import subprocess
import sys
from time import perf_counter_ns

ROOT = Path(__file__).resolve().parents[2]
sys.dont_write_bytecode = True
sys.path.insert(0, str(ROOT))


def source_hashes(config_path):
    paths = {Path(__file__).resolve(), config_path.resolve()}
    for folder in (
        "turbodash/geometry/impeller",
        "turbodash/geometry/blade_parametrization",
        "turbodash/apps/app_impeller",
    ):
        paths.update((ROOT / folder).rglob("*.py"))
    return {
        str(path.relative_to(ROOT) if path.is_relative_to(ROOT) else path):
        hashlib.sha256(path.read_bytes()).hexdigest()
        for path in sorted(paths)
    }


def git_info(*arguments):
    try:
        return subprocess.check_output(
            ["git", "-C", str(ROOT), *arguments],
            stderr=subprocess.DEVNULL, text=True,
        ).strip()
    except (OSError, subprocess.CalledProcessError):
        return None


def imported_sources():
    sources = {}
    for name, module in tuple(sys.modules.items()):
        if name == "turbodash" or name.startswith("turbodash."):
            filename = getattr(module, "__file__", None)
            if filename:
                path = Path(filename).resolve()
                if not path.is_relative_to(ROOT):
                    raise RuntimeError(
                        f"Imported another TurboDash checkout: {name}: {path}"
                    )
                sources[name] = str(path)
    return sources


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--config", type=Path,
        help="App configuration YAML; defaults to the current app design.",
    )
    parser.add_argument(
        "--repeats", type=int, default=21,
        help="Measured edits per case (default: 21).",
    )
    parser.add_argument(
        "--warmups", type=int, default=5,
        help="Discarded edits per case (default: 5).",
    )
    parser.add_argument("--splitters", choices=("both", "off", "on"), default="both")
    parser.add_argument(
        "--family", default="native",
        choices=("native", "denton", "naca_cut_off", "naca_rounded"),
    )
    parser.add_argument(
        "--output", type=Path,
        default=ROOT / "development/impeller/output/performance/api.json",
    )
    args = parser.parse_args()
    if args.repeats < 1 or args.warmups < 0:
        parser.error("repeats must be positive and warmups nonnegative")

    import numpy as np
    import scipy
    from turbodash.apps.app_impeller.model import DEFAULT_CASE, default_config
    from turbodash.apps.app_impeller.thickness_controls import select_family
    from turbodash.geometry.impeller import build_impeller, normalize_config

    config_path = args.config.resolve() if args.config else DEFAULT_CASE
    source = default_config(args.config)
    if args.family != "native":
        source = select_family(
            source, "denton" if args.family == "denton" else "naca", "all"
        )
        if args.family.startswith("naca_"):
            for section in source["sections"]:
                section["thickness"]["trailing_edge_shape"] = (
                    "rounded" if args.family == "naca_rounded" else "cut_off"
                )
    before = source_hashes(config_path)
    record = dict(
        schema_version=1,
        created_utc=datetime.now(timezone.utc).isoformat(),
        command=sys.argv,
        environment=dict(
            python=sys.version, numpy=np.__version__, scipy=scipy.__version__,
            platform=platform.platform(),
        ),
        source=dict(
            checkout=str(ROOT), commit=git_info("rev-parse", "HEAD"),
            status=git_info("status", "--short"), sha256_before=before,
        ),
        method=dict(
            operation="build_impeller", units="milliseconds", repeats=args.repeats,
            discarded_warmups=args.warmups, untimed_preparation_builds_per_case=1,
            meridional_preparation="normal warm cache", completed_result_cache="not used",
            edit=("hub inlet angle -= 0.0035*(index+101); "
                  "trailing rake += 0.015*(index+101)"),
            excluded="imports, configuration preparation, warmups, statistics, output",
        ),
        config_path=str(config_path), family=args.family, cases=[],
    )
    states = (False, True) if args.splitters == "both" else (args.splitters == "on",)
    for splitters in states:
        config = deepcopy(source)
        config["construction"]["splitters"] = splitters
        config = normalize_config(config)
        geometry = build_impeller(config)  # Prepare the ordinary mapping cache.
        case = dict(splitters=splitters, config=config, warmups=[], samples=[])
        fingerprints = set()
        for index in range(-args.warmups, args.repeats):
            candidate = deepcopy(config)
            incoming = candidate["sections"][0]["camberline"]
            incoming["inlet_metal_angle_deg"] -= 0.0035 * (index + 101)
            rake = candidate.get("rake", {})
            if rake.get("mode") == "trailing_edge":
                rake["angle_deg"] += 0.015 * (index + 101)
            start = perf_counter_ns()
            geometry = build_impeller(candidate)
            elapsed = (perf_counter_ns() - start) / 1e6
            if geometry.fingerprint in fingerprints:
                raise RuntimeError("Benchmark edits must produce unique configurations")
            fingerprints.add(geometry.fingerprint)
            sample = dict(
                index=index, wall_ms=elapsed, fingerprint=geometry.fingerprint,
                hub_inlet_metal_angle_deg=incoming["inlet_metal_angle_deg"],
                rake_angle_deg=rake.get("angle_deg"),
            )
            case["warmups" if index < 0 else "samples"].append(sample)
        values = np.array([sample["wall_ms"] for sample in case["samples"]])
        case["timing"] = dict(
            median_ms=float(np.median(values)), p10_ms=float(np.percentile(values, 10)),
            p90_ms=float(np.percentile(values, 90)), min_ms=float(values.min()),
            max_ms=float(values.max()), raw_ms=values.tolist(),
        )
        case["grid_shapes"] = {
            name: dict(
                side=list(blade.plus.shape), streamwise_samples=len(blade.u),
                spanwise_samples=len(blade.v),
            )
            for name, blade in (("main", geometry), ("splitter", geometry.splitter))
            if blade is not None
        }
        record["cases"].append(case)
        state = "on" if splitters else "off"
        print(
            f"Splitters {state}: {case['timing']['median_ms']:.2f} ms median "
            f"({args.repeats} edits)"
        )
    after = source_hashes(config_path)
    record["source"].update(
        sha256_after=after,
        changed_during_run=sorted(
            path for path in before.keys() | after.keys()
            if before.get(path) != after.get(path)
        ),
        imported_modules=imported_sources(),
    )
    output = args.output.expanduser().resolve()
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(record, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(output)


if __name__ == "__main__":
    main()
