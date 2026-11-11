"""Reproducible wall-clock and call-profile audit; never edits the geometry kernel.

Run from the repository root with .venv/Scripts/python.exe and no other benchmark
running. Uninstrumented repeated timings are authoritative; wrapper and cProfile
runs are separate, explicitly instrumented attribution measurements.
"""

from __future__ import annotations

import argparse
from collections import defaultdict
from copy import deepcopy
import cProfile
from datetime import datetime, timezone
import functools
import importlib.metadata
import json
import os
from pathlib import Path
import platform
import pstats
import statistics
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))
HERE = Path(__file__).resolve().parent
EXAMPLES = HERE.parent / "examples"


def summary(values):
    ordered = sorted(values)
    def quantile(p):
        index = (len(ordered) - 1) * p
        lower = int(index)
        return ordered[lower] + (ordered[min(lower + 1, len(ordered)-1)] - ordered[lower]) * (index - lower)
    return {"n": len(values), "median_ms": statistics.median(values) * 1000,
            "p10_ms": quantile(.1) * 1000, "p90_ms": quantile(.9) * 1000,
            "min_ms": min(values) * 1000, "max_ms": max(values) * 1000,
            "raw_ms": [x * 1000 for x in values]}


def measure(function, repeats):
    values = []
    result = None
    for _ in range(repeats):
        start = time.perf_counter()
        result = function()
        values.append(time.perf_counter() - start)
    return summary(values), result


def call_profile(function, repeats, destination):
    profiler = cProfile.Profile()
    start = time.perf_counter()
    profiler.enable()
    for _ in range(repeats):
        function()
    profiler.disable()
    elapsed = time.perf_counter() - start
    profiler.dump_stats(str(destination))
    stats = pstats.Stats(profiler)
    rows = []
    for (filename, line, name), (primitive, calls, own, cumulative, callers) in stats.stats.items():
        try:
            filename = str(Path(filename).relative_to(ROOT)).replace("\\", "/")
        except (ValueError, OSError):
            filename = filename.replace("\\", "/")
        rows.append({"file": filename, "line": line, "function": name,
                     "calls_per_build": calls / repeats, "self_ms": own * 1000 / repeats,
                     "cumulative_ms": cumulative * 1000 / repeats,
                     "project": filename.startswith("turbodash/")})
    return {"repeats": repeats, "wall_ms_per_run": elapsed * 1000 / repeats,
            "note": "cProfile adds overhead. Cumulative rows overlap; self times do not.",
            "functions": sorted(rows, key=lambda row: row["cumulative_ms"], reverse=True)}


def stage_profile(config, repeats):
    import turbodash.geometry.impeller.geometry as kernel
    stages = ["normalize_config", "MeridionalChannel", "StreamSurfaceMap", "RakeControl",
              "_interpolate_section", "_build_section", "config_fingerprint"]
    originals = {name: getattr(kernel, name) for name in stages}
    times, counts, stack = defaultdict(float), defaultdict(int), []
    def wrap(name, function):
        @functools.wraps(function)
        def instrumented(*args, **kwargs):
            frame = [time.perf_counter(), 0.0]
            stack.append(frame)
            try:
                return function(*args, **kwargs)
            finally:
                duration = time.perf_counter() - frame[0]
                stack.pop()
                times[name] += duration - frame[1]
                counts[name] += 1
                if stack:
                    stack[-1][1] += duration
        return instrumented
    try:
        for name, original in originals.items():
            setattr(kernel, name, wrap(name, original))
        start = time.perf_counter()
        for _ in range(repeats):
            kernel.build_impeller(config)
        elapsed = time.perf_counter() - start
    finally:
        for name, original in originals.items():
            setattr(kernel, name, original)
    rows = [{"stage": name, "ms": value * 1000 / repeats,
             "calls_per_build": counts[name] / repeats} for name, value in times.items()]
    rows.append({"stage": "build_impeller assembly and diagnostics", "ms": (elapsed - sum(times.values())) * 1000 / repeats,
                 "calls_per_build": 1})
    return {"repeats": repeats, "total_ms": elapsed * 1000 / repeats,
            "note": "Non-overlapping wrapper attribution; nested selected stages subtracted from parent. Slight instrumentation overhead.",
            "stages": sorted(rows, key=lambda row: row["ms"], reverse=True)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repeats", type=int, default=20)
    parser.add_argument("--cold-repeats", type=int, default=3)
    parser.add_argument("--confirm-default", action="store_true", help="Append an independent default timing batch to existing JSON")
    args = parser.parse_args()
    from turbodash.geometry.impeller import build_impeller, load_config
    from turbodash.apps.app_impeller import model

    if args.confirm_default:
        path = HERE / "kernel_timing.json"
        record = json.loads(path.read_text(encoding="utf-8"))
        config = load_config(EXAMPLES / "reversible_impeller_zero_rake.yaml")
        for _ in range(2):
            build_impeller(config)
        timing, _ = measure(lambda: build_impeller(config), args.repeats)
        record["default_confirmation"] = {"generated_utc": datetime.now(timezone.utc).isoformat(), "timing": timing,
            "stages": stage_profile(config, min(args.repeats, 10)),
            "reason": "Independent confirmation after initial uninstrumented and attribution passes differed in elapsed time; initial raw data retained."}
        path.write_text(json.dumps(record, indent=2), encoding="utf-8")
        print(json.dumps(record["default_confirmation"], indent=2), flush=True)
        return

    cpu = platform.processor()
    if sys.platform == "win32":
        import winreg
        with winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE, r"HARDWARE\DESCRIPTION\System\CentralProcessor\0") as key:
            cpu = winreg.QueryValueEx(key, "ProcessorNameString")[0]
    record = {"generated_utc": datetime.now(timezone.utc).isoformat(), "environment": {
        "python": sys.version, "os": platform.platform(), "cpu": cpu,
        "logical_cpus": os.cpu_count(), "perf_counter_resolution_s": time.get_clock_info("perf_counter").resolution,
        "packages": {name: importlib.metadata.version(name) for name in ("numpy", "scipy", "dash", "plotly", "PyYAML")},
        "git_commit": subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip(),
        "process": "Single Python process; GC left enabled; no benchmark concurrency; warm OS filesystem cache; no CPU affinity or governor control.",
    }, "method": "perf_counter wall time, 2 discarded warmups per case, no output/export in API timing, full default intersection checks on unless explicitly named off.",
       "cases": {}, "cold_start": []}
    configs = {"default_trailing_edge": load_config(EXAMPLES / "reversible_impeller_zero_rake.yaml"),
               "free_rake": load_config(EXAMPLES / "reversible_impeller.yaml"),
               "preserve_le": load_config(EXAMPLES / "reversible_impeller_zero_rake_preserve_le.yaml")}
    for label, stream, span, integration in (("coarse", 81, 9, 1001), ("fine", 321, 33, 4001)):
        config = deepcopy(configs["default_trailing_edge"])
        config["numerics"].update(streamwise_points=stream, spanwise_points=span, integration_points=integration)
        configs[label] = config
    for name, config in configs.items():
        for _ in range(2):
            build_impeller(config)
        timings, geometry = measure(lambda: build_impeller(config), args.repeats)
        record["cases"][name] = {"timing": timings, "numerics": config["numerics"],
            "actual_shape": list(geometry.plus.shape), "fingerprint": geometry.fingerprint,
            "mode": config["rake"]["mode"], "intersection_checks": True}
        print(name, json.dumps(timings), flush=True)
    config = configs["default_trailing_edge"]
    record["yaml_load"], _ = measure(lambda: load_config(EXAMPLES / "reversible_impeller_zero_rake.yaml"), args.repeats)
    record["without_intersection_checks"], _ = measure(lambda: build_impeller(config, check_intersections=False), args.repeats)
    record["default_stages"] = stage_profile(config, min(args.repeats, 10))
    record["preserve_le_stages"] = stage_profile(configs["preserve_le"], min(args.repeats, 5))
    record["default_call_profile"] = call_profile(lambda: build_impeller(config), 5, HERE / "kernel_default.prof")
    record["preserve_le_call_profile"] = call_profile(lambda: build_impeller(configs["preserve_le"]), 2, HERE / "kernel_preserve_le.prof")
    # Same packet generation used by the web callback; no browser/HTTP included.
    for _ in range(2):
        packet = model.evaluate(config, 1)
        assert packet["valid"], packet
    record["app_evaluate_direct"], packet = measure(lambda: model.evaluate(config, 1), args.repeats)
    assert packet["valid"], packet
    record["app_evaluate_call_profile"] = call_profile(lambda: model.evaluate(config, 1), 5, HERE / "app_evaluate.prof")
    cold_code = ("import time,json; t=time.perf_counter(); "
                 "from turbodash.geometry.impeller import build_impeller,load_config; a=time.perf_counter(); "
                 "c=load_config('development/impeller/examples/reversible_impeller_zero_rake.yaml'); b=time.perf_counter(); "
                 "g=build_impeller(c); e=time.perf_counter(); "
                 "print(json.dumps(dict(import_ms=1000*(a-t),yaml_ms=1000*(b-a),build_ms=1000*(e-b),internal_total_ms=1000*(e-t))))")
    for _ in range(args.cold_repeats):
        start = time.perf_counter()
        output = subprocess.check_output([sys.executable, "-c", cold_code], cwd=ROOT, text=True)
        row = json.loads(output.strip().splitlines()[-1])
        row["process_total_ms"] = (time.perf_counter() - start) * 1000
        record["cold_start"].append(row)
    (HERE / "kernel_timing.json").write_text(json.dumps(record, indent=2), encoding="utf-8")
    print("Wrote", HERE / "kernel_timing.json", flush=True)


if __name__ == "__main__":
    main()
