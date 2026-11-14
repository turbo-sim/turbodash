"""Interleaved checkout comparison of Python impeller and app preparation.

Imports and setup are outside the timers. Each checkout runs in a resident,
isolated interpreter; samples alternate between versions and never overlap.
The full completed-result cache is excluded from geometry-rebuild timings.
Run this without another benchmark or test suite consuming the same CPU.
"""

from __future__ import annotations

import argparse
from copy import deepcopy
import cProfile
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import platform
import pstats
import statistics
import subprocess
import sys
import time

OPERATIONS = (
    "api_cold",
    "api_warm_angle",
    "api_warm_thickness",
    "api_channel_edit",
    "app_validate",
    "app_evaluate_2d",
    "viewer_payload",
    "app_preview_cached",
    "json_2d",
)


def summary(values):
    ordered = sorted(values)

    def percentile(fraction):
        position = fraction * (len(ordered) - 1)
        lower = int(position)
        upper = min(lower + 1, len(ordered) - 1)
        return ordered[lower] + (ordered[upper] - ordered[lower]) * (position - lower)

    return dict(
        n=len(values),
        median_ms=statistics.median(values),
        p10_ms=percentile(0.1),
        p90_ms=percentile(0.9),
        min_ms=min(values),
        max_ms=max(values),
        raw_ms=values,
    )


def source_record(repo):
    files = (
        "turbodash/geometry/impeller/geometry.py",
        "turbodash/geometry/impeller/rake.py",
        "turbodash/geometry/blade_parametrization/thickness_models.py",
        "turbodash/apps/app_impeller/model.py",
        "turbodash/apps/app_impeller/plots.py",
        "turbodash/apps/app_impeller/viewer.py",
    )
    return dict(
        repo=str(repo),
        head=subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=repo, text=True
        ).strip(),
        source_sha256={
            name: hashlib.sha256((repo / name).read_bytes()).hexdigest()
            for name in files
        },
    )


def worker(repo):
    repo = repo.resolve()
    os.chdir(repo)
    sys.path.insert(0, str(repo))
    import numpy as np
    import turbodash
    from plotly.io.json import to_json_plotly
    from turbodash.apps.app_impeller import model, viewer
    from turbodash.geometry.impeller import build_impeller
    from turbodash.geometry.impeller.geometry import clear_geometry_cache

    actual = Path(turbodash.__file__).resolve()
    if not actual.is_relative_to(repo):
        raise RuntimeError(f"Wrong checkout imported: {actual}; expected {repo}")
    config = model.default_config()
    config["numerics"].update(
        streamwise_points=161, spanwise_points=17, integration_points=2001
    )
    print(
        json.dumps(
            dict(
                ready=True,
                module=str(actual),
                source=source_record(repo),
                default_config=config,
                numpy=np.__version__,
            )
        ),
        flush=True,
    )
    base = None

    def prepare(operation, candidate):
        # Cold mapping setup is deliberately excluded from cache clearing but
        # included in the subsequent build timer. Imports and config copying
        # are excluded throughout.
        if operation == "api_cold":
            clear_geometry_cache()
        model.clear_completed_geometry_cache()
        if operation == "viewer_payload":
            geometry = model.validate_config(candidate)
            return lambda: viewer.payload(geometry, disk=geometry._app_disk)
        if operation == "app_preview_cached":
            model.validate_config(candidate)
            return lambda: model.preview(candidate, 1)
        if operation == "json_2d":
            packet = model.evaluate(candidate, 1, include_viewer=False)
            if not packet.get("valid"):
                raise RuntimeError(packet)
            return lambda: to_json_plotly(packet)
        if operation == "app_validate":
            return lambda: model.validate_config(candidate)
        if operation == "app_evaluate_2d":
            return lambda: model.evaluate(candidate, 1, include_viewer=False)
        return lambda: build_impeller(candidate)

    for line in sys.stdin:
        request = json.loads(line)
        try:
            if request["command"] == "stop":
                return
            if request["command"] == "setup":
                base = request["config"]
                clear_geometry_cache()
                model.clear_completed_geometry_cache()
                geometry = build_impeller(base)
                print(
                    json.dumps(
                        dict(
                            shape=list(geometry.plus.shape),
                            splitter_shape=(
                                list(geometry.splitter.plus.shape)
                                if geometry.splitter is not None
                                else None
                            ),
                            fingerprint=geometry.fingerprint,
                        )
                    ),
                    flush=True,
                )
                continue
            operation = request["operation"]
            candidate = deepcopy(base)
            # Vary actual numerical inputs, rather than a name/provenance
            # field, so each measured app sample must compute fresh geometry.
            index = request.get("index", 0)
            if operation == "api_channel_edit":
                candidate["dimensions"]["axial_length"] *= 1 + 0.0001 * (index + 101)
            elif operation == "api_warm_thickness":
                candidate["sections"][0]["thickness"][
                    "maximum_thickness_m"
                ] *= 1 + 0.0001 * (index + 101)
            else:
                candidate["sections"][0]["camberline"][
                    "turning_location"
                ] += 0.00001 * (index + 101)
            call = prepare(operation, candidate)
            if request["command"] == "profile":
                profile = cProfile.Profile()
                profile.runcall(call)
                stats = pstats.Stats(profile)
                rows = []
                for (filename, number, function), data in stats.stats.items():
                    try:
                        relative = str(Path(filename).relative_to(repo)).replace(
                            "\\", "/"
                        )
                    except ValueError:
                        continue
                    if relative.startswith("turbodash/"):
                        primitive, total, own, cumulative, _ = data
                        rows.append(
                            dict(
                                file=relative,
                                line=number,
                                function=function,
                                calls=total,
                                self_ms=1000 * own,
                                cumulative_ms=1000 * cumulative,
                            )
                        )
                print(
                    json.dumps(
                        dict(
                            functions=sorted(
                                rows,
                                key=lambda item: item["cumulative_ms"],
                                reverse=True,
                            )[:65]
                        )
                    ),
                    flush=True,
                )
                continue
            start = time.perf_counter_ns()
            result = call()
            elapsed = (time.perf_counter_ns() - start) / 1e6
            if isinstance(result, dict) and result.get("valid") is False:
                raise RuntimeError(result)
            print(
                json.dumps(
                    dict(
                        wall_ms=elapsed,
                        response_bytes=(
                            len(result.encode("utf-8"))
                            if isinstance(result, str)
                            else None
                        ),
                    )
                ),
                flush=True,
            )
        except Exception as error:
            print(json.dumps(dict(error=repr(error))), flush=True)


class Checkout:
    def __init__(self, script, repo, output, label):
        self.stderr = (output / f"{label}_worker_stderr.txt").open("w")
        self.process = subprocess.Popen(
            [sys.executable, str(script), "--worker", "--repo", str(repo)],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=self.stderr,
            text=True,
            bufsize=1,
        )
        self.metadata = self.read()

    def read(self):
        line = self.process.stdout.readline()
        if not line:
            raise RuntimeError(f"Worker exited: {self.process.poll()}")
        result = json.loads(line)
        if "error" in result:
            raise RuntimeError(result["error"])
        return result

    def call(self, **request):
        self.process.stdin.write(json.dumps(request) + "\n")
        self.process.stdin.flush()
        return self.read()

    def close(self):
        if self.process.poll() is None:
            self.process.stdin.write('{"command":"stop"}\n')
            self.process.stdin.flush()
            self.process.wait(timeout=15)
        self.stderr.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--worker", action="store_true")
    parser.add_argument("--repo", type=Path)
    parser.add_argument("--current", type=Path, default=Path.cwd())
    parser.add_argument("--baseline", type=Path)
    parser.add_argument("--repeats", type=int, default=9)
    parser.add_argument("--warmups", type=int, default=2)
    parser.add_argument("--label", default="initial")
    parser.add_argument(
        "--families", nargs="+", default=["naca_cut_off", "naca_rounded", "denton"]
    )
    parser.add_argument(
        "--operations", nargs="+", default=list(OPERATIONS), choices=OPERATIONS
    )
    parser.add_argument("--profile", action="store_true")
    args = parser.parse_args()
    if args.worker:
        return worker(args.repo)
    if not args.baseline or args.repeats < 3:
        parser.error("Supply --baseline and at least three repetitions.")
    output = Path(__file__).resolve().parent / "output"
    output.mkdir(exist_ok=True)
    script = Path(__file__).resolve()
    checkouts = {}
    try:
        for label, repo in (("baseline", args.baseline), ("current", args.current)):
            checkouts[label] = Checkout(script, repo.resolve(), output, label)
        record = dict(
            generated_utc=datetime.now(timezone.utc).isoformat(),
            label=args.label,
            method=dict(
                timer="perf_counter_ns wall-clock milliseconds",
                alternating_versions=True,
                worker_processes="separate resident interpreters; no concurrent timed calls",
                imports_and_setup_excluded=True,
                result_cache="cleared outside each geometry-rebuild timer",
                repeats=args.repeats,
                warmups=args.warmups,
                operation_definitions={
                    "api_cold": "build_impeller after clearing meridional cache",
                    "api_warm_angle": "build_impeller with a new turning-location value, cached meridional preparation",
                    "api_warm_thickness": "build_impeller with a new maximum-thickness value, cached meridional preparation",
                    "api_channel_edit": "build_impeller with a new axial length and consequently fresh meridional preparation",
                    "app_validate": "model.validate_config on fresh angle edit, includes disk and isolated snapshot",
                    "app_evaluate_2d": "model.evaluate(include_viewer=False) on fresh angle edit; geometry, engineering plots and meridional overlay",
                    "viewer_payload": "viewer.payload from prepared accepted geometry; includes display geometry and indexed meshes",
                    "app_preview_cached": "model.preview after acceptance; cached snapshot retrieval plus viewer payload",
                    "json_2d": "Plotly/Dash-compatible to_json_plotly serialization of the prepared 2D evaluation packet",
                },
                profiles="separate instrumented runs; inclusive rows overlap and contain profiler overhead",
            ),
            environment=dict(
                python=sys.version,
                platform=platform.platform(),
                logical_cpus=os.cpu_count(),
            ),
            checkouts={label: item.metadata for label, item in checkouts.items()},
            cases=[],
        )
        base = checkouts["current"].metadata["default_config"]
        (output / "common_default_config.json").write_text(
            json.dumps(base, indent=2) + "\n", encoding="utf-8"
        )
        for family in args.families:
            for splitters in (False, True):
                config = deepcopy(base)
                config["construction"].update(
                    splitters=splitters, splitter_length_fraction=0.65
                )
                for section in config["sections"]:
                    section["thickness"]["family"] = (
                        "denton" if family == "denton" else "naca"
                    )
                    section["thickness"]["trailing_edge_shape"] = (
                        "rounded" if family == "naca_rounded" else "cut_off"
                    )
                    section["thickness"]["trailing_edge_wedge_angle_deg"] = 0.0
                case = dict(
                    name=f"{family}_{'splitters' if splitters else 'main_only'}",
                    config=config,
                    checkouts={},
                )
                for label, checkout in checkouts.items():
                    case["checkouts"][label] = checkout.call(
                        command="setup", config=config
                    )
                case["operations"] = {}
                for operation in args.operations:
                    samples = {label: [] for label in checkouts}
                    byte_sizes = {}
                    for index in range(-args.warmups, args.repeats):
                        labels = list(checkouts)
                        if index % 2:
                            labels.reverse()
                        for label in labels:
                            sample = checkouts[label].call(
                                command="sample", operation=operation, index=index
                            )
                            if index >= 0:
                                samples[label].append(sample["wall_ms"])
                                if sample["response_bytes"] is not None:
                                    byte_sizes[label] = sample["response_bytes"]
                    result = {
                        label: summary(values) for label, values in samples.items()
                    }
                    result["current_vs_baseline_percent"] = 100 * (
                        result["current"]["median_ms"] / result["baseline"]["median_ms"]
                        - 1
                    )
                    if byte_sizes:
                        result["response_bytes"] = byte_sizes
                    if args.profile and operation in (
                        "api_warm_angle",
                        "app_evaluate_2d",
                        "viewer_payload",
                    ):
                        result["profiles"] = {
                            label: checkout.call(
                                command="profile",
                                operation=operation,
                                index=args.repeats + 1,
                            )
                            for label, checkout in checkouts.items()
                        }
                    case["operations"][operation] = result
                    print(
                        f"{case['name']} {operation}: baseline {result['baseline']['median_ms']:.2f} ms; current {result['current']['median_ms']:.2f} ms ({result['current_vs_baseline_percent']:+.1f}%)",
                        flush=True,
                    )
                record["cases"].append(case)
                (output / f"backend_{args.label}.json").write_text(
                    json.dumps(record, indent=2) + "\n", encoding="utf-8"
                )
        print(output / f"backend_{args.label}.json", flush=True)
    finally:
        for checkout in checkouts.values():
            checkout.close()


if __name__ == "__main__":
    main()
