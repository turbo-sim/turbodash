"""Reproducible public impeller mesh/refinement, export and performance audit.

Run without arguments for six isolated sequential meshes, then two paired cache
checks. Mesh artifacts stay in build/impeller_cfd_validation; no CFD is solved.
"""

from __future__ import annotations
import argparse
import cProfile
import hashlib
import json
import math
import os
from pathlib import Path
import pstats
import subprocess
import sys
import threading
import time
import traceback

import numpy as np
import psutil

ROOT = Path(__file__).resolve().parents[3]
OUT = ROOT / "build/impeller_cfd_validation"
sys.path.insert(0, str(ROOT))


def write(path, data):
    path.write_text(json.dumps(data, indent=2), encoding="utf-8")


def stats(values):
    a = np.asarray(values, float)
    return {
        "count": a.size,
        "min": float(a.min()),
        "p01": float(np.quantile(a, 0.01)),
        "p05": float(np.quantile(a, 0.05)),
        "median": float(np.median(a)),
        "p95": float(np.quantile(a, 0.95)),
        "p99": float(np.quantile(a, 0.99)),
        "max": float(a.max()),
        "mean": float(a.mean()),
    }


def inputs(case, level, variant="matrix"):
    from turbodash.apps.app_impeller.model import default_config

    config = default_config()
    config["construction"]["splitters"] = case == "splitter"
    if case == "splitter":
        config["blade_count"] = math.ceil(config["blade_count"] / 2)
    scale = 1.4**level
    options = dict(
        target_size_mm=30 / scale,
        first_height_mm=0.24 / scale,
        inflation_growth=1.2,
        span_layers=math.ceil(25 * scale),
        endwall_hub_first_height_mm=0.8 / scale,
        endwall_hub_growth=1.2,
        endwall_linked=True,
    )
    if variant != "matrix":
        options.update(endwall_hub_first_height_mm=0.65, span_layers=32)
    return config, options


def audit(directory):
    import gmsh
    from turbodash.geometry.impeller.meshing import load_section
    from turbodash.meshing.kernel.meshing import mesh_3d
    from turbodash.meshing.kernel.meshing.wall_spacing import (
        measure_first_layer_spacing,
    )
    from turbodash.meshing.kernel.io.cgns_adf import read_adf

    section, design = load_section(directory)
    with np.load(directory / "volume_data.npz") as saved:
        xyz = saved["xyz"]
        blocks = {int(k[6:]): saved[k] for k in saved.files if k.startswith("cells_")}
        fields = {
            k: saved[k]
            for k in (
                "skewness",
                "orthogonality",
                "aspect_ratio",
                "neighbor_volume_ratio",
            )
        }
    with np.load(directory / "spanwise_grid.npz") as saved:
        grid, local_span = saved["xyz"], saved["local_span"]
    periodic_snap = float(np.max(np.abs(xyz - grid.reshape(-1, 3))))
    assert (
        periodic_snap < 1e-8
    ), f"Native/sweep coordinate discrepancy: {periodic_snap} mm"
    layers = len(grid) - 1
    layer = np.concatenate(
        [np.min(cells // len(section["xy"]), axis=1) for cells in blocks.values()]
    )
    summary = {
        "periodic_coordinate_snap_mm": periodic_snap,
        "global": {key: stats(value) for key, value in fields.items()},
        "regions": {},
        "screen_counts": {
            "skew_over_090": int((fields["skewness"] > 0.9).sum()),
            "skew_over_095": int((fields["skewness"] > 0.95).sum()),
            "orth_under_020": int((fields["orthogonality"] < 0.2).sum()),
            "volume_ratio_over_3": int((fields["neighbor_volume_ratio"] > 3).sum()),
            "volume_ratio_over_5": int((fields["neighbor_volume_ratio"] > 5).sum()),
        },
    }
    for name, j in (("hub", 0), ("midspan", layers // 2), ("shroud", layers - 1)):
        mask = layer == j
        summary["regions"][name] = {
            key: stats(value[mask]) for key, value in fields.items()
        }
        summary["regions"][name]["logical_layer"] = int(j)
        summary["regions"][name]["physical_span_fraction"] = stats(
            local_span[j : j + 2]
        )
    summary["blade_first_layer"] = measure_first_layer_spacing(
        section, grid, np.linspace(0, 1, len(grid))
    )
    gmsh.initialize(["audit", "-v", "1"], readConfigFiles=False)
    try:
        gmsh.open(str(directory / "stator_mesh_3d.msh"))
        reloaded, reblocks, retags, periodic = mesh_3d.collect_volume_arrays()
        reload_error = float(np.max(np.abs(xyz - reloaded)))
        assert reload_error < 1e-9, f"MSH coordinate reload error: {reload_error} mm"
        for kind, cells in blocks.items():
            assert np.array_equal(cells, reblocks[kind])
        validation = mesh_3d.validate_volume(section, grid, design.meridional_channel)
        native_volumes = np.concatenate(
            [gmsh.model.mesh.getElementQualities(retags[k], "volume") for k in blocks]
        )
        summary["physical_cell_volume_mm3"] = stats(native_volumes)
        # Independent inlet/outlet radial placement and named-wall audit.
        assert set(validation["boundary_names"]) == set(section["boundaries"]) | {
            "hub",
            "shroud",
        }
        exported = mesh_3d.export_cgns(
            directory / "impeller.cgns",
            {"length_scale": 0.001, "boundary_types": {}},
            design.meridional_channel,
        )
    finally:
        gmsh.finalize()
    tree = read_adf(str(directory / "impeller.cgns")).get(label="CGNSBase_t")
    zone = tree.get(label="Zone_t")
    coord = zone.get("GridCoordinates")
    cgns_xyz = np.column_stack([coord.get("Coordinate" + axis).data for axis in "XYZ"])
    cgns_error = float(np.max(np.abs(cgns_xyz - reloaded * 0.001)))
    assert cgns_error < 1e-14, f"CGNS coordinate reload error: {cgns_error} m"
    # MIXED CGNS volume section uses native CGNS element prefixes (17 hex, 14 prism).
    connectivity = zone.get("fluid_domain").get("ElementConnectivity").data.ravel()
    expected = np.concatenate(
        [
            np.column_stack(
                (np.full(len(cells), {5: 17, 6: 14}[kind]), cells + 1)
            ).ravel()
            for kind, cells in blocks.items()
        ]
    )
    assert np.array_equal(connectivity, expected)
    summary["export_reload"] = {
        "native_connectivity_exact": True,
        "native_coordinate_max_error_mm": reload_error,
        "native_coordinates_exact": bool(np.array_equal(xyz, reloaded)),
        "cgns_coordinate_max_error_m": cgns_error,
        "cgns_connectivity_exact": True,
        "cgns_coordinates_metres": True,
        "cgns": exported,
        "native_validation": validation,
    }
    write(directory / "validation_audit.json", summary)
    return summary


def worker(case, level, variant, audit_only=False):
    from turbodash.geometry.impeller.meshing import generate_mesh, resolve_options
    from turbodash.meshing.reference_cache import fingerprint

    directory = OUT / f"{case}_level_{level}_{variant}"
    directory.mkdir(parents=True, exist_ok=True)
    if audit_only:
        saved = json.loads(
            (directory / "study_inputs.json").read_text(encoding="utf-8")
        )
        config, options = saved["config"], saved["options"]
    else:
        config, options = inputs(case, level, variant)
        write(
            directory / "study_inputs.json",
            {
                "config": config,
                "options": options,
                "reference_key": fingerprint(config, resolve_options(config, options)),
            },
        )
    peak = [psutil.Process().memory_info().rss]
    done = threading.Event()

    def monitor():
        process = psutil.Process()
        while not done.wait(0.2):
            peak[0] = max(peak[0], process.memory_info().rss)

    thread = threading.Thread(target=monitor, daemon=True)
    thread.start()
    profiler = cProfile.Profile()
    started = time.perf_counter()
    events = []

    def progress(message, fraction=None):
        events.append(
            {
                "time_s": time.perf_counter() - started,
                "message": message,
                "fraction": fraction,
            }
        )
        write(directory / "progress.json", events[-1])

    result = {
        "case": case,
        "level": level,
        "variant": variant,
        "directory": str(directory),
    }
    try:
        if audit_only:
            manifest = json.loads(
                (directory / "manifest.json").read_text(encoding="utf-8")
            )
            generation_s = manifest["elapsed_s"]
        else:
            profiler.enable()
            cache_directory = OUT / (
                "reference_cache_pair"
                if variant in ("warm_paired_3d", "warm_final_cache_3d")
                else "reference_cache"
            )
            manifest = generate_mesh(
                config,
                directory,
                options=options,
                progress=progress,
                reference_cache=(
                    None if variant == "cold_changed_3d" else cache_directory
                ),
            )
            profiler.disable()
            generation_s = time.perf_counter() - started
        result.update(
            state="mesh_complete",
            generation_s=generation_s,
            timings=manifest["timings"],
            volume_timings=manifest["summary"].get("timings", {}),
            reference_cells=manifest["reference_summary"]["section_cells"],
            reference_nodes=manifest["reference_summary"]["section_nodes"],
            volume_cells=sum(manifest["summary"]["cells"].values()),
            volume_layers=len(manifest["summary"]["span_stations"]) - 1,
            reference_cache=manifest["reference_cache"],
            quality=manifest["summary"]["quality"],
            endwalls=manifest["summary"]["endwall_inflation"],
            deformation=manifest["deformation"],
        )
        audit_started = time.perf_counter()
        summary = audit(directory)
        result.update(
            state="complete", audit_s=time.perf_counter() - audit_started, audit=summary
        )
    except Exception as error:
        profiler.disable()
        result.update(
            state="failed",
            error=str(error),
            traceback=traceback.format_exc(),
            elapsed_s=time.perf_counter() - started,
        )
        print(result["traceback"], flush=True)
    finally:
        done.set()
        thread.join(timeout=2)
        result["peak_rss_gib"] = peak[0] / 1024**3
        if audit_only:
            prior = json.loads((directory / "result.json").read_text(encoding="utf-8"))
            result["peak_rss_gib"] = max(
                result["peak_rss_gib"], prior.get("peak_rss_gib", 0)
            )
        else:
            profiler.dump_stats(str(directory / "generation.prof"))
        functions = []
        profile = (
            pstats.Stats(str(directory / "generation.prof"))
            if audit_only
            else pstats.Stats(profiler)
        )
        for (filename, line, name), (
            primitive,
            calls,
            own,
            cumulative,
            _callers,
        ) in profile.stats.items():
            if "turbodash" in filename:
                functions.append(
                    dict(
                        file=filename,
                        line=line,
                        function=name,
                        calls=calls,
                        own_s=own,
                        cumulative_s=cumulative,
                    )
                )
        result["profile_top"] = sorted(
            functions, key=lambda row: row["cumulative_s"], reverse=True
        )[:35]
        if not audit_only:
            write(directory / "events.json", events)
        write(directory / "result.json", result)
    print(
        json.dumps(
            {
                k: result.get(k)
                for k in (
                    "case",
                    "level",
                    "variant",
                    "state",
                    "generation_s",
                    "audit_s",
                    "volume_cells",
                    "error",
                )
            }
        ),
        flush=True,
    )


def main():
    global OUT
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--worker", action="store_true")
    parser.add_argument("--audit-only", action="store_true")
    parser.add_argument("--case", choices=("main", "splitter"), default="main")
    parser.add_argument("--level", type=int, default=0)
    parser.add_argument("--variant", default="matrix")
    parser.add_argument("--output", type=Path, default=OUT)
    args = parser.parse_args()
    OUT = args.output.resolve()
    OUT.mkdir(parents=True, exist_ok=True)
    if args.worker:
        return worker(args.case, args.level, args.variant, args.audit_only)
    jobs = [
        (case, level, "matrix") for case in ("main", "splitter") for level in range(3)
    ]
    jobs += [
        ("main", 0, variant)
        for variant in ("cold_changed_3d", "warm_changed_3d", "warm_paired_3d")
    ]
    for case, level, variant in jobs:
        directory = OUT / f"{case}_level_{level}_{variant}"
        audit_only = False
        if (directory / "result.json").exists():
            record = json.loads((directory / "result.json").read_text())
            from turbodash.geometry.impeller.meshing import resolve_options
            from turbodash.meshing.reference_cache import fingerprint

            config, options = inputs(case, level, variant)
            saved = json.loads(
                (directory / "study_inputs.json").read_text(encoding="utf-8")
            )
            if saved["reference_key"] != fingerprint(
                config, resolve_options(config, options)
            ):
                raise RuntimeError(
                    "Saved inputs/backend differ. Use --output with a fresh directory; existing evidence is preserved."
                )
            if record["state"] == "complete":
                print("Recorded", case, level, variant, flush=True)
                continue
            manifest_file = directory / "manifest.json"
            if (
                manifest_file.exists()
                and json.loads(manifest_file.read_text()).get("stage") == "volume"
            ):
                audit_only = True
            else:
                print("Recorded generation failure", case, level, variant, flush=True)
                continue
        directory.mkdir(parents=True, exist_ok=True)
        if variant == "warm_paired_3d":
            from turbodash.meshing.reference_cache import publish

            cold = OUT / "main_level_0_cold_changed_3d"
            key = json.loads((cold / "study_inputs.json").read_text(encoding="utf-8"))[
                "reference_key"
            ]
            publish(OUT / "reference_cache_pair", key, cold)
        print("START", case, level, variant, flush=True)
        with (directory / "worker.log").open("w", encoding="utf-8") as log:
            completed = subprocess.run(
                [
                    sys.executable,
                    str(Path(__file__)),
                    "--worker",
                    "--case",
                    case,
                    "--level",
                    str(level),
                    "--variant",
                    variant,
                    "--output",
                    str(OUT),
                    *(["--audit-only"] if audit_only else []),
                ],
                cwd=ROOT,
                stdout=log,
                stderr=subprocess.STDOUT,
                creationflags=subprocess.CREATE_NO_WINDOW if os.name == "nt" else 0,
            )
        result_path = directory / "result.json"
        if result_path.exists():
            row = json.loads(result_path.read_text(encoding="utf-8"))
            print(
                "FINISH",
                case,
                level,
                row["state"],
                row.get("generation_s"),
                row.get("error", ""),
                flush=True,
            )
        else:
            print("WORKER EXIT", completed.returncode, flush=True)
    rows = [
        json.loads((OUT / f"{c}_level_{l}_{v}/result.json").read_text())
        for c, l, v in jobs
        if (OUT / f"{c}_level_{l}_{v}/result.json").exists()
    ]
    write(OUT / "results.json", rows)


if __name__ == "__main__":
    main()
