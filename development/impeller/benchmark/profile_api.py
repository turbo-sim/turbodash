"""Interleaved old/new API timings, immutable equivalence, cProfile and HTML.

Run only in an agreed idle measurement window. Imports, reference I/O,
equivalence probes and profiling are excluded from wall-time timing samples.
"""
from __future__ import annotations

import argparse
from collections import defaultdict
from copy import deepcopy
import cProfile
from datetime import datetime, timezone
import gc
import html
import json
import os
from pathlib import Path
import platform
import pstats
import statistics
import sys
import time

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
import numpy as np
import scipy
import turbodash.geometry.impeller as current
from reference_tools import (
    ARCHIVE_SHA256, HERE, REFERENCE, REFERENCE_COMMIT, REFERENCE_MANIFEST_SHA256,
    ROOT, TOLERANCES, PASS1_ARCHIVE_SHA256, frozen_api, pass1_api, load_manifest, sha256, verify_current,
)

VARIANTS = {
    "old_default_edit": "Old · original default checks · edits",
    "old_no_checks_edit": "Old · checks disabled · edits",
    "pass1_cold_edit": "Previous optimized · cache cold · edits",
    "pass1_warm_edit": "Previous optimized · cache warm · edits",
    "new_cold_edit": "New · preparation cache cold · edits",
    "new_warm_edit": "New · preparation cache warm · edits",
    "new_warm_repeat": "New · warm · identical design",
    "old_no_checks_repeat": "Old · checks disabled · identical design",
}


def summary(values):
    return {"n": len(values), "median_ms": statistics.median(values),
            "min_ms": min(values), "max_ms": max(values),
            "p90_ms": statistics.quantiles(values, n=10, method="inclusive")[8] if len(values)>1 else values[0]}


def edited_config(config):
    changed = deepcopy(config)
    changed["sections"][0]["camberline"]["inlet_metal_angle_deg"] -= 0.35
    if changed["rake"]["mode"] != "free":
        changed["rake"]["angle_deg"] += 1.5
    return changed


def invoke(old, pass1, variant, config):
    if variant == "old_default_edit":
        return old.build_impeller(config)
    if variant.startswith("old_"):
        return old.build_impeller(config, check_intersections=False)
    if variant.startswith("pass1_"):
        return pass1.build_impeller(config)
    return current.build_impeller(config)


def source_label(filename, old, pass1):
    filename = filename.replace("\\", "/")
    for api, marker in ((old, "[original]"), (pass1, "[pass1]")):
        prefix = str(Path(api.__file__).parent).replace("\\", "/") + "/"
        if filename.startswith(prefix):
            return marker + "/impeller/" + filename[len(prefix):]
    root = str(ROOT).replace("\\", "/") + "/"
    return filename.removeprefix(root)


def profile_variant(old, pass1, variant, config, repeats):
    profiler = cProfile.Profile()
    elapsed = []
    current.build_impeller(config)
    pass1.build_impeller(config)
    changed = edited_config(config)
    for i in range(repeats):
        design = config if variant.endswith("repeat") else (config, changed)[i % 2]
        if variant in ("new_cold_edit", "pass1_cold_edit"):
            (pass1 if variant.startswith("pass1_") else current).clear_geometry_cache()
        start = time.perf_counter_ns()
        profiler.enable()
        invoke(old, pass1, variant, design)
        profiler.disable()
        elapsed.append((time.perf_counter_ns()-start)/1e6)
    filename = "profile_" + variant + ".prof"
    profiler.dump_stats(str(HERE / filename))
    rows = []
    for (file, line, function), (primitive, calls, own, cumulative, callers) in pstats.Stats(profiler).stats.items():
        rows.append({"function": function, "source": source_label(file, old, pass1), "line": line,
                     "primitive_calls": primitive, "calls": calls,
                     "self_ms_per_build": own*1000/repeats,
                     "inclusive_ms_per_build": cumulative*1000/repeats})
    rows.sort(key=lambda r: r["inclusive_ms_per_build"], reverse=True)
    focus = {}
    for name in ("_validate_value", "unit_interval", "_bezier", "section_parameters", "normalize_config", "resolve_parameters", "validate_parameters"):
        matched = [r for r in rows if r["function"] == name and ("/impeller/" in r["source"] or "blade_parametrization/" in r["source"])]
        focus[name] = {"calls_per_build": sum(r["calls"] for r in matched)/repeats,
            "self_ms_per_build": sum(r["self_ms_per_build"] for r in matched),
            "inclusive_ms_per_build": sum(r["inclusive_ms_per_build"] for r in matched),
            "matched_source_functions": [{"source": r["source"], "line": r["line"]} for r in matched]}
    return {"variant": variant, "label": VARIANTS[variant], "builds": repeats,
            "profile_file": filename, "profiled_wall_ms_per_build": statistics.mean(elapsed),
            "meaning": "Separate cProfile run; inclusive rows overlap; profiler overhead included. Not wall-time benchmark medians.",
            "function_focus": focus, "functions": rows}


def render_report(data):
    esc = html.escape
    panels = []
    for case in data["timings"]:
        maximum = max(v["summary"]["median_ms"] for v in case["variants"].values())
        bars, rows = [], []
        for key, variant in case["variants"].items():
            s = variant["summary"]
            tone = "new" if key.startswith("new_") else "old"
            bars.append(f'<div class="barrow"><span>{esc(VARIANTS[key])}</span><div class="track"><i class="{tone}" style="width:{100*s["median_ms"]/maximum:.3f}%"></i></div><b>{s["median_ms"]:.1f} ms</b></div>')
            rows.append(f'<tr><td>{esc(VARIANTS[key])}</td><td>{s["median_ms"]:.2f}</td><td>{s["min_ms"]:.2f}–{s["max_ms"]:.2f}</td><td>{s["n"]}</td></tr>')
        old_full = case["variants"]["old_default_edit"]["summary"]["median_ms"]
        old_no = case["variants"]["old_no_checks_edit"]["summary"]["median_ms"]
        cold = case["variants"]["new_cold_edit"]["summary"]["median_ms"]
        warm = case["variants"]["new_warm_edit"]["summary"]["median_ms"]
        pass1_warm = case["variants"].get("pass1_warm_edit", {}).get("summary", {}).get("median_ms")
        pass1_stat = f'<div><b>{pass1_warm/warm:.2f}×</b><span>vs previous optimized warm</span></div>' if pass1_warm is not None else ''
        panels.append(f'''<section><div class="eyebrow">API build · {case['shape'][0]} spans × {case['shape'][1]} streamwise samples</div><h2>{esc(case['name'].replace('_',' ').title())}</h2>
<div class="stats"><div><b>{old_full/warm:.2f}×</b><span>vs original default</span></div><div><b>{old_no/warm:.2f}×</b><span>vs old checks disabled</span></div>{pass1_stat}<div><b>{cold:.1f} / {warm:.1f} ms</b><span>new cold / warm edit</span></div></div>
<div class="bars">{''.join(bars)}</div><table><thead><tr><th>Evaluation path</th><th>Median ms</th><th>Range ms</th><th>n</th></tr></thead><tbody>{''.join(rows)}</tbody></table>
<p class="small">The edit sequence alternates the frozen design with a −0.35° hub inlet-angle change and +1.5° rake change. Identical-design rows use the frozen design every time. Cold-cache clear cost, excluded from build time: median {case['cache_clear']['median_ms']:.4f} ms.</p></section>''')
    profile_panels = []
    for profile in data["profiles"]:
        selected = [r for r in profile["functions"] if r["source"].startswith(("[frozen]/impeller/", "[original]/impeller/", "[pass1]/impeller/", "turbodash/geometry/impeller/", "turbodash/geometry/blade_parametrization/"))][:20]
        rows = ''.join(f'<tr><td><code>{esc(r["function"])}</code><small>{esc(r["source"])}:{r["line"]}</small></td><td>{r["inclusive_ms_per_build"]:.3f}</td><td>{r["self_ms_per_build"]:.3f}</td><td>{r["calls"]/profile["builds"]:.1f}</td></tr>' for r in selected)
        focused = ''.join(f'<tr><td><code>{esc(name)}</code></td><td>{r["inclusive_ms_per_build"]:.3f}</td><td>{r["self_ms_per_build"]:.3f}</td><td>{r["calls_per_build"]:.1f}</td></tr>' for name, r in profile.get("function_focus", {}).items())
        focus_table = f'<h3>Validation and basis evaluation focus</h3><table><thead><tr><th>Function</th><th>Inclusive ms/build</th><th>Self ms/build</th><th>Calls/build</th></tr></thead><tbody>{focused}</tbody></table>' if focused else ''
        profile_panels.append(f'<details><summary>{esc(profile["label"])} · profiled mean {profile["profiled_wall_ms_per_build"]:.1f} ms/build</summary><p class="small">{profile["builds"]} separately profiled builds of the default case. Inclusive times overlap. Profiler overhead is present; use the timing tables for measured build medians.</p>{focus_table}<h3>Largest cumulative parametrization functions</h3><table><thead><tr><th>Function</th><th>Inclusive ms/build</th><th>Self ms/build</th><th>Calls/build</th></tr></thead><tbody>{rows}</tbody></table></details>')
    by_variant = {p["variant"]: p for p in data["profiles"]}
    if "pass1_warm_edit" in by_variant and "new_warm_edit" in by_variant:
        previous = by_variant["pass1_warm_edit"]["function_focus"]
        latest = by_variant["new_warm_edit"]["function_focus"]
        comparison = ''.join(f'<tr><td><code>{esc(name)}</code></td><td>{previous[name]["calls_per_build"]:.1f}</td><td>{latest[name]["calls_per_build"]:.1f}</td><td>{previous[name]["self_ms_per_build"]:.3f}</td><td>{latest[name]["self_ms_per_build"]:.3f}</td></tr>' for name in previous)
        profile_panels.insert(0, '<h3>This validation pass: previous versus current warm builds</h3><p class="small">Counts and self times per build from separately instrumented runs. Zero means the function was not called during the profiled builds.</p><table><thead><tr><th>Function</th><th>Previous calls</th><th>Current calls</th><th>Previous self ms</th><th>Current self ms</th></tr></thead><tbody>' + comparison + '</tbody></table>')
    verify_rows = []
    maxima = defaultdict(float)
    for case in data["verification"]:
        groups = defaultdict(float)
        for arrays in case["variants"].values():
            for item in arrays.values():
                group = item["group"]
                groups[group] = max(groups[group], item["maximum_absolute_difference"])
                maxima[group] = max(maxima[group], item["maximum_absolute_difference"])
        shape = next(c["shape"] for c in data["reference_cases"] if c["name"] == case["name"])
        verify_rows.append(f'<tr><td>{esc(case["name"])}</td><td>{shape[0]} × {shape[1]}</td><td class="pass">PASS · uncached / cold / warm</td><td>{groups["coordinates"]:.3g} m</td><td>{groups["angles"]:.3g} rad</td></tr>')
    return f'''<!doctype html><html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>Impeller API · old/new benchmark</title><style>
*{{box-sizing:border-box}}body{{margin:0;background:#eef2f6;color:#203141;font:15px/1.55 system-ui,Segoe UI,sans-serif}}main{{max-width:1120px;margin:auto;padding:44px 28px 70px}}header{{padding:12px 4px 26px}}h1{{font-size:36px;line-height:1.17;letter-spacing:-1px;margin:10px 0 16px}}h2{{font-size:25px;margin:5px 0 20px}}p{{max-width:940px}}.eyebrow{{font-size:11px;font-weight:750;letter-spacing:1.6px;text-transform:uppercase;color:#537286}}.lead{{font-size:18px;color:#4e6375}}section,details{{background:white;border:1px solid #d8e1e9;border-radius:12px;padding:27px;margin:19px 0;box-shadow:0 4px 16px #142a3d05}}.stats{{display:flex;gap:28px;flex-wrap:wrap;background:#f4f8fa;padding:18px 22px;border-radius:9px;margin:16px 0 25px}}.stats b{{font-size:25px;color:#086f79;display:block}}.stats span{{font-size:12px;color:#617787}}table{{width:100%;border-collapse:collapse;margin:22px 0;font-size:13px}}th{{text-align:left;color:#607788;font-size:11px;text-transform:uppercase;letter-spacing:.5px;border-bottom:2px solid #dbe4eb;padding:10px}}td{{padding:11px 10px;border-bottom:1px solid #e8edf2;vertical-align:top}}td:not(:first-child),th:not(:first-child){{text-align:right}}td small{{display:block;font-size:10px;word-break:break-all;color:#778996}}.barrow{{display:grid;grid-template-columns:310px 1fr 90px;align-items:center;gap:12px;margin:12px 0;font-size:12px}}.track{{height:15px;background:#eff3f6;border-radius:3px;overflow:hidden}}.track i{{display:block;height:100%;border-radius:3px}}i.old{{background:#8c9eae}}i.new{{background:#07929a}}.barrow b{{text-align:right;font-variant-numeric:tabular-nums}}.small{{font-size:12px;color:#62788a}}.pass{{color:#067b63;font-weight:650}}code{{font-family:Consolas,monospace;font-size:12px;overflow-wrap:anywhere}}summary{{font-weight:650;cursor:pointer}}pre{{white-space:pre-wrap;overflow-wrap:anywhere;font-size:11px;background:#f5f8fa;padding:16px;border-radius:7px}}.note{{border-left:4px solid #07929a;background:#f2f9f9;padding:14px 18px}}a{{color:#086e8a}}@media(max-width:750px){{main{{padding:24px 12px}}h1{{font-size:29px}}section,details{{padding:18px 14px}}.barrow{{grid-template-columns:1fr 90px}}.barrow>span{{grid-column:1/3}}table{{font-size:11px}}td,th{{padding:8px 4px}}}}
</style></head><body><main><header><div class="eyebrow">Turbodash · reproducible numerical benchmark · {esc(data['measured_utc'][:10])}</div><h1>Impeller API: old versus new</h1><p class="lead">Same frozen designs and sampling grids. Separate the removed collision checks from implementation improvements and meridional-preparation reuse.</p><p class="note">One-process, interleaved, unprofiled wall-time samples. Imports, disk I/O, equivalence probes and cache clearing are outside the timed build. This report measures <code>build_impeller</code>; app, plots, disk generation and exports are separate workloads.</p></header>
{''.join(panels)}
<section><div class="eyebrow">Immutable reference · 9 designs × 3 execution paths</div><h2>Geometry equivalence</h2><p>Frozen source comes from commit <code>{REFERENCE_COMMIT}</code>. Every case retains its exact streamwise/spanwise grids and matches full sampled XYZ, metal angles and target/measured thickness. Fixed common off-grid points also compare surface normals and central-difference mean/Gaussian curvature. This verifies preservation of the old result; it does not certify surface smoothness.</p><table><thead><tr><th>Frozen design</th><th>Grid</th><th>Result</th><th>Max XYZ difference</th><th>Max angle difference</th></tr></thead><tbody>{''.join(verify_rows)}</tbody></table><p class="small">Absolute maxima across all cases and execution paths: {esc(json.dumps(dict(maxima), sort_keys=True))}. Curvature groups combine H in 1/m and K in 1/m²; inspect raw array records for units and per-array values.</p><details><summary>Tolerances and integrity proof</summary><pre>{esc(json.dumps({'source_archive_sha256':ARCHIVE_SHA256,'reference_manifest_sha256':REFERENCE_MANIFEST_SHA256,'tolerances':TOLERANCES},indent=2))}</pre><p class="small">Manifest pins configs, NPZ hashes, original check results and unchanged shared scalar dependencies. Tests never regenerate references. The capture command refuses existing artifacts.</p></details></section>
<section><div class="eyebrow">Separate instrumented run · cumulative times overlap</div><h2>Function breakdown</h2><p>Expand a path for its cProfile breakdown. These are profiled arithmetic means per build, separate from the unprofiled medians above. Native NumPy/SciPy work is charged to the Python callers; nested inclusive rows must not be summed.</p>{''.join(profile_panels)}</section>
<section><h2>Reproduce and inspect</h2><pre>.venv/Scripts/python.exe -m pytest tests/test_impeller_reference.py -q
.venv/Scripts/python.exe development/impeller/benchmark/profile_api.py --repeats {data['repeats']} --large-repeats {data['large_repeats']}</pre><p><a href="results.json">Raw timings and profiles</a> · <a href="verification.json">Equivalence evidence</a> · <a href="reference/manifest.json">Frozen reference manifest</a></p><details><summary>Environment, method and current source hashes</summary><pre>{esc(json.dumps({'method':data['method'],'environment':data['environment'],'current_source_sha256':data['current_source_sha256'],'reference_npz_sha256':{c['name']:c['array_sha256'] for c in data['reference_cases']}},indent=2))}</pre></details><p class="small">These measurements describe this local run. Interleaving reduces ordering bias; power management and unrelated system load are not controlled. A warm cache stores meridional preparation only: each build still normalizes inputs, evaluates new sections and creates an independent geometry snapshot.</p></section></main></body></html>'''


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repeats", type=int, default=10)
    parser.add_argument("--large-repeats", type=int, default=5, help="Repetitions for frozen grids above 500 streamwise samples.")
    parser.add_argument("--cases", nargs="+", default=["default", "varied_sections", "multi_span"])
    parser.add_argument("--profile-repeats", type=int, default=3)
    args = parser.parse_args()
    if args.repeats < 3 or args.large_repeats < 3 or args.profile_repeats < 1:
        parser.error("Use at least three timing repetitions and one profile build.")
    manifest = load_manifest()
    case_map = {c["name"]: c for c in manifest["cases"]}
    if any(name not in case_map for name in args.cases):
        parser.error("Unknown frozen case.")
    data = {
        "schema_version": 2, "measured_utc": datetime.now(timezone.utc).isoformat(),
        "repeats": args.repeats, "large_repeats": args.large_repeats,
        "method": {"timer": "perf_counter_ns wall time", "imports_and_io_excluded": True,
            "ordering": "Eight variants rotated one position each repetition within each case, same process and edit inputs.",
            "cold": "clear_geometry_cache immediately before each cold build; clear duration recorded separately and excluded.",
            "warm": "Meridional preparation primed once; new sections and independent snapshot built on every call.",
            "checks": "Only archived original code uses check_intersections: original default enables it; original no-check paths disable it. Previous optimized defaults omitted checks; current code has no collision-check flag or implementation.",
            "gc": "Python garbage collection enabled; one collection before each case, none forced during samples.",
            "profiles": "Separate cProfile runs; instrumented means and inclusive rows are not timing medians."},
        "environment": {"platform": platform.platform(), "python": sys.version,
            "numpy": np.__version__, "scipy": scipy.__version__, "logical_cpus": os.cpu_count(),
            "timer_resolution_s": time.get_clock_info("perf_counter").resolution,
            "thread_env": {key: os.environ.get(key) for key in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS")}},
        "current_source_sha256": {str(p.relative_to(ROOT)).replace("\\", "/"): sha256(p) for p in sorted((ROOT / "turbodash/geometry/impeller").rglob("*.py"))},
        "reference_source_archive_sha256": ARCHIVE_SHA256,
        "reference_manifest_sha256": REFERENCE_MANIFEST_SHA256,
        "previous_optimized_archive_sha256": PASS1_ARCHIVE_SHA256,
        "previous_optimized_source": json.loads((REFERENCE / "impeller_speedup_pass1.json").read_text(encoding="utf-8")),
        "reference_cases": manifest["cases"], "verification": verify_current(current), "timings": [], "profiles": [],
    }
    (HERE / "verification.json").write_text(json.dumps({"reference_manifest_sha256": REFERENCE_MANIFEST_SHA256, "reference_source_archive_sha256": ARCHIVE_SHA256, "current_source_sha256": data["current_source_sha256"], "tolerances": TOLERANCES, "cases": data["verification"]}, indent=2)+"\n", encoding="utf-8")
    with frozen_api() as old, pass1_api() as pass1:
        for name in args.cases:
            case = case_map[name]
            base = case["config"]
            change = edited_config(base)
            old.build_impeller(base)
            current.build_impeller(base)
            pass1.build_impeller(base)
            gc.collect()
            samples = {variant: [] for variant in VARIANTS}
            clear_times, pass1_clear_times, order = [], [], []
            variants = list(VARIANTS)
            repetitions = args.large_repeats if case["shape"][1] > 500 else args.repeats
            for repetition in range(repetitions):
                sequence = variants[repetition % len(variants):] + variants[:repetition % len(variants)]
                for variant in sequence:
                    config = base if variant.endswith("repeat") else (base, change)[repetition % 2]
                    cache_api = pass1 if variant.startswith("pass1_") else current
                    if variant in ("new_cold_edit", "pass1_cold_edit"):
                        start = time.perf_counter_ns()
                        cache_api.clear_geometry_cache()
                        (pass1_clear_times if variant.startswith("pass1_") else clear_times).append((time.perf_counter_ns()-start)/1e6)
                    before_cache = cache_api.geometry_cache_info()._asdict()
                    start = time.perf_counter_ns()
                    geometry = invoke(old, pass1, variant, config)
                    milliseconds = (time.perf_counter_ns()-start)/1e6
                    after_cache = cache_api.geometry_cache_info()._asdict()
                    if variant in ("new_cold_edit", "pass1_cold_edit"):
                        assert after_cache["misses"] - before_cache["misses"] == 1, "Cold preparation did not register exactly one miss."
                    elif variant.startswith(("new_warm_", "pass1_warm_")):
                        assert after_cache["hits"] - before_cache["hits"] == 1, "Warm design did not reuse prepared geometry."
                        assert after_cache["misses"] == before_cache["misses"], "Warm design unexpectedly rebuilt preparation."
                    if list(geometry.plus.shape) != case["shape"]:
                        raise AssertionError("Timed workload changed sampling shape.")
                    samples[variant].append({"repetition": repetition, "ms": milliseconds,
                        "configuration": "base" if config is base else "angle_rake_edit",
                        "cache_before": before_cache, "cache_after": after_cache})
                    order.append({"repetition": repetition, "variant": variant})
            timing = {"name": name, "shape": case["shape"], "edit_config": change,
                "variants": {variant: {"label": VARIANTS[variant], "samples": values, "summary": summary([s["ms"] for s in values])} for variant, values in samples.items()},
                "execution_order": order, "cache_clear": summary(clear_times), "pass1_cache_clear": summary(pass1_clear_times)}
            data["timings"].append(timing)
            print(json.dumps({"case": name, "median_ms": {key: value["summary"]["median_ms"] for key,value in timing["variants"].items()}}), flush=True)
            (HERE / "results.json").write_text(json.dumps(data, indent=2)+"\n", encoding="utf-8")
        for variant in ("old_default_edit", "old_no_checks_edit", "pass1_cold_edit", "pass1_warm_edit", "new_cold_edit", "new_warm_edit"):
            data["profiles"].append(profile_variant(old, pass1, variant, case_map["default"]["config"], args.profile_repeats))
    if data["current_source_sha256"] != {str(p.relative_to(ROOT)).replace("\\", "/"): sha256(p) for p in sorted((ROOT / "turbodash/geometry/impeller").rglob("*.py"))}:
        raise RuntimeError("Production source changed during timing; discard this run and repeat in an idle window.")
    (HERE / "results.json").write_text(json.dumps(data, indent=2)+"\n", encoding="utf-8")
    (HERE / "api_benchmark.html").write_text(render_report(data), encoding="utf-8")
    print("Wrote api_benchmark.html, results/verification JSON, and six separately labelled cProfile files.", flush=True)


if __name__ == "__main__":
    main()
