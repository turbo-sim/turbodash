"""Build the standalone CFD-readiness report from saved, audited mesh arrays."""

from __future__ import annotations
import base64
import argparse
import hashlib
import html
import json
import platform
from pathlib import Path
import sys

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
sys.path.insert(0, str(ROOT))
from turbodash.geometry.impeller.meshing import load_section
from turbodash.visualization.splitter_mesh_report import _inline_three, _table
from importlib.metadata import version

OUT = ROOT / "build/impeller_cfd_validation"
REPORT = HERE.parent / "impeller_cfd_readiness_validation.html"
LABELS = {"main": "Main blade", "splitter": "Main blade + splitter"}


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def pack(a, dtype):
    return base64.b64encode(np.ascontiguousarray(a, dtype=dtype).tobytes()).decode()


def fmt(x):
    if isinstance(x, bool):
        return "Pass" if x else "Fail"
    if isinstance(x, int):
        return f"{x:,}"
    return f"{float(x):.4g}"


def mesh_payload(row):
    directory = Path(row["directory"])
    section, _ = load_section(directory)
    with np.load(directory / "volume_data.npz") as z:
        xyz = z["xyz"]
        volume_blocks = {int(k[6:]): z[k] for k in z.files if k.startswith("cells_")}
        fields = {
            k: z[k] for k in ("orthogonality", "skewness", "neighbor_volume_ratio")
        }
    n = len(section["xy"])
    grid = xyz.reshape(row["volume_layers"] + 1, n, 3)
    offsets, total = {}, 0
    for kind, block in volume_blocks.items():
        offsets[kind] = total
        total += len(block)
    cells = [cell for block in section["cells"].values() for cell in block]
    data = {
        "id": f"mesh-{row['case']}-{row['level']}",
        "label": LABELS[row["case"]] + f" / level {row['level']}",
        "indices": pack(np.concatenate(cells), "<u4"),
        "offsets": pack(np.r_[0, np.cumsum([len(c) for c in cells])], "<u4"),
        "slices": [],
        "slice_labels": [],
    }
    for name, station in (
        ("Hub", 0),
        ("Middle layer", row["volume_layers"] // 2),
        ("Shroud", row["volume_layers"]),
    ):
        slab = min(station, row["volume_layers"] - 1)
        points = grid[station]
        _eigenvalues, axes = np.linalg.eigh(np.cov(points.T))
        normal, up = axes[:, 0], axes[:, -1]
        if normal @ np.ones(3) < 0:
            normal = -normal
        flow = points[np.unique(section["boundaries"]["outlet"])].mean(axis=0) - points[
            np.unique(section["boundaries"]["inlet"])
        ].mean(axis=0)
        if up @ flow < 0:
            up = -up
        values = {
            "position": pack(points, "<f4"),
            "view_direction": normal.tolist(),
            "view_up": up.tolist(),
        }
        for key, array in fields.items():
            selected = []
            for kind, block in section["cells"].items():
                start = offsets[{2: 6, 3: 5}[kind]] + slab * len(block)
                selected.append(array[start : start + len(block)])
            values[key] = pack(np.concatenate(selected), "<f4")
        data["slices"].append(values)
        data["slice_labels"].append(
            name + f" · native station {station}/{row['volume_layers']}"
        )
    with np.load(directory / "reference_cell_data.npz") as z:
        inflation = z["reconstructed_inflation"].astype(bool)
        layer = z["reconstructed_layer"]
        family = z["inflation_wall"]
        centroid_y = z["centroid_y_mm"]
    cause = {
        "threshold": 5,
        "inflation_cells": 0,
        "core_cells": 0,
        "affected_reference_columns": 0,
        "layer_indices": {},
    }
    ref_start = 0
    affected_columns = np.zeros(len(cells), dtype=bool)
    for kind, block in section["cells"].items():
        count = len(block)
        vk = {2: 6, 3: 5}[kind]
        start = offsets[vk]
        bad = (
            fields["neighbor_volume_ratio"][
                start : start + len(volume_blocks[vk])
            ].reshape(-1, count)
            > 5
        )
        inf = inflation[ref_start : ref_start + count]
        cause["inflation_cells"] += int(bad[:, inf].sum())
        cause["core_cells"] += int(bad[:, ~inf].sum())
        affected = np.any(bad, axis=0)
        affected_columns[ref_start : ref_start + count] = affected
        cause["affected_reference_columns"] += int(affected.sum())
        for value in np.unique(layer[ref_start : ref_start + count][affected]):
            take = layer[ref_start : ref_start + count] == value
            label = str(int(value))
            cause["layer_indices"][label] = cause["layer_indices"].get(label, 0) + int(
                bad[:, take].sum()
            )
        ref_start += count
    cause["wall_localization"] = {}
    for wall, name in enumerate(section["wall_names"]):
        wall_y = section["xy"][np.unique(section["boundaries"][name]), 1]
        selected = affected_columns & (family == wall)
        fraction = (centroid_y[selected] - wall_y.max()) / (wall_y.min() - wall_y.max())
        if len(fraction):
            cause["wall_localization"][name] = {
                "affected_columns": len(fraction),
                "reference_chart_stream_fraction_min": float(fraction.min()),
                "reference_chart_stream_fraction_max": float(fraction.max()),
            }
    return data, cause


def cache_comparison():
    cold = read(OUT / "main_level_0_cold_changed_3d/result.json")
    final = OUT / "main_level_0_warm_final_cache_3d/result.json"
    warm = read(
        final if final.exists() else OUT / "main_level_0_warm_paired_3d/result.json"
    )
    result = {
        "cold_seconds": cold["generation_s"],
        "warm_seconds": warm["generation_s"],
        "speedup": cold["generation_s"] / warm["generation_s"],
        "saved_percent": 100 * (1 - warm["generation_s"] / cold["generation_s"]),
        "warm_hit": warm["reference_cache"]["hit"],
        "arrays": {},
    }
    for name in ("reference_mesh.npz", "volume_data.npz", "spanwise_grid.npz"):
        with np.load(Path(cold["directory"]) / name) as a, np.load(
            Path(warm["directory"]) / name
        ) as b:
            exact = set(a.files) == set(b.files) and all(
                np.array_equal(a[k], b[k]) for k in a.files
            )
            result["arrays"][name] = {"exact": bool(exact)}
            if not exact:
                result["arrays"][name]["different_arrays"] = [
                    k for k in a.files if not np.array_equal(a[k], b[k])
                ]
    source = Path(OUT / "main_level_0_cold_changed_3d/reference_mesh.npz")
    restored = Path(warm["directory"]) / "reference_mesh.npz"
    result["restored_reference_sha256_matches_original"] = (
        hashlib.sha256(source.read_bytes()).digest()
        == hashlib.sha256(restored.read_bytes()).digest()
    )
    assert result["warm_hit"] and result["restored_reference_sha256_matches_original"]
    assert all(value["exact"] for value in result["arrays"].values()), result
    (OUT / "cache_comparison.json").write_text(
        json.dumps(result, indent=2), encoding="utf-8"
    )
    return cold, warm, result


def independent_regeneration_comparison():
    from scipy.spatial import cKDTree

    cold = OUT / "main_level_0_cold_changed_3d"
    earlier = OUT / "main_level_0_warm_changed_3d"
    record = {}
    for filename, coordinate in [
        ("reference_mesh.npz", "xy"),
        ("volume_data.npz", "xyz"),
    ]:
        with np.load(cold / filename) as a, np.load(earlier / filename) as b:
            distance, mapping = cKDTree(a[coordinate]).query(b[coordinate])
            same = True
            for key in [k for k in a.files if k.startswith("cells_")]:
                x, y = np.sort(a[key], axis=1), np.sort(mapping[b[key]], axis=1)
                same &= np.array_equal(
                    x[np.lexsort(x.T[::-1])], y[np.lexsort(y.T[::-1])]
                )
            record[filename] = {
                "point_set_max_difference_mm": float(distance.max()),
                "node_bijection": len(np.unique(mapping)) == len(mapping),
                "connectivity_equivalent_after_renumbering": bool(same),
            }
    (OUT / "independent_regeneration_comparison.json").write_text(
        json.dumps(record, indent=2), encoding="utf-8"
    )
    return record


def source_inventory():
    from turbodash.meshing.reference_cache import backend_signature, fingerprint
    from turbodash.geometry.impeller.meshing import resolve_options

    root = ROOT / "turbodash"
    files = [
        root / "geometry/impeller/meshing.py",
        root / "geometry/impeller/splitter_meshing.py",
        root / "geometry/impeller/mesh_domain.py",
        root / "meshing/controls.py",
    ]
    for folder in (
        "geometry/impeller",
        "geometry/blade_parametrization",
        "meshing/kernel/meshing",
    ):
        files += sorted((root / folder).glob("*.py"))
    policy = {
        str(p.relative_to(root)): hashlib.sha256(p.read_bytes()).hexdigest()
        for p in sorted(set(files))
    }
    checks = {}
    for path in sorted(OUT.glob("*/study_inputs.json")):
        data = read(path)
        options = resolve_options(data["config"], data["options"])
        ref = {
            k: v
            for k, v in options.items()
            if k
            not in {
                "deformation_method",
                "span_layers",
                "span_stretch",
                "spanwise_distribution",
            }
            and not k.startswith("endwall_")
        }
        legacy = hashlib.sha256(
            json.dumps(
                ["impeller-reference-v1", version("gmsh"), policy, data["config"], ref],
                sort_keys=True,
                separators=(",", ":"),
            ).encode()
        ).hexdigest()
        if data["reference_key"] == legacy:
            checks[path.parent.name] = "v1 key matches current numeric sources"
        elif data["reference_key"] == fingerprint(data["config"], options):
            checks[path.parent.name] = "v2 key matches current numeric/backend sources"
        else:
            raise AssertionError("Numeric source/inputs changed since " + str(path))
    result = {
        "numeric_source_hashes": policy,
        "backend_source_hashes": backend_signature(),
        "record_checks": checks,
    }
    (OUT / "source_inventory.json").write_text(
        json.dumps(result, indent=2), encoding="utf-8"
    )
    return result


def build():
    rows = [
        read(OUT / f"{case}_level_{level}_matrix/result.json")
        for case in ("main", "splitter")
        for level in range(3)
    ]
    assert all(row["state"] == "complete" for row in rows), [
        (r["case"], r["level"], r["state"]) for r in rows
    ]
    cold, warm, cache = cache_comparison()
    inventory = source_inventory()
    all_records = [read(p) for p in sorted(OUT.glob("*/result.json"))]
    (OUT / "results.json").write_text(json.dumps(all_records, indent=2), encoding="utf-8")
    payload, causes = [], {}
    for row in rows:
        geometry, cause = mesh_payload(row)
        payload.append(geometry)
        causes[geometry["id"]] = cause
    (OUT / "expansion_outliers.json").write_text(
        json.dumps(causes, indent=2), encoding="utf-8"
    )
    metadata = {
        "platform": platform.platform(),
        "processor": platform.processor(),
        "python": platform.python_version(),
        "versions": {
            name: version(name) for name in ("numpy", "scipy", "gmsh", "psutil")
        },
    }
    (OUT / "environment.json").write_text(
        json.dumps(metadata, indent=2), encoding="utf-8"
    )
    worst_skew = max(row["audit"]["global"]["skewness"]["max"] for row in rows)
    worst_orth = min(row["audit"]["global"]["orthogonality"]["min"] for row in rows)
    worst_exp = max(
        row["audit"]["global"]["neighbor_volume_ratio"]["max"] for row in rows
    )
    body = [
        """<section class="card" id="findings"><div class="eyebrow">TurboDash · 15 November 2026</div>
<h1>Impeller meshing: refinement, full-volume quality and CFD readiness</h1>
<p class="lead">Six rounded-edge impeller volumes, one shared refinement policy, and an audited comparison of cold generation against 2D-reference reuse.</p>
<div class="verdict"><strong>Assessment: a promising CFD mesh generator for the tested geometry, with important work remaining before production qualification.</strong> All six volumes pass the native validity and export audits. Their shape quality is encouraging, but isolated size jumps persist, refinement is not uniform, and blade first height is still a reference-chart input rather than a prescribed 3D wall-normal distance. No flow solution or grid-convergence result is claimed.</div>"""
    ]
    body.append(
        '<div class="metrics">'
        + "".join(
            f'<div class="metric"><span>{label}</span><strong>{value}</strong></div>'
            for label, value in [
                ("Audited volumes", "6 / 6"),
                ("Worst face skewness", fmt(worst_skew)),
                ("Lowest orthogonality", fmt(worst_orth)),
                ("Largest neighbor volume ratio", fmt(worst_exp)),
            ]
        )
        + "</div></section>"
    )
    body.append(
        """<section class="card" id="policy"><h2>What was tested</h2>
<p>The current default Modified NACA geometry has rounded trailing edges. The main-only row has 20 full-length blades; the splitter row has 10 main blades plus 10 splitters, preserving 20 blade exits. The splitter length fraction is 0.7. Both cases use the current controlled/potential-assisted 2D policy and global thin-plate RBF residual deformation, with the same consistent physical-meridional correspondence for core, wall material points and flow-domain cuts.</p>
<p>At level <em>k</em>, target core spacing is 30 / 1.4<sup>k</sup> mm, blade first height is 0.24 / 1.4<sup>k</sup> mm in the dimensional reference chart, hub/shroud first normal height is 0.8 / 1.4<sup>k</sup> mm, and minimum spanwise layers are ceil(25 × 1.4<sup>k</sup>). All growth limits stay at 1.2. Boundary sampling stays at 601; curvature and inflation extent remain automatic. These are controlled geometric test inputs, not a y+ prescription for a particular operating point.</p>
<p>Runs were sequential in isolated processes on a shared Windows workstation. All generation runs used the same cProfile instrumentation; timings include its overhead and are single measurements. The pause happened after the splitter-medium mesh was generated. Its interrupted audit was repeated, and paused wall time is excluded from the final tables.</p>"""
    )
    refinement = []
    for row in rows:
        previous = next(
            (
                r
                for r in rows
                if r["case"] == row["case"] and r["level"] == row["level"] - 1
            ),
            None,
        )
        r2 = (
            (row["reference_cells"] / previous["reference_cells"]) ** 0.5
            if previous
            else None
        )
        r3 = (
            (row["volume_cells"] / previous["volume_cells"]) ** (1 / 3)
            if previous
            else None
        )
        inputs = read(Path(row["directory"]) / "study_inputs.json")["options"]
        refinement.append(
            [
                LABELS[row["case"]],
                row["level"],
                fmt(inputs["target_size_mm"]),
                fmt(inputs["first_height_mm"]),
                fmt(inputs["endwall_hub_first_height_mm"]),
                fmt(row["reference_cells"]),
                fmt(row["volume_layers"]),
                fmt(row["volume_cells"]),
                fmt(r2) if r2 else "—",
                fmt(r3) if r3 else "—",
            ]
        )
    body.append(
        _table(
            [
                "Case",
                "Level",
                "Core [mm]",
                "Blade h1 [chart mm]",
                "Endwall h1 [mm]",
                "2D cells",
                "Span layers",
                "3D cells",
                "r from √N2",
                "r from ∛N3",
            ],
            refinement,
        )
    )
    body.append(
        '<p class="note">Requested spacing refinement is exactly 1.4. Effective cell-count ratios are reported separately: curvature-dependent spacing, integer layer counts, recombination and the derived inflation stack prevent exact uniform refinement. All six runs selected Gmsh algorithm 8. These meshes form a refinement family, not proof of CFD mesh independence. A solution-convergence analysis must use the achieved, unequal ratios rather than assume a constant 1.4. Count-targeted app presets would need feedback from measured coarse resolution.</p></section>'
    )
    body.append(
        """<section class="card" id="meshes"><h2>Explore the actual saved meshes</h2>
<p>Each window renders the saved physical XYZ vertices and original section-cell connectivity in Three.js. Colors show the adjacent slab’s <em>3D volume-cell</em> quality. The middle station is the logical middle layer; physical endwall redistribution means it is not an exactly constant-span surface everywhere. Drag to rotate, right-drag or Shift-drag to pan, wheel to zoom, double-click to fit. All data and libraries are embedded in this file.</p>
<div class="controls"><label>Section<select id="section"><option value="0">Hub</option><option value="1" selected>Middle layer</option><option value="2">Shroud</option></select></label>
<label>Cell colors<select id="metric"><option value="orthogonality">Orthogonality</option><option value="skewness">Face skewness</option><option value="neighbor_volume_ratio">Neighbor volume ratio</option></select></label><button id="fit-all">Fit all views</button></div><p id="legend" class="legend"></p>"""
    )
    for case in ("main", "splitter"):
        body.append("<h3>" + LABELS[case] + '</h3><div class="view-grid">')
        for row in (r for r in rows if r["case"] == case):
            body.append(
                f"""<article class="mesh-card"><div class="mesh-title"><h3>Level {row['level']}</h3><span><button class="worst">Worst cell</button> <button class="fit">Fit</button></span></div><div class="mesh-meta">{row['reference_cells']:,} section cells · {row['volume_cells']:,} volume cells · {row['volume_layers']} span layers</div><div class="mesh-host" id="mesh-{case}-{row['level']}"></div><div class="slice-summary"></div></article>"""
            )
        body.append("</div>")
    body.append(
        '<p class="note">Only the original cell perimeter edges are drawn. GPU face triangulation does not change the underlying quadrilateral/prism/hexahedral topology. Visualization uses Float32 coordinates; all tabulated diagnostics use the original Float64/native Gmsh data.</p></section>'
    )
    body.append(
        '<section class="card" id="quality"><h2>Full-volume and spanwise quality</h2>'
    )
    quality = []
    regions = []
    walls = []
    outliers = []
    for row in rows:
        a = row["audit"]["global"]
        q = row["quality"]
        c = row["audit"]["screen_counts"]
        name = f"{LABELS[row['case']]} · {row['level']}"
        quality.append(
            [
                name,
                fmt(q["min_determinant_jacobian"]),
                fmt(q["min_sicn"]),
                fmt(a["skewness"]["max"]),
                fmt(a["orthogonality"]["min"]),
                fmt(a["orthogonality"]["p01"]),
                fmt(a["aspect_ratio"]["p95"]) + " / " + fmt(a["aspect_ratio"]["max"]),
                fmt(a["neighbor_volume_ratio"]["p95"]),
                fmt(a["neighbor_volume_ratio"]["max"]),
                f"{c['volume_ratio_over_5']:,} ({100*c['volume_ratio_over_5']/row['volume_cells']:.3f}%)",
            ]
        )
        for where, v in row["audit"]["regions"].items():
            regions.append(
                [
                    name,
                    "middle layer" if where == "midspan" else where,
                    fmt(v["skewness"]["max"]),
                    fmt(v["orthogonality"]["min"]),
                    fmt(v["neighbor_volume_ratio"]["p95"]),
                    fmt(v["neighbor_volume_ratio"]["max"]),
                ]
            )
        for side in ("hub", "shroud"):
            v = row["endwalls"]["first_normal_height_mm"][side]
            target = 0.8 / 1.4 ** row["level"]
            walls.append(
                [
                    name,
                    side,
                    fmt(target),
                    fmt(v["min"]),
                    fmt(v["median"]),
                    fmt(v["max"]),
                    fmt(
                        max(abs(v["min"] / target - 1), abs(v["max"] / target - 1))
                        * 100
                    ),
                ]
            )
        cause = causes[f"mesh-{row['case']}-{row['level']}"]
        ref = read(Path(row["directory"]) / "reference_report.json")
        outliers.append(
            [
                name,
                fmt(cause["inflation_cells"]),
                fmt(cause["core_cells"]),
                fmt(cause["affected_reference_columns"]),
                fmt(ref["adjacent_area_ratio"]["max"]),
                fmt(ref["inflation_core_area_ratio"]["max"]),
            ]
        )
    body.append(
        _table(
            [
                "Case / level",
                "min det J [mm³]",
                "min SICN",
                "max skew",
                "min orth",
                "orth p01",
                "Edge AR p95 / max",
                "ratio p95",
                "ratio max",
                "Cells with ratio >5",
            ],
            quality,
        )
    )
    body.append(
        """<p>The native checks require positive sampled determinant and signed inverse condition, conforming periodic topology and complete named exterior patches. The face-angle skewness, absolute-cosine orthogonality and maximum neighboring-volume ratio are TurboDash definitions. They are not interchangeable with a solver’s enhanced orthogonal-quality or CFX dual-control-volume expansion measure. Diagnostic flags here are review screens, not universal industrial acceptance criteria.</p><details><summary>Hub, middle and shroud slabs</summary>"""
        + _table(
            [
                "Case / level",
                "Region",
                "max skew",
                "min orth",
                "ratio p95",
                "ratio max",
            ],
            regions,
        )
        + "</details>"
    )
    body.append(
        "<h3>Where the expansion outliers occur</h3>"
        + _table(
            [
                "Case / level",
                "Ratio >5 in inflation",
                "Ratio >5 in core",
                "Affected 2D columns",
                "2D area-ratio max",
                "Inflation/core interface max",
            ],
            outliers,
        )
    )
    body.append(
        "<p>The high expansion tail lies in a small set of columns classified as inflation topology. Localization places every ratio-above-five column near the rounded trailing edges, within approximately the final 3% of each wall’s reference-chart streamwise extent; some outer cells extend slightly beyond the metal tip. The ordinary inflation/core interface has substantially smaller area jumps. The next quality improvement should smooth tangential wall-size changes through the rounded-cap fans and assess their layer topology, then recheck the physical sweep. Inflation membership is reconstructed from reference topology; the Worst cell button exposes the actual local mesh. This benchmark does not change or relax those layers.</p>"
    )
    body.append(
        "<h3>Achieved physical endwall first height</h3>"
        + _table(
            [
                "Case / level",
                "Wall",
                "Target [mm]",
                "Min [mm]",
                "Median [mm]",
                "Max [mm]",
                "Max error [%]",
            ],
            walls,
        )
    )
    blade = []
    for row in rows:
        for wall, v in row["audit"]["blade_first_layer"]["walls"].items():
            s = v["physical_normal_height_mm"]
            ratio = v["physical_normal_over_chart_height"]
            blade.append(
                [
                    f"{LABELS[row['case']]} · {row['level']}",
                    wall,
                    fmt(v["chart_first_height_mm"]),
                    fmt(s["p05"]),
                    fmt(s["median"]),
                    fmt(s["p95"]),
                    fmt(ratio["min"]),
                    fmt(ratio["max"]),
                ]
            )
    body.append(
        "<details><summary>Blade physical first-row height versus chart input</summary>"
        + _table(
            [
                "Case / level",
                "Wall",
                "Chart h1 [mm]",
                "Physical p05 [mm]",
                "Physical median [mm]",
                "Physical p95 [mm]",
                "Min / chart",
                "Max / chart",
            ],
            blade,
        )
        + "<p>Full first-row height is projected on the actual discrete swept wall-face normal. It is not cell-centroid wall distance and is not an analytic CAD-normal measurement. The variation confirms that chart h1 does not prescribe a uniform 3D blade-normal height. A turbulence-model/y+ workflow still needs physical wall-distance control and verification.</p></details></section>"
    )
    body.append(
        '<section class="card" id="export"><h2>Export and reload audit</h2><div class="success">All six cases pass native MSH reload, CGNS/ADF connectivity and meter-unit coordinate checks, boundary-face coverage and periodic mapping checks.</div>'
    )
    exported = []
    for row in rows:
        ex = row["audit"]["export_reload"]
        exported.append(
            [
                f"{LABELS[row['case']]} · {row['level']}",
                fmt(ex["native_coordinate_max_error_mm"]),
                fmt(ex["cgns_coordinate_max_error_m"]),
                fmt(row["quality"]["max_periodic_error_mm"]),
                fmt(ex["native_connectivity_exact"] and ex["cgns_connectivity_exact"]),
                ", ".join(row["quality"]["boundary_names"]),
            ]
        )
    body.append(
        _table(
            [
                "Case / level",
                "MSH error [mm]",
                "CGNS error [m]",
                "Periodic error [mm]",
                "Connectivity",
                "Physical patches",
            ],
            exported,
        )
    )
    body.append(
        "<p>CGNS volume cells, coordinates and BC ranges were re-read from the serialized ADF tree. Coordinates use meters in CGNS and millimeters in native artifacts. Periodic maps/transforms are included; the solver still needs its periodic-pair setup. This is an internal format/geometry audit, not evidence of a successful Fluent/CFX solver import. Named blade and splitter walls remain distinct.</p><p>This benchmark used the kernel’s Python CGNS export API. Subsequent app integration now includes impeller.cgns and its export audit in every completed impeller mesh ZIP. The recorded generation/cache timings predate automatic CGNS delivery and exclude that extra export stage.</p></section>"
    )
    body.append(
        '<section class="card" id="performance"><h2>Cost and reference-mesh reuse</h2>'
    )
    timing = []
    for row in rows:
        t = row["timings"]
        v = row["volume_timings"]
        timing.append(
            [
                f"{LABELS[row['case']]} · {row['level']}",
                fmt(t.get("reference_generation_s", 0)),
                fmt(v["span_mapping_s"]),
                fmt(v["endwall_redistribution_and_save_s"]),
                fmt(v["assemble_volume_s"]),
                fmt(v["validate_volume_s"]),
                fmt(v["collect_and_analyze_quality_s"]),
                fmt(v["write_volume_and_reports_s"] + v["browser_surfaces_s"]),
                fmt(row["generation_s"]),
                fmt(row["audit_s"]),
                fmt(row["peak_rss_gib"]),
            ]
        )
    body.append(
        _table(
            [
                "Case / level",
                "2D [s]",
                "Map [s]",
                "Endwalls [s]",
                "Assemble [s]",
                "Validate [s]",
                "Quality [s]",
                "Write [s]",
                "Total [s]",
                "Export audit [s]",
                "Sampled peak RSS [GiB]",
            ],
            timing,
        )
    )
    body.append(
        f"""<p>For the paired main-only case, changing only 3D settings (endwall first height 0.65 mm and minimum 32 span layers) took <strong>{cache['cold_seconds']:.2f} s cold</strong> and <strong>{cache['warm_seconds']:.2f} s with reference reuse</strong>: {cache['speedup']:.2f}× faster, or {cache['saved_percent']:.1f}% less wall time. Restoring the verified 2D artifacts took {warm['timings']['reference_restore_s']:.3f} s. The saved reference bytes match the original, and every reference, volume and span-grid NPZ array matches the cold run exactly.</p>
<p>The worker now shares an immutable, hash-verified 2D reference cache. Geometry, splitter settings, 2D inputs, Gmsh/NumPy/SciPy versions, TurboDash source-policy hashes and the actual ScaMesh backend source hashes are part of its identity. Deformation method, span counts and endwall controls are excluded because they belong to 3D. The output job still has its complete geometry/settings identity. Incomplete or corrupt cache entries are rejected; jobs retain independent artifact copies. Entries expire after 24 hours.</p>
<p>Quality analysis and 2D generation are substantial costs in these runs. RBF mapping is not the sole bottleneck. The cache removes repeated 2D generation; it does not claim a speedup for full-volume quality or export checks. Follow-up optimization should profile face-adjacency analysis and serialization before changing the deformation method. These paired timings are single measurements on a shared workstation, not a statistically controlled speedup study.</p>"""
    )
    independent = independent_regeneration_comparison()
    delta = independent["volume_data.npz"]["point_set_max_difference_mm"]
    body.append(
        f"<p>The exact pair seeds the warm cache from the paired cold run’s own completed reference. An earlier independent-regeneration check had equivalent connectivity after node renumbering, but free-core positions varied by up to {delta:.6g} mm in 3D. Reusing an older equivalent reference therefore need not be byte-identical to a new Gmsh optimization. The cache itself copies verified reference bytes without alteration. A separate real app subprocess check also produced identical reference, volume and span-grid arrays from this paired cache.</p>"
    )
    body.append(
        "<details><summary>Environment and reproducibility</summary><pre>"
        + html.escape(json.dumps(metadata, indent=2))
        + "</pre><p>For a fresh repetition, run <code>.venv/Scripts/python.exe development/meshing_controls/industrial_validation/run_validation.py --output build/impeller_cfd_validation_repeat</code>, then build with <code>build_report.py --input build/impeller_cfd_validation_repeat</code>. Inputs, profiles, raw arrays and audits for this report are retained under <code>build/impeller_cfd_validation/</code>. Sampled peak RSS uses a 0.2-second polling interval and includes generation and export audits.</p><p>The numerical TurboDash source hashes were replayed against every captured input key. The matrix used cache identity v1; the final paired cache check uses v2, which adds external ScaMesh source and library-version dependencies without changing the numerical mesh policy. A source inventory and external backend hashes are saved with the evidence.</p><pre>"
        + html.escape(json.dumps(inventory["record_checks"], indent=2))
        + "</pre></details></section>"
    )
    body.append(
        """<section class="card" id="readiness"><h2>Is this sufficient for industrial CFD?</h2>
<p><strong>For the tested impeller family, the result is credible input for a supervised CFD trial. It is not yet enough to call the app an industrially qualified, general-purpose CFD mesher.</strong> Six valid meshes and successful format audits establish a useful baseline. They do not establish a suitable turbulence-model wall resolution, captured wakes/separation, successful solver import or converged engineering outputs.</p>
<ol><li><strong>Resolve the local expansion tail.</strong> Inspect the rounded trailing-edge inflation columns and improve tangential sizing/fan grading with the maintained 2D-mesher work. Recheck all spanwise volume faces afterward.</li>
<li><strong>Make CFD refinement systematic.</strong> Use achieved effective ratios in solution-convergence analysis, preserve comparable curvature and algorithm policies, and control span counts from measured coarse resolution when targeting a particular ratio. The automatic mesher currently produces unequal cell-count refinement.</li>
<li><strong>Close the wall-resolution gap.</strong> Introduce verified physical blade-normal spacing/y+ targets and first-cell-center distances. Endwall first heights already match their physical input well; blade chart offsets have a different meaning.</li>
<li><strong>Run the target solver.</strong> Import the native exports in the intended solver, pair periodic boundaries, select turbulence/wall treatment and establish mass balance, residual behavior, pressure ratio, efficiency and loss convergence across the mesh family.</li>
<li><strong>Broaden qualification.</strong> Cover cut-off edges, other thickness laws, splitter lengths, rake/twist, blade counts and downstream pinch. The present model has no tip-clearance mesh, so it cannot qualify an unshrouded tip-leakage workflow.</li></ol>
<h3>Primary guidance used for interpretation</h3>
<p><a href="https://ansyshelp.ansys.com/public/views/secured/corp/v251/en/flu_ug/flu_ug_GridQuality.html">Ansys Fluent mesh requirements and quality</a> explains solver-specific quality definitions and the role of orthogonality, smoothness and cell distribution. TurboDash's values are not asserted to be identical to Fluent's enhanced metrics.</p>
<p><a href="https://ansyshelp.ansys.com/public/Views/Secured/corp/v242/en/cfx_mod/i1323480.html">Ansys CFX measures of mesh quality</a> emphasizes that useful orthogonality, expansion and aspect-ratio measures depend on the solver discretization. This supports treating the reported geometric screens as diagnostics rather than certification.</p>
<p><a href="https://www.grc.nasa.gov/www/wind/valid/tutorial/spatconv.html">NASA/NPARC spatial grid-convergence guidance</a> supports refining relevant spacings consistently and using achieved refinement measures for unstructured grids. Assessing solution convergence requires actual CFD solutions on the grids; mesh statistics alone cannot establish it.</p></section>"""
    )
    importmap, license_text = _inline_three()
    template = """<!doctype html><html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>TurboDash impeller CFD-readiness validation</title><style>__CSS__</style>__IMPORTS__</head><body><header><strong>TurboDash · Impeller mesh validation</strong><nav><a href="#findings">Findings</a><a href="#meshes">Actual meshes</a><a href="#quality">Quality</a><a href="#export">Exports</a><a href="#performance">Performance</a><a href="#readiness">CFD readiness</a></nav></header><main>__BODY__<details><summary>Three.js license</summary><pre>__LICENSE__</pre></details></main><script id="mesh-data" type="application/json">__DATA__</script><script type="module">__JS__</script></body></html>"""
    document = (
        template.replace(
            "__CSS__", (HERE / "report_viewer.css").read_text(encoding="utf-8")
        )
        .replace("__IMPORTS__", importmap)
        .replace("__BODY__", "".join(body))
        .replace("__LICENSE__", html.escape(license_text))
        .replace("__DATA__", json.dumps(payload, separators=(",", ":")))
        .replace("__JS__", (HERE / "report_viewer.js").read_text(encoding="utf-8"))
    )
    REPORT.write_text(document, encoding="utf-8")
    print(
        json.dumps(
            {
                "report": str(REPORT),
                "size_mib": REPORT.stat().st_size / 1024**2,
                "cache": cache,
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=OUT)
    parser.add_argument("--report", type=Path, default=REPORT)
    args = parser.parse_args()
    OUT = args.input.resolve()
    REPORT = args.report.resolve()
    build()
