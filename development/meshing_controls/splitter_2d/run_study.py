"""Build 3D main/splitter geometry, mesh midspan in 2D, and write one HTML report.

Run from the repository root with its prepared Python environment. All geometry,
meshing, compact controls and rendering implementations are imported from
TurboDash; this script owns only the reproducible experiment and its artifacts.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import sys
from time import perf_counter

import numpy as np

ROOT = next(p for p in Path(__file__).resolve().parents if (p / "pyproject.toml").is_file())
sys.path.insert(0, str(ROOT))
HERE = Path(__file__).resolve().parent


def json_default(value):
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    raise TypeError(type(value).__name__)


def write_json(path, value):
    path.write_text(json.dumps(value, indent=2, default=json_default), encoding="utf-8")


def assess_transition(level):
    """Measure exit shape independently of the requested size-field targets."""
    from turbodash.meshing.kernel.meshing.quality import edge_topology

    cells = [cell for kind in sorted(level["cells"]) for cell in level["cells"][kind]]
    data, xy = level["cell_data"], level["xy"]
    mask, family, area = data["reconstructed_inflation"], data["inflation_wall"], data["area_mm2"]
    names = list(level["report"]["inflation_by_wall"])
    aspects, core_skew = [], []
    for edge, adjacent in edge_topology(cells).items():
        if len(adjacent) != 2:
            continue
        i, j = adjacent[0][0], adjacent[1][0]
        if mask[i] == mask[j]:
            continue
        wall, core = (i, j) if mask[i] else (j, i)
        if not 0 <= family[wall] < len(names):
            continue
        aspects.append(float(np.sum((xy[edge[1]] - xy[edge[0]]) ** 2) / area[wall]))
        core_skew.append(float(data["equiangle_skewness"][core]))
    measured = {"exit_aspect_proxy_p95": float(np.quantile(aspects, .95)),
                "interface_core_skewness_p95": float(np.quantile(core_skew, .95)),
                "interface_area_ratio_p95": max(q["p95"] for q in level["report"]["inflation_core_area_ratio_by_wall"].values()),
                "minimum_scaled_jacobian": level["validation"]["minimum_scaled_jacobian"],
                "maximum_skewness": level["report"]["quality"]["all_cells"]["equiangle_skewness"]["max"]}
    # Explicit study review targets, not universal CFD or geometry restrictions.
    targets = {"minimum_scaled_jacobian_at_least": .2, "maximum_skewness_at_most": .75,
               "exit_aspect_proxy_p95_at_most": 2.5, "interface_area_ratio_p95_at_most": 2.0}
    passed = bool(measured["minimum_scaled_jacobian"] >= .2
                  and measured["maximum_skewness"] <= .75
                  and measured["exit_aspect_proxy_p95"] <= 2.5
                  and measured["interface_area_ratio_p95"] <= 2.0)
    return {"measured": measured, "review_targets": targets, "passed": passed,
            "note": "Exit shape proxy is shared edge length squared / last inflation cell area; fan/merged membership remains reconstructed."}


def geometry_data(passage, directory):
    from turbodash.geometry.impeller.output import blade_surface, _write_stl

    directory.mkdir(parents=True, exist_ok=True)
    surfaces, correspondence = [], {}
    for name, family in (("main_blade", passage.geometry), ("splitter", passage.geometry.splitter)):
        if family is None:
            continue
        surface = blade_surface(family, validate_geometry=False)
        _write_stl(surface, directory / f"{name}.stl", length_units="mm")
        surfaces.append({"name": name, "xyz": surface.vertices * 1000,
                         "triangles": surface.faces})
        section = passage.sections[name]
        origin = float(getattr(section.mapping, "main_prime_start", 0.0))
        errors = []
        for side in ("plus", "minus"):
            chart = getattr(section, side + "_chart") + [origin, 0]
            q = -passage.mapping.reference_radius * chart[:, ::-1]
            actual = passage.mapping.map_points(q, passage.span_fraction)
            errors.extend(np.linalg.norm(actual - getattr(section, side) * 1000, axis=1))
        correspondence[name] = float(np.max(errors))
    arrays = {f"{s['name']}_xyz_mm": s["xyz"] for s in surfaces}
    arrays.update({f"{s['name']}_triangles": s["triangles"] for s in surfaces})
    np.savez_compressed(directory / "surfaces.npz", **arrays)
    return {"surfaces": surfaces, "reference_radius_mm": passage.mapping.reference_radius,
            "pitch_mm": passage.mapping.pitch, "units": "mm",
            "wall_contours": {name: np.column_stack((p["blade_curve"]["x"], p["blade_curve"]["y"]))
                              for name, p in passage.wall_blades.items()},
            "midspan_lines": {name: passage.mapping.map_points(np.column_stack((p["blade_curve"]["x"], p["blade_curve"]["y"])), passage.span_fraction).tolist()
                              for name, p in passage.wall_blades.items()},
            "midspan_correspondence_max_error_mm": correspondence,
            "placement": passage.placement}


def generate_level(passage, target_size, first_height, growth_ratio, output):
    import gmsh
    from turbodash.meshing.controls import resolve_controls
    from turbodash.meshing.kernel.meshing.mesh_3d import generate_section
    from turbodash.meshing.kernel.meshing.mesh_2d import compute_mesh_report
    from turbodash.meshing.kernel.meshing.quality import edge_topology

    started = perf_counter()
    resolved = resolve_controls(passage.wall_blades["main_blade"], passage.curves,
        target_size=target_size, first_height=first_height, growth_ratio=growth_ratio,
        wall_blades=passage.wall_blades)
    numerics = resolved["numerics"]
    output.mkdir(parents=True, exist_ok=True)
    gmsh.initialize()
    try:
        gmsh.option.setNumber("General.Terminal", 0)
        gmsh.option.setNumber("General.Verbosity", numerics.get("verbosity", 2))
        section = generate_section(passage.wall_blades["main_blade"], passage.curves,
                                   numerics, wall_blades=passage.wall_blades,
                                   progress=lambda label, fraction=None: print("  " + label, flush=True))
        report = compute_mesh_report(section["surface_tag"], section["boundary_curve_tags"],
            inflation=numerics["inflation_layers"], wall_names=section["wall_names"])
        data = report.pop("cell_data")
        cells = [cell for block in section["cells"].values() for cell in block]
        owners = edge_topology(cells)
        xy = section["xy"]
        periodic_error = float(np.max(np.linalg.norm(
            xy[section["slave"]] - xy[section["master"]] - [passage.mapping.pitch, 0], axis=1)))
        first_error = max(max(abs(q["first_height_mm"][k] / first_height - 1)
                              if q["first_height_mm"].get(k) is not None else float("inf")
                              for k in ("min", "max"))
                          for q in report["inflation_by_wall"].values())
        coverage = {name: q["wall_edge_coverage_fraction"] for name, q in report["inflation_by_wall"].items()}
        validation = {"minimum_scaled_jacobian": report["quality"]["all_cells"]["scaled_jacobian"]["min"],
            "connected_fluid_regions": report["summary"]["connected_cell_regions"],
            "euler_characteristic": int(len(xy) - len(owners) + len(cells)),
            "expected_euler_characteristic": 1 - len(passage.wall_blades),
            "periodic_node_pairs": len(section["slave"]),
            "periodic_max_error_mm": periodic_error,
            "maximum_relative_first_height_error": first_error,
            "wall_inflation_coverage": coverage,
            "concave_cells": report["summary"]["concave_cells"]}
        validation["passed"] = bool(validation["minimum_scaled_jacobian"] > 0
            and validation["connected_fluid_regions"] == 1
            and validation["euler_characteristic"] == validation["expected_euler_characteristic"]
            and periodic_error < 1e-7 and first_error < .05
            and min(coverage.values()) >= .95 and validation["concave_cells"] == 0)
        report.update(resolved_controls=resolved["diagnostics"], configuration=numerics,
                      validation=validation, core_transition=section["transition"])
        gmsh.write(str(output / "passage.msh"))
    finally:
        gmsh.finalize()
    elapsed = perf_counter() - started
    arrays = {"xy": section["xy"], "slave": section["slave"], "master": section["master"]}
    arrays.update({f"cells_{kind}": values for kind, values in section["cells"].items()})
    arrays.update({f"boundary_{name}": values for name, values in section["boundaries"].items()})
    np.savez_compressed(output / "section.npz", **arrays)
    np.savez_compressed(output / "cell_data.npz", **data)
    write_json(output / "report.json", report)
    return {"xy": section["xy"], "cells": section["cells"], "boundaries": section["boundaries"],
        "slave": section["slave"], "master": section["master"], "cell_data": data,
        "report": report, "controls": resolved["diagnostics"], "validation": validation,
        "timing_seconds": elapsed, "target_size_mm": target_size, "first_height_mm": first_height,
        "growth_ratio": growth_ratio}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-case", type=Path,
        default=HERE.parent / "data/impeller/source_case.yaml")
    parser.add_argument("--output", type=Path, default=HERE / "data")
    parser.add_argument("--report", type=Path,
        default=HERE.parent / "impeller_main_blade_splitter_midspan.html")
    parser.add_argument("--target-size", type=float, help="Coarse core target in reference-chart mm; default chord/8")
    parser.add_argument("--first-height", type=float, help="Coarse first height in reference-chart mm; default chord/1000")
    parser.add_argument("--growth-ratio", type=float, default=1.2)
    parser.add_argument("--refinement-ratio", type=float, default=1.4)
    parser.add_argument("--splitter-length-fraction", type=float, default=.7)
    parser.add_argument("--report-only", action="store_true", help="Rebuild HTML from the saved meshes without running Gmsh")
    args = parser.parse_args()
    if not np.isfinite(args.refinement_ratio) or args.refinement_ratio <= 1:
        parser.error("--refinement-ratio must exceed one")
    from turbodash.geometry.impeller import load_config
    from turbodash.geometry.impeller.splitter_meshing import build_wall_passage
    from turbodash.meshing.controls import next_refinement_scale
    from turbodash.visualization.splitter_mesh_report import write_report
    import yaml

    config = load_config(args.source_case.resolve())
    config["construction"].update(splitters=True, splitter_length_fraction=args.splitter_length_fraction)
    passage = build_wall_passage(config)
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=True)
    stored = None
    if args.report_only:
        stored = json.loads((output / "manifest.json").read_text(encoding="utf-8"))
        if load_config(output / "source_case.yaml") != passage.geometry.config:
            raise ValueError("The saved meshes use another geometry. Run without --report-only to regenerate them.")
        args.refinement_ratio = stored["requested_refinement"]
    (output / "source_case.yaml").write_text(yaml.safe_dump(passage.geometry.config, sort_keys=False), encoding="utf-8")
    geometry = geometry_data(passage, output / "geometry")
    base_target = passage.mapping.reference_chord / 8 if args.target_size is None else args.target_size
    base_first = passage.mapping.reference_chord / 1000 if args.first_height is None else args.first_height
    levels, attempts = [], []
    previous_scale = 1.0
    for number, label in enumerate(("Coarse", "Medium", "Fine")):
        if args.report_only:
            folder = output / f"level_{number}"
            metadata = stored["levels"][number]
            with np.load(folder / "section.npz", allow_pickle=False) as saved:
                section = {key: saved[key] for key in saved.files}
            with np.load(folder / "cell_data.npz", allow_pickle=False) as saved:
                data = {key: saved[key] for key in saved.files}
            report = json.loads((folder / "report.json").read_text(encoding="utf-8"))
            candidate = {**metadata, "xy": section["xy"],
                "cells": {int(key[6:]): value for key, value in section.items() if key.startswith("cells_")},
                "boundaries": {key[9:]: value for key, value in section.items() if key.startswith("boundary_")},
                "slave": section["slave"], "master": section["master"], "cell_data": data,
                "report": report, "controls": report["resolved_controls"],
                "growth_ratio": report["resolved_controls"]["inputs"]["growth_ratio"]}
            candidate["effective_refinement"] = (float(np.sqrt(report["summary"]["fluid_cells"] /
                levels[-1]["report"]["summary"]["fluid_cells"])) if number else None)
            levels.append(candidate)
            attempts = stored["attempts"]
            continue
        scale = 1.0 if number == 0 else previous_scale * args.refinement_ratio
        desired_count = None if number == 0 else levels[-1]["report"]["summary"]["fluid_cells"] * args.refinement_ratio**2
        # A bounded count-feedback search handles changes in discrete layer
        # counts. Both dimensional inputs scale together; growth and geometry
        # stay fixed. No per-level mesh settings are adjusted by hand.
        candidates = []
        for attempt in range(5 if number else 1):
            print(f"{label}: resolution scale {scale:.5f}, attempt {attempt + 1}", flush=True)
            folder = output / f"level_{number}"
            candidate = generate_level(passage, base_target / scale, base_first / scale,
                                       args.growth_ratio, folder)
            count = candidate["report"]["summary"]["fluid_cells"]
            effective = None if not number else float(np.sqrt(count / levels[-1]["report"]["summary"]["fluid_cells"]))
            entry = {"level": number, "attempt": attempt + 1, "resolution_scale": scale,
                     "cells": count, "effective_refinement": effective,
                     "valid": candidate["validation"]["passed"]}
            attempts.append(entry)
            candidates.append((candidate, scale, entry))
            print(json.dumps(entry), flush=True)
            if not number or abs(effective / args.refinement_ratio - 1) <= .03:
                break
            observed = [(item["resolution_scale"], item["cells"]) for item in attempts if item["valid"]]
            scale = next_refinement_scale(observed, desired_count)
        valid = [c for c in candidates if c[0]["validation"]["passed"]]
        if not valid:
            raise RuntimeError(f"{label} mesh failed its recorded numerical checks; inspect {folder / 'report.json'}")
        chosen = min(valid, key=lambda c: abs((c[2]["effective_refinement"] or args.refinement_ratio) / args.refinement_ratio - 1))
        candidate, previous_scale, chosen_attempt = chosen
        if chosen is not candidates[-1]:
            # Retain only accepted files; regenerate the selected deterministic
            # candidate instead of publishing artifacts from a rejected probe.
            candidate = generate_level(passage, base_target / previous_scale, base_first / previous_scale,
                                       args.growth_ratio, output / f"level_{number}")
        effective = (float(np.sqrt(candidate["report"]["summary"]["fluid_cells"] /
                     levels[-1]["report"]["summary"]["fluid_cells"])) if number else None)
        candidate.update(label=label, resolution_scale=previous_scale, effective_refinement=effective)
        candidate["validation"]["refinement_within_target_tolerance"] = bool(not number or
            abs(effective / args.refinement_ratio - 1) <= .03)
        candidate["report"]["validation"] = candidate["validation"]
        write_json(output / f"level_{number}" / "report.json", candidate["report"])
        levels.append(candidate)
    for number, level in enumerate(levels):
        transition_quality = assess_transition(level)
        level["validation"]["transition_quality"] = transition_quality
        level["report"]["validation"] = level["validation"]
        write_json(output / f"level_{number}" / "report.json", level["report"])
    study = {"title": "Impeller main blade and splitter: midspan mesh study",
        "source_config": passage.geometry.config, "source_path": str(args.source_case.resolve()),
        "source_sha256": hashlib.sha256(args.source_case.read_bytes()).hexdigest(),
        "geometry": geometry, "levels": levels, "refinement_ratio": args.refinement_ratio,
        "attempts": attempts,
        "refinement_policy": "Scale target size and first height together; keep maximum growth fixed. Start at the requested linear refinement, then use measured cell counts in a bounded power-law/bracket search (at most five attempts per level, 3% effective-ratio tolerance).",
        "phases": [{"title": "Phase 1: 3D geometry and 2D midspan meshes", "status": "complete",
                    "items": [{"text": text, "done": True} for text in
                        ("Authoritative main/splitter geometry in a common chart",
                         "One main pitch, two named walls and one connected fluid region",
                         "Shared compact controls with gap-aware inflation",
                         "Three refinement levels and per-wall numerical diagnostics",
                         "One reproducible script and a standalone interactive report")]},
                   {"title": "Phase 2: full 3D mesh and splitter deformation", "status": "pending",
                    "items": ["Review remaining 2D area jumps and the conservative common stack",
                              "Track material coordinates and inflation ownership for both walls",
                              "Prescribe both collars and solve the shared 3D core deformation",
                              "Check volume quality, physical wall spacing, periodicity and export"]},
                   {"title": "Phase 3: efficient web-app mesher integration", "status": "pending",
                    "items": ["Use the same controls and multi-wall kernel in the mesher tab",
                              "Keep worker jobs, prepared geometry and browser data efficient",
                              "Test job management, downloads and single-blade compatibility"]},
                   {"title": "Phase 4: broader robustness and CFD review", "status": "pending",
                    "items": ["Exercise splitter length, rake, thickness, blade count and narrow gaps",
                              "Review refinement, remaining area jumps and CFD solution independence"]}]}
    study["provenance"] = {"source_case": str(args.source_case.resolve().relative_to(ROOT))
        if args.source_case.resolve().is_relative_to(ROOT) else args.source_case.name,
        "source_sha256": study["source_sha256"], "splitter_length_fraction": args.splitter_length_fraction,
        "main_blade_count": passage.geometry.blade_count, "span_fraction": passage.span_fraction,
        "placement": passage.placement, "chart_to_xyz_max_error_mm": geometry["midspan_correspondence_max_error_mm"],
        "native_mesh_kernel": "turbodash.meshing.kernel.meshing",
        "control_resolver": "turbodash.meshing.controls.resolve_controls",
        "sizing_policy": levels[0]["controls"]["policy"], "attempts": attempts}
    baseline_path = HERE / "baseline_transition_metrics.json"
    if baseline_path.is_file():
        baseline = json.loads(baseline_path.read_text(encoding="utf-8"))
        from turbodash.geometry.impeller.config import config_fingerprint
        same_geometry = baseline.get("geometry_fingerprint") == config_fingerprint(passage.geometry.config)
        same_inputs = all(np.isclose(levels[0]["controls"]["inputs"].get(name, np.nan), value,
                                     rtol=1e-12, atol=0)
                          for name, value in baseline.get("coarse_inputs", {}).items())
        if same_geometry and same_inputs:
            study["transition_comparison"] = {"baseline": baseline["levels"], "note": baseline["note"]}
    largest_jump = max(q["max"] for level in levels
                       for q in level["report"]["inflation_core_area_ratio_by_wall"].values())
    study["assessment"] = [
        "All three meshes pass the recorded topology, positive-Jacobian, periodicity and first-height checks.",
        "Measured effective refinement factors: " + ", ".join(f"{level['effective_refinement']:.4f}" for level in levels[1:]) + f" (requested {args.refinement_ratio:.4f}).",
        "Both blade walls have at least 95% reconstructed inflation coverage at every level; see the measured coverage table.",
        "First height and target size are refined together. Maximum growth remains 1.2 by default; the curvature policy may reduce actual growth.",
        "Blade spacing now responds to the resolved last inflation height: a dimensionless tangential/normal target of two avoids handing very long inflation edges to the isotropic core. The first height and available normal stack extent are preserved.",
        f"The largest measured inflation/core area ratio is {largest_jump:.3f}. Remaining localized jumps can be inspected with Worst interface for each wall; a hard equal-area boundary is not imposed.",
        "The common stack is limited by sampled clearance to the other wall, periodic blade copies and passage boundaries. This is a conservative global allowance, not independent local stack adaptation."]
    study["assessment"].append("Transition review targets (minimum scaled Jacobian ≥0.2, maximum skewness ≤0.75, exit-shape proxy p95 ≤2.5 and each wall's interface-area p95 ≤2) pass at "
        + str(sum(level["validation"]["transition_quality"]["passed"] for level in levels)) + " of three levels. These are study review targets, not universal CFD guarantees.")
    args.report.resolve().parent.mkdir(parents=True, exist_ok=True)
    write_report(args.report.resolve(), study)
    manifest = {"source_sha256": study["source_sha256"], "report": str(args.report.resolve()),
        "geometry": {k: v for k, v in geometry.items() if k not in ("surfaces", "wall_contours", "midspan_lines")},
        "refinement_policy": study["refinement_policy"], "requested_refinement": args.refinement_ratio,
        "attempts": attempts, "levels": [{k: level[k] for k in ("label", "resolution_scale", "effective_refinement", "target_size_mm", "first_height_mm", "validation", "timing_seconds")} | {"cells": level["report"]["summary"]["fluid_cells"]} for level in levels]}
    manifest["report_sha256"] = hashlib.sha256(args.report.resolve().read_bytes()).hexdigest()
    manifest["file_sha256"] = {str(path.relative_to(output)).replace("\\", "/"):
        hashlib.sha256(path.read_bytes()).hexdigest() for path in sorted(output.rglob("*"))
        if path.is_file() and path.name != "manifest.json"}
    write_json(output / "manifest.json", manifest)
    print(f"Report: {args.report.resolve()}", flush=True)


if __name__ == "__main__":
    main()
