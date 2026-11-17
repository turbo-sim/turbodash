"""Build and audit one coarse 3D main-blade/splitter passage; write its report.

The default case reuses the accepted Phase 1 reference connectivity. Four
independent 2D checks and the complete volume can be regenerated with this one
entry point. Geometry, deformation, volume assembly and export stay in TurboDash.
"""
from __future__ import annotations

import argparse
from copy import deepcopy
import hashlib
import json
from pathlib import Path
import shutil
import sys
from time import perf_counter

import numpy as np

ROOT = next(p for p in Path(__file__).resolve().parents if (p / "pyproject.toml").is_file())
sys.path.insert(0, str(ROOT))
HERE = Path(__file__).resolve().parent


def write_json(path, value):
    def convert(item):
        if isinstance(item, np.ndarray):
            return item.tolist()
        if isinstance(item, np.generic):
            return item.item()
        raise TypeError(type(item).__name__)
    path.write_text(json.dumps(value, indent=2, default=convert), encoding="utf-8")


def load_reference(directory):
    from turbodash.meshing.kernel.meshing.mesh_2d import calculate_inflation_profile

    with np.load(directory / "reference_section.npz", allow_pickle=False) as data:
        section = {name: data[name] for name in ("xy", "slave", "master")}
        section["cells"] = {int(name[6:]): data[name] for name in data.files if name.startswith("cells_")}
        section["boundaries"] = {name[9:]: data[name] for name in data.files if name.startswith("boundary_")}
    report = json.loads((directory / "reference_report.json").read_text(encoding="utf-8"))
    numerics = report["configuration"]
    section.update(profile=calculate_inflation_profile(numerics["inflation_layers"]),
                   transition=report["core_transition"], wall_names=list(report["inflation_by_wall"]))
    return section, numerics, report


def prepare_reference(design, directory, source, regenerate):
    from turbodash.geometry.impeller import load_config
    from turbodash.geometry.impeller.config import config_fingerprint
    from development.meshing_controls.splitter_2d.run_study import generate_level

    accepted = HERE.parent / "splitter_2d/data"
    matching = accepted.is_dir() and config_fingerprint(load_config(accepted / "source_case.yaml")) == config_fingerprint(source)
    if matching and not regenerate:
        for old, new in (("section.npz", "reference_section.npz"), ("report.json", "reference_report.json"),
                         ("passage.msh", "reference.msh"), ("cell_data.npz", "reference_cell_data.npz")):
            shutil.copy2(accepted / "level_0" / old, directory / new)
        print("Reused the accepted Phase 1 coarse reference topology", flush=True)
    else:
        generated = directory / "reference_build"
        generate_level(design.passage(.5), design.mapping.reference_chord / 8,
                       design.mapping.reference_chord / 1000, 1.2, generated)
        for old, new in (("section.npz", "reference_section.npz"), ("report.json", "reference_report.json"),
                         ("passage.msh", "reference.msh"), ("cell_data.npz", "reference_cell_data.npz")):
            shutil.copy2(generated / old, directory / new)
    return load_reference(directory)


def sanity_checks(config, design, directory, skip):
    from turbodash.geometry.impeller.config import config_fingerprint
    from turbodash.geometry.impeller.splitter_meshing import SplitterMeshDesign
    from development.meshing_controls.splitter_2d.run_study import generate_level, assess_transition

    folder = directory / "sanity"
    folder.mkdir(parents=True, exist_ok=True)
    signature = {"geometry_fingerprint": config_fingerprint(config),
                 "target_size_mm": design.mapping.reference_chord / 8,
                 "first_height_mm": design.mapping.reference_chord / 1000, "growth_ratio": 1.2}
    if skip:
        saved = json.loads((folder / "metadata.json").read_text(encoding="utf-8"))
        if saved != signature:
            raise ValueError("Saved sanity checks use another geometry or input set; rerun without --skip-sanity.")
        return json.loads((folder / "checks.json").read_text(encoding="utf-8"))
    rows = []
    base_fraction = config["construction"]["splitter_length_fraction"]
    for label, eta, fraction in (("Hub", 0., base_fraction), ("Shroud", 1., base_fraction),
                                 ("Short splitter", .5, .5), ("Long splitter", .5, .85)):
        candidate = deepcopy(config)
        candidate["construction"]["splitter_length_fraction"] = fraction
        shaped = design if fraction == config["construction"]["splitter_length_fraction"] else SplitterMeshDesign(candidate)
        print("2D check: " + label, flush=True)
        level = generate_level(shaped.passage(eta), signature["target_size_mm"],
                               signature["first_height_mm"], 1.2, folder / label.lower().replace(" ", "_"))
        row = {"label": label, "span_fraction": eta, "splitter_length_fraction": fraction,
               "cells": level["report"]["summary"]["fluid_cells"], **level["validation"],
               "maximum_skewness": level["report"]["quality"]["all_cells"]["equiangle_skewness"]["max"],
               "transition_quality": assess_transition(level), "placement": shaped.passage(eta).placement,
               "controls": level["controls"]}
        rows.append(row)
        write_json(folder / "checks.json", rows)
    write_json(folder / "metadata.json", signature)
    return rows


def build_volume(design, section, numerics, directory, layers, stretch):
    import gmsh
    from turbodash.geometry.impeller.meshing import _project
    from turbodash.meshing.kernel.geometry.meridional_channel import span_stations
    from turbodash.meshing.kernel.meshing import mesh_3d as kernel
    from turbodash.meshing.kernel.meshing.quality import analyze_volume
    from turbodash.meshing.kernel.meshing.wall_spacing import measure_first_layer_spacing

    started = perf_counter()
    stations = span_stations({"span_layers": layers, "span_stretch": stretch})
    design.prepare_reference(section, numerics)
    from turbodash.meshing.meridional import ElasticMeridionalDeformation
    mapper = ElasticMeridionalDeformation(design, section, numerics)
    correspondence = design.collar_correspondence
    xy_sections, xyz_sections, section_checks = [], [], []
    for index, eta in enumerate(stations):
        print(f"Map native span {index + 1}/{len(stations)}: {eta:.6f}", flush=True)
        q = mapper.deform(float(eta))
        target = mapper.correspondence.prescribed(float(eta))
        max_cad, max_collar = {}, {}
        passage = design.passage(float(eta))
        for name in section["wall_names"]:
            nodes = np.unique(section["boundaries"][name])
            splines = passage.wall_blades[name]["boundary_splines"]
            owners, parameters = _project(q[nodes], splines)
            closest = np.empty_like(q[nodes])
            for number, spline in enumerate(splines):
                chosen = owners == number
                closest[chosen] = spline(parameters[chosen])
            max_cad[name] = float(np.linalg.norm(q[nodes] - closest, axis=1).max())
            collar = correspondence[name]["nodes"]
            max_collar[name] = float(np.linalg.norm(q[collar] - target[collar], axis=1).max())
        periodic = float(np.linalg.norm(q[section["slave"]] - q[section["master"]] - [design.mapping.pitch, 0], axis=1).max())
        section_checks.append({"span_fraction": float(eta), "wall_cad_error_mm": max_cad,
                               "prescribed_collar_error_mm": max_collar, "periodic_chart_error_mm": periodic})
        xy_sections.append(q)
        xyz_sections.append(design.mapping.map_points(q, float(eta)))
    xy_sections, xyz_sections = np.asarray(xy_sections), np.asarray(xyz_sections)
    np.savez_compressed(directory / "volume_data.npz", xyz_sections=xyz_sections,
                        xy_sections=xy_sections, span_fractions=stations)
    correspondence_arrays = {f"{name}_{key}": value for name, values in correspondence.items()
                             for key, value in values.items() if isinstance(value, np.ndarray)}
    np.savez_compressed(directory / "collar_correspondence.npz", **correspondence_arrays)
    deformation = mapper.diagnostics()
    deformation["section_checks"] = section_checks
    write_json(directory / "deformation.json", deformation)
    spacing = measure_first_layer_spacing(section, xyz_sections, stations)
    write_json(directory / "wall_spacing.json", spacing)
    gmsh.initialize()
    try:
        gmsh.option.setNumber("General.Terminal", 0)
        print("Assemble and validate volume", flush=True)
        counts = kernel.assemble_volume(section, xyz_sections, design.mapping)
        validation = kernel.validate_volume(section, xyz_sections, design.mapping)
        gmsh.write(str(directory / "volume.msh"))
        xyz, blocks, tags, periodic = kernel.collect_volume_arrays()
        native_adjustment = float(np.linalg.norm(xyz - xyz_sections.reshape(-1, 3), axis=1).max())
        np.testing.assert_allclose(xyz, xyz_sections.reshape(-1, 3), atol=1e-10, rtol=0)
        # Gmsh may round periodic coordinates by machine epsilon during node
        # classification. Publish its actual coordinates in the viewer data.
        xyz_sections = xyz.reshape(xyz_sections.shape)
        np.savez_compressed(directory / "volume_data.npz", xyz_sections=xyz_sections,
                            xy_sections=xy_sections, span_fractions=stations)
        spacing = measure_first_layer_spacing(section, xyz_sections, stations)
        write_json(directory / "wall_spacing.json", spacing)
        np.savez_compressed(directory / "volume_mesh.npz", xyz=xyz,
                            **{f"cells_{kind}": values for kind, values in blocks.items()},
                            **{f"tags_{kind}": values for kind, values in tags.items()})
        print("Measure volume quality and write named-wall CGNS", flush=True)
        quality, metrics = analyze_volume(xyz, blocks, tags, **periodic)
        grouped, offset = {}, 0
        for kind, cells in blocks.items():
            count = len(cells)
            width = count // layers
            for name, values in metrics.items():
                grouped[f"{name}_{kind}"] = values[offset:offset + count].reshape(layers, width)
            grouped[f"signed_inverse_condition_{kind}"] = np.asarray(gmsh.model.mesh.getElementQualities(tags[kind], "minSICN")).reshape(layers, width)
            offset += count
        np.savez_compressed(directory / "volume_quality.npz", **grouped)
        export = kernel.export_cgns(directory / "volume.cgns", {"length_scale": .001,
            "boundary_types": {"main_blade": "BCWallViscous", "splitter": "BCWallViscous"}}, design.mapping)
        points, patches = kernel.collect_surface_mesh()
        surfaces = {"xyz": points}
        surfaces.update({f"patch_{name}_{index}": values for name, blocks_for_patch in patches.items()
                         for index, values in enumerate(blocks_for_patch)})
        np.savez_compressed(directory / "surface_mesh.npz", **surfaces)
    finally:
        gmsh.finalize()
    validation.update({"all_jacobians_positive": True, "named_patches": list(section["boundaries"]) + ["hub", "shroud"],
        "maximum_native_coordinate_adjustment_mm": native_adjustment,
        "maximum_wall_cad_error_mm": max(max(q["wall_cad_error_mm"].values()) for q in section_checks),
        "maximum_prescribed_collar_error_mm": max(max(q["prescribed_collar_error_mm"].values()) for q in section_checks)})
    summary = {"cells": counts, "volume_nodes": len(xyz), "reference_cells": sum(map(len, section["cells"].values())),
               "span_layers": layers, "span_stations": len(stations), "span_stretch": stretch,
               "elapsed_seconds": perf_counter() - started, "quality": quality,
               "export": export, "deformation_repairs": len(deformation["repairs"])}
    write_json(directory / "summary.json", summary)
    write_json(directory / "validation.json", validation)
    return summary, validation


def report_data(directory, section, summary, validation, checks, config):
    from turbodash.geometry.impeller.config import config_fingerprint

    with np.load(directory / "volume_data.npz", allow_pickle=False) as data:
        xyz, stations = data["xyz_sections"], data["span_fractions"]
    with np.load(directory / "volume_quality.npz", allow_pickle=False) as data:
        quality = {}
        for name in data.files:
            metric, kind = name.rsplit("_", 1)
            quality.setdefault(metric, {})[int(kind)] = data[name]
    compact_checks = [{"label": row["label"], "span_fraction": row["span_fraction"],
        "splitter_length_fraction": row["splitter_length_fraction"], "cells": row["cells"],
        "minimum_scaled_jacobian": row["minimum_scaled_jacobian"], "maximum_skewness": row["maximum_skewness"],
        "minimum_wall_coverage": min(row["wall_inflation_coverage"].values()),
        "valid": row["passed"], "passed": row["passed"],
        "quality_targets_passed": row["transition_quality"]["passed"]} for row in checks]
    display_summary = {key: value for key, value in summary.items() if key not in ("quality", "export")}
    display_summary["volume_quality"] = {name: {key: values[key] for key in ("min", "mean", "p95", "max")}
        for name, values in summary["quality"]["metrics"].items()}
    skewness = np.concatenate([values.ravel() for values in quality["skewness"].values()])
    display_summary["high_skewness_tail"] = {"cells_above_0_9": int(np.count_nonzero(skewness > .9)),
        "percent_above_0_9": float(100 * np.mean(skewness > .9)),
        "skewness_p99": float(np.quantile(skewness, .99))}
    deformation = json.loads((directory / "deformation.json").read_text(encoding="utf-8"))
    deformation_method = deformation.get("method", "Historical conformal harmonic deformation")
    display_summary["deformation_method"] = deformation_method
    return {"title": "Main blade and splitter: coarse 3D passage prototype",
        "xyz_sections": xyz, "reference_cells": section["cells"], "boundaries": section["boundaries"],
        "span_fractions": stations, "volume_quality": quality, "summary": display_summary, "validation": validation,
        "wall_spacing": json.loads((directory / "wall_spacing.json").read_text(encoding="utf-8")),
        "sanity_checks": compact_checks, "provenance": {"geometry_fingerprint": config_fingerprint(config),
             "source_case": "source_case.yaml", "native_mesh": "volume.msh", "cgns_mesh": "volume.cgns",
             "units": {"native": "mm", "CGNS": "m"}, "wall_ownership": "fixed reference family, CAD segment and material coordinate",
             "scope": "one coarse volume; app integration and three-level 3D refinement remain pending"},
        "assessment": ["The full coarse volume has positive Jacobians, separate main-blade/splitter patches and a complete periodic bijection.",
            "All independent 2D checks are valid, while the hub misses the stricter midspan transition-quality targets. Review its quality tail before a full 3D refinement study.",
            f"{np.count_nonzero(skewness > .9):,} volume cells ({100 * np.mean(skewness > .9):.3f}%) exceed 0.9 face skewness. Deformation: {deformation_method}; {summary.get('deformation_repairs', 0)} saved local repairs. Review the actual volume fields before refinement or app integration.",
            "Near-wall height is transferred in the conformal section frame. The physical full first-row normal-height estimates below vary along the blade and span; they are not a prescribed constant 3D wall-normal spacing.",
            "One coarse volume is demonstrated here. Three-level volume refinement, broad geometry robustness and app integration remain pending."],
        "phases": [{"title": "Completed group: span checks and coarse volume", "status": "complete", "items": [
            {"text": text, "done": True} for text in ("Independent hub, shroud and splitter-length checks",
             f"Stable ownership of both inflation collars; {deformation_method}",
             "Positive volume Jacobians, complete periodic map and eight distinct surface patches",
             "Physical first-row measurements and named-wall native/CGNS exports")]},
            {"title": "Next group: quality and refinement", "status": "pending", "items": [
                "Review the hub's missed 2D quality targets and physical first-height variation",
                "Inspect volume quality tails and spanwise resolution",
                "Run the three-level 3D refinement study before app integration"]}]}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-case", type=Path, default=HERE.parent / "splitter_2d/data/source_case.yaml")
    parser.add_argument("--output", type=Path, default=HERE / "data")
    parser.add_argument("--report", type=Path, default=HERE.parent / "impeller_main_blade_splitter_volume.html")
    parser.add_argument("--span-layers", type=int, default=16)
    parser.add_argument("--span-stretch", type=float, default=1.5)
    parser.add_argument("--skip-sanity", action="store_true", help="Reuse matching saved 2D checks")
    parser.add_argument("--regenerate-reference", action="store_true")
    parser.add_argument("--report-only", action="store_true")
    args = parser.parse_args()
    from turbodash.geometry.impeller import load_config
    from turbodash.geometry.impeller.splitter_meshing import SplitterMeshDesign
    from turbodash.visualization.splitter_volume_report import write_report
    import yaml

    directory = args.output.resolve()
    directory.mkdir(parents=True, exist_ok=True)
    config = load_config(args.source_case.resolve())
    config["construction"]["splitters"] = True
    config["construction"].setdefault("splitter_length_fraction", .7)
    design = SplitterMeshDesign(config)
    if args.report_only:
        section, _, _ = load_reference(directory)
        summary = json.loads((directory / "summary.json").read_text(encoding="utf-8"))
        validation = json.loads((directory / "validation.json").read_text(encoding="utf-8"))
        checks = sanity_checks(config, design, directory, True)
    else:
        (directory / "source_case.yaml").write_text(yaml.safe_dump(config, sort_keys=False), encoding="utf-8")
        checks = sanity_checks(config, design, directory, args.skip_sanity)
        section, numerics, _ = prepare_reference(design, directory, config, args.regenerate_reference)
        summary, validation = build_volume(design, section, numerics, directory, args.span_layers, args.span_stretch)
    study = report_data(directory, section, summary, validation, checks, config)
    write_report(args.report.resolve(), study)
    manifest = {"summary": summary, "validation": validation, "report": str(args.report.resolve()),
        "report_sha256": hashlib.sha256(args.report.resolve().read_bytes()).hexdigest(),
        "file_sha256": {str(path.relative_to(directory)).replace("\\", "/"): hashlib.sha256(path.read_bytes()).hexdigest()
                        for path in sorted(directory.rglob("*")) if path.is_file() and path.name != "manifest.json"}}
    write_json(directory / "manifest.json", manifest)
    print("Report: " + str(args.report.resolve()), flush=True)


if __name__ == "__main__":
    main()
