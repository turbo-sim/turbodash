"""Build one standalone Three.js mesh explorer from accepted numerical meshes.

The HTML contains vertices, original polygon connectivity, metrics and Three.js.
It contains no mesh images, textures, external requests or sidecar dependencies.
"""
from __future__ import annotations

import argparse
import base64
import hashlib
import html
import json
from pathlib import Path
import sys

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = next(path for path in HERE.parents if (path / "pyproject.toml").is_file() and (path / "turbodash").is_dir())
sys.path.insert(0, str(ROOT))
from turbodash.meshing.kernel.meshing.quality import cell_geometry, edge_topology

CASES = (("impulse", "Impulse turbine blade"), ("reaction", "Reaction turbine blade"),
         ("impeller", "Centrifugal impeller blade"))


def stats(values):
    values = np.asarray(values, dtype=float)
    return {"count": len(values), **({"median": float(np.median(values)),
            "p95": float(np.quantile(values, .95)), "max": float(values.max())} if len(values) else {})}


def _normal_height(xy, cell, edge):
    position = next((j for j in range(4) if tuple(sorted((int(cell[j]), int(cell[(j + 1) % 4])))) == edge), None)
    if position is None:
        return None, None
    opposite = tuple(sorted((int(cell[(position + 2) % 4]), int(cell[(position + 3) % 4]))))
    inner, outer = xy[list(edge)], xy[list(opposite)]
    tangent = inner[1] - inner[0]
    normal = np.array([tangent[1], -tangent[0]]) / np.linalg.norm(tangent)
    return abs(float(np.dot(outer.mean(axis=0) - inner.mean(axis=0), normal))), opposite


def read_mesh(folder):
    report = json.loads((folder / "report.json").read_text(encoding="utf-8"))
    with np.load(folder / "section.npz") as archive:
        section = {key: archive[key].copy() for key in archive.files}
    with np.load(folder / "cell_data.npz") as archive:
        data = {key: archive[key].copy() for key in archive.files}
    cells = [cell for kind in (2, 3) if f"cells_{kind}" in section for cell in section[f"cells_{kind}"]]
    xy = section["xy"]
    assert len(cells) == report["summary"]["fluid_cells"]
    assert len(data["area_mm2"]) == len(cells)
    centers, _, _ = cell_geometry(xy, cells)
    np.testing.assert_allclose(centers[:, 0], data["centroid_x_mm"], atol=1e-9, rtol=0)
    np.testing.assert_allclose(centers[:, 1], data["centroid_y_mm"], atol=1e-9, rtol=0)
    assert np.all(data["area_mm2"] > 0)
    mask = data["reconstructed_inflation"].astype(bool)
    owners = edge_topology(cells)
    exits = set()
    for wall in section["edge_blade"]:
        edge, previous, visited = tuple(sorted(map(int, wall))), None, set()
        while True:
            adjacent = [i for i, _ in owners[edge] if i != previous]
            if len(adjacent) != 1:
                break
            i = adjacent[0]
            if i in visited or not mask[i] or len(cells[i]) != 4:
                break
            visited.add(i)
            _, opposite = _normal_height(xy, cells[i], edge)
            previous, edge = i, opposite
        if previous is not None:
            exits.add(edge)
    pairs = []
    for edge, adjacent in owners.items():
        if len(adjacent) != 2:
            continue
        i, j = (entry[0] for entry in adjacent)
        if mask[i] == mask[j]:
            continue
        wall, core = (i, j) if mask[i] else (j, i)
        directed = float(data["area_mm2"][core] / data["area_mm2"][wall])
        last_height, _ = _normal_height(xy, cells[wall], edge)
        core_height, _ = _normal_height(xy, cells[core], edge) if len(cells[core]) == 4 else (None, None)
        pairs.append({"edge": list(edge), "inflation": wall, "core": core,
                      "area_ratio": max(directed, 1 / directed), "core_over_last_area": directed,
                      "column_exit": edge in exits, "core_vertices": len(cells[core]),
                      "normal_step_ratio": max(core_height / last_height, last_height / core_height)
                          if core_height and last_height else None})
    pairs.sort(key=lambda item: item["area_ratio"], reverse=True)
    normal = [p["normal_step_ratio"] for p in pairs if p["column_exit"] and p["normal_step_ratio"]]
    measured = {"interface_area": stats([p["area_ratio"] for p in pairs]),
                "quad_column_exit_normal_step": stats(normal),
                "triangle_interfaces": sum(p["core_vertices"] == 3 for p in pairs)}
    return {"folder": folder, "report": report, "section": section, "data": data,
            "cells": cells, "xy": xy, "pairs": pairs, "metrics": measured}


def design_for(case, identifier):
    source = case / "source_case.yaml"
    if identifier == "impeller":
        from turbodash.geometry.impeller import load_config
        from turbodash.geometry.impeller.meshing import build_design
        return build_design(load_config(source))
    from turbodash.geometry.blade_parametrization import load_case, resolve_parameters, build_section
    from turbodash.geometry.blade_parametrization.turbomoc_adapter import build_design
    return build_design(build_section(resolve_parameters(load_case(source)).values))


def table(headers, rows):
    return '<table><thead><tr>' + ''.join(f'<th>{html.escape(str(h))}</th>' for h in headers) + '</tr></thead><tbody>' + ''.join('<tr>' + ''.join(f'<td>{html.escape(str(c))}</td>' for c in row) + '</tr>' for row in rows) + '</tbody></table>'


def fmt(value, digits=3):
    return "-" if value is None else f"{value:.{digits}f}"


def packed(values, dtype):
    """Pack full numerical arrays without rounding coordinates into JSON text."""
    return base64.b64encode(np.asarray(values, dtype=dtype).tobytes()).decode("ascii")


def viewer_payload(mesh, radius):
    cells, section, data = mesh["cells"], mesh["section"], mesh["data"]
    xy = -mesh["xy"][:, ::-1] / radius
    offsets = np.r_[0, np.cumsum([len(cell) for cell in cells])]
    area = data["area_mm2"]
    neighbour = np.ones(len(cells))
    owners = edge_topology(cells)
    pairs = [(items[0][0], items[1][0]) for items in owners.values() if len(items) == 2]
    periodic = dict(zip(section["slave"].tolist(), section["master"].tolist()))
    for edge in section.get("edge_periodic_right", []):
        right = tuple(sorted(map(int, edge)))
        left = tuple(sorted(periodic[int(node)] for node in edge))
        pairs.append((owners[right][0][0], owners[left][0][0]))
    for i, j in pairs:
        ratio = max(area[i] / area[j], area[j] / area[i])
        neighbour[i] = max(neighbour[i], ratio)
        neighbour[j] = max(neighbour[j], ratio)
    report = mesh["report"]
    summary = report["summary"]
    return {
        "cells": len(cells), "nodes": len(xy),
        "bounds": [float(xy[:, 0].min()), float(xy[:, 1].min()),
                   float(xy[:, 0].max()), float(xy[:, 1].max())],
        "xy": packed(xy.ravel(), "<f8"), "offsets": packed(offsets, "<u4"),
        "indices": packed(np.concatenate(cells), "<u4"),
        "area": packed(area, "<f8"), "layer": packed(data["reconstructed_layer"], "<u2"),
        "inflation": packed(data["reconstructed_inflation"], "u1"),
        "skew": packed(data["equiangle_skewness"], "<f4"), "neighbour": packed(neighbour, "<f4"),
        "tags": packed(data["element_tag"], "<u4"),
        "pairs": mesh["pairs"],
        "ranges": {"area": [float(area.min()), float(area.max())],
                   "neighbour": [1., float(neighbour.max())]},
        "summary": {"triangles": summary["triangles"], "layers": report["nominal_profile"]["layers"],
                    "algorithm": report["validation"].get("selected_surface_algorithm", report["configuration"]["algorithm"]),
                    "interface": mesh["metrics"]["interface_area"],
                    "normal_step": mesh["metrics"]["quad_column_exit_normal_step"],
                    "skewness": report["quality"]["all_cells"]["equiangle_skewness"]["max"],
                    "first_height": report["configuration"]["inflation_layers"]["first_height"],
                    "target_size": report["configuration"]["domain_size"],
                    "thickness": report["configuration"]["inflation_layers"]["thickness"],
                    "resolution_scale": report["run"].get("resolution_scale", report["run"]["refinement"]),
                    "requested_growth": report.get("resolved_controls", {}).get("inputs", {}).get("growth_ratio", report["configuration"]["inflation_layers"]["growth_ratio"]),
                    "actual_growth": report["configuration"]["inflation_layers"]["growth_ratio"],
                    "optimization": report.get("core_transition", {}).get("surface_quality_optimization", {})},
    }


def inline_three():
    """Use the existing pinned Three.js assets; the exported report is offline."""
    from turbodash.visualization.impeller_assets import _nurbspy_assets
    vendor = _nurbspy_assets() / "vendor"
    imports = {}
    for name, filename in (("mesh/three-core", "three.core.js"), ("mesh/three", "three.module.js")):
        source = (vendor / filename).read_text(encoding="utf-8")
        for quote in ("'", '"'):
            source = source.replace(quote + "./three.core.js" + quote, quote + "mesh/three-core" + quote)
        imports[name] = "data:text/javascript;base64," + base64.b64encode(source.encode()).decode()
    return '<script type="importmap">' + json.dumps({"imports": imports}) + '</script>', (vendor / "LICENSE").read_text(encoding="utf-8")

def results_table(levels):
    rows = []
    previous = None
    for level, mesh in sorted(levels.items()):
        report, metrics = mesh["report"], mesh["metrics"]
        count = len(mesh["cells"])
        refinement = np.sqrt(count / previous) if previous else None
        rows.append([("Coarse", "Medium", "Fine")[level], f"{count:,}", fmt(refinement, 4),
                     report["nominal_profile"]["layers"],
                     fmt(report["configuration"]["inflation_layers"]["growth_ratio"], 4),
                     fmt(metrics["interface_area"]["p95"]), fmt(metrics["interface_area"]["max"]),
                     fmt(report["quality"]["all_cells"]["equiangle_skewness"]["max"])])
        previous = count
    return '<div class="table-scroll">' + table(["Mesh", "Cells", "Effective refinement", "Layers", "Actual growth", "Interface area p95", "Interface area max", "Max skewness"], rows) + '</div>'


def build(data_root, output):
    cases = {}
    overview = []
    for identifier, title in CASES:
        directory = data_root / identifier
        design = design_for(directory, identifier)
        radius = design.meridional_channel.reference_radius
        levels = {level: read_mesh(directory / f"new_level_{level}") for level in range(3)}
        assert len(levels) == 3
        blade = -np.column_stack((design.blade["blade_curve"]["x"], design.blade["blade_curve"]["y"]))[:, ::-1] / radius
        source_path = directory / "source_case.yaml"
        source = {"sha256": hashlib.sha256(source_path.read_bytes()).hexdigest(),
                  "reference_radius_mm": radius,
                  "reference_chord_mm": design.meridional_channel.reference_chord}
        cases[identifier] = {"title": title,
            "description": f"Reference radius {radius:.3f} mm | reference conformal chord {design.meridional_channel.reference_chord:.3f} mm | unchanged source geometry.",
            "blade": blade.tolist(), "meshes": {level: viewer_payload(mesh, radius) for level, mesh in levels.items()},
            "resultsHtml": results_table(levels), "source": source}
        counts = [len(levels[k]["cells"]) for k in range(3)]
        fine = levels[2]
        overview.append([title, ' / '.join(f'{n:,}' for n in counts),
                         ' / '.join(fmt(np.sqrt(counts[k] / counts[k-1]), 4) for k in (1, 2)),
                         fmt(fine["metrics"]["interface_area"]["p95"]),
                         fmt(fine["metrics"]["interface_area"]["max"])])
    assert sum(len(case["meshes"]) for case in cases.values()) == 9
    importmap, license_text = inline_three()
    css = (HERE / "report_viewer.css").read_text(encoding="utf-8")
    javascript = (HERE / "report_viewer.js").read_text(encoding="utf-8").replace("</script", r"<\/script")
    explorers = []
    for number, (case_id, case) in enumerate(cases.items(), start=1):
        panes = ''
        title = html.escape(case["title"])
        for side, initial in (("left", 0), ("right", 2)):
            options = ''.join(f'<option value="{level}" {"selected" if level == initial else ""}>{label}</option>'
                              for level, label in enumerate(("Coarse mesh", "Medium mesh", "Fine mesh")))
            panes += f'''<section class="pane" id="{case_id}-{side}-pane" aria-label="{title}: {side} comparison view"><div class="pane-header"><label class="level-label"><span>{side.title()} view</span><select class="level-select" aria-label="{title}: {side} refinement level">{options}</select></label><button class="fit-button" title="Fit this mesh. Home key also fits.">Fit</button><button class="worst-button" title="Inspect successive worst inflation/core cell pairs">Worst interface</button></div><div class="mesh-meta"></div><div class="plot"><svg aria-hidden="true"></svg></div><div class="cell-info"></div></section>'''
        explorers.append(f'''<section class="card geometry-explorer" id="{case_id}-explorer" data-case="{case_id}" aria-labelledby="{case_id}-title"><div class="geometry-heading"><span class="geometry-number" aria-hidden="true">{number:02d}</span><h2 id="{case_id}-title">{title}</h2></div>
        <div class="toolbar" aria-label="{title} display controls"><label>Cell colours<select class="color-select"><option value="region">Inflation / core</option><option value="area">Cell area</option><option value="neighbour">Neighbour area ratio</option><option value="skew">Equiangular skewness</option></select></label><label class="check"><input type="checkbox" class="sync-view" checked>Synchronize views</label><label class="check"><input type="checkbox" class="show-edges" checked>Cell edges</label><button class="fit-all">Fit both views</button></div>
        <div class="panes">{panes}</div><p class="legend color-legend"></p><div class="case-results">{case['resultsHtml']}</div><p class="source-note geometry-description">{html.escape(case['description'])}</p></section>''')
    content = f'''<nav><b>TurboDash mesh explorer</b><a href="#impulse-explorer">Impulse blade</a><a href="#reaction-explorer">Reaction blade</a><a href="#impeller-explorer">Impeller blade</a><a href="#results">Mesh families</a><a href="#method">Controls and interpretation</a></nav><main>
    <section class="card" id="explorer"><div class="eyebrow">Turbomachinery | numerical geometry | offline explorer</div><h1>Explore the actual mesh</h1><p class="lead">Nine accepted meshes for an impulse blade, a reaction blade and a centrifugal impeller. Each cell is drawn directly from its vertices and connectivity in Three.js.</p>
    <p>All three geometries have their own comparison windows below. Each pair has independent display controls and can show two refinement levels at once.</p>
    <p class="small">Scroll to zoom about the pointer, drag to pan, and click a cell to inspect its data. Each view can show a different refinement level. &ldquo;Worst interface&rdquo; highlights the adjacent last-inflation and first-core cells.</p><div class="status" id="viewer-loading">Loading numerical mesh geometry...</div></section>
    {''.join(explorers)}
    <section class="card" id="results"><div class="eyebrow">Accepted mesh families</div><h2>Three levels for each geometry</h2><p>The target effective refinement is 1.4. Actual values below are calculated from successive 2D cell counts. These are independently generated, graded meshes rather than nested uniform refinements.</p>
    <div class="table-scroll">{table(["Geometry", "Coarse / medium / fine cells", "Effective refinement", "Fine interface p95", "Fine interface max"], overview)}</div>
    <p class="small">Interface ratios are symmetric: max(A<sub>1</sub>/A<sub>2</sub>, A<sub>2</sub>/A<sub>1</sub>). A value of one means equal area; both expansion and contraction count. Inflation membership is reconstructed from connected quad columns and can be ambiguous near fans or merged regions.</p></section>
    <section class="card" id="method"><div class="eyebrow">Controls and interpretation</div><h2>A compact, curvature-aware meshing policy</h2><div class="grid2"><div><h3>Target size, first height, maximum growth</h3><p>The first-layer height remains fixed. The requested growth ratio is an upper limit: finely resolved curved offsets use gentler growth and more layers within the resolved stack extent. This prevents outer inflation cells from becoming excessively tall relative to the tangential edge.</p><p>The shared meshing core compares valid frontal and Delaunay candidates where the measured interface tail warrants it, retaining an improvement only when validity and cell-shape checks pass. The actual growth and selected algorithm appear above each view.</p></div>
    <div><h3>What the explorer renders</h3><p>Every original triangle and quadrilateral is represented by its saved numerical vertices. Filled quads are triangulated only for GPU drawing; their original four-edge outlines and cell identities are retained. No mesh photograph, texture, screenshot or raster plot is used.</p><p>Coordinates are the conformal m&prime;-&theta; plane. Areas remain in reference-chart mm&sup2; and area ratios are invariant under its constant scale. These results do not establish physical 3D wall-normal spacing, y<sup>+</sup> or CFD mesh independence.</p></div></div>
    <div class="callout"><b>Quality is measured, not guaranteed by an input:</b> the growth cap and candidate selection improve transitions, but do not enforce a hard area-ratio bound on every generated cell. Use the worst-interface action and scalar colours to inspect the remaining tail.</div>
    <p class="small">The accepted controls and shared numerical core are maintained in turbodash/meshing/controls.py and turbodash/meshing/kernel. The report embeds the complete geometry, cell metrics and rendering code; it can be copied and opened on its own without a server or network connection.</p>
    <details><summary>Three.js license and numerical provenance</summary><p>Three.js 0.180.0 is embedded from the locally pinned assets. Geometry source hashes: {html.escape('; '.join(identifier + ': ' + case['source']['sha256'] for identifier, case in cases.items()))}</p><pre>{html.escape(license_text)}</pre></details></section></main>'''
    document = '<!doctype html><html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>Turbomachinery mesh explorer</title><style>' + css + '</style>' + importmap + '</head><body>' + content + '<script type="application/json" id="mesh-data">' + json.dumps({"cases": cases}, separators=(",", ":")).replace("<", "\u003c") + '</script><script type="module">' + javascript + '</script></body></html>'
    assert '<img' not in document.lower() and 'data:image' not in document.lower()
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(document, encoding="utf-8")
    return output


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", type=Path, default=(ROOT / "development/meshing_controls/data" if (ROOT / "development/meshing_controls/data").is_dir() else HERE / "improved"))
    parser.add_argument("--output", type=Path, default=ROOT / "development/meshing_controls/turbomachinery_mesh_explorer.html")
    args = parser.parse_args()
    print(build(args.data_root.resolve(), args.output.resolve()))


if __name__ == "__main__":
    main()
