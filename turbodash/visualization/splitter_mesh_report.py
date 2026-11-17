"""Standalone numerical Three.js report for a blade-and-splitter mesh study.

The exported file contains the original 2D cell connectivity, scalar arrays and
sampled 3D surface triangles. It needs no server, network or adjacent files.
"""
from __future__ import annotations

import base64
import html
import json
from pathlib import Path

import numpy as np

from turbodash.meshing.kernel.meshing.quality import cell_geometry, edge_topology


ASSETS = Path(__file__).with_name("assets")


def _packed(values, dtype):
    return base64.b64encode(np.ascontiguousarray(values, dtype=dtype).tobytes()).decode("ascii")


def _stats(values):
    values = np.asarray(values, dtype=float)
    return ({"count": len(values), "p95": float(np.quantile(values, .95)),
             "max": float(values.max()), "median": float(np.median(values))}
            if len(values) else {"count": 0, "p95": None, "max": None, "median": None})


def _ordered_contour(xy, edges):
    """Recover a boundary loop for metal fill when no CAD samples are supplied."""
    adjacency = {}
    for a, b in np.asarray(edges, dtype=int):
        adjacency.setdefault(int(a), []).append(int(b))
        adjacency.setdefault(int(b), []).append(int(a))
    if not adjacency:
        return np.empty((0, 2))
    start = next(iter(adjacency))
    ordered, previous, current = [], None, start
    while current not in ordered:
        ordered.append(current)
        choices = [node for node in adjacency[current] if node != previous]
        if not choices:
            break
        previous, current = current, choices[0]
    return np.asarray(xy)[ordered]


def _level_payload(level, geometry):
    xy = np.asarray(level["xy"], dtype=float)
    blocks = level["cells"]
    cells = ([np.asarray(cell, dtype=int) for kind in sorted(blocks, key=int)
              for cell in blocks[kind]] if isinstance(blocks, dict)
             else [np.asarray(cell, dtype=int) for cell in blocks])
    data = level.get("cell_data", {})
    # The quality helper normalizes winding in place. Preserve the original
    # mesh polygons in the report, including their saved vertex order.
    _, computed, _ = cell_geometry(xy, [cell.copy() for cell in cells])
    area = np.asarray(data.get("area_mm2", computed["area_mm2"]), dtype=float)
    mask = np.asarray(data.get("reconstructed_inflation", np.zeros(len(cells))), dtype=bool)
    family = np.asarray(data.get("inflation_wall", np.full(len(cells), -1)), dtype=int)
    wall_names = list(level.get("wall_names", geometry.get("wall_names", ("main_blade", "splitter"))))
    if "wall_names" in data:
        wall_names = [str(name) for name in data["wall_names"]]
    assert len(area) == len(cells) and len(mask) == len(cells) and len(family) == len(cells)
    assert np.all(area > 0)
    skew = np.asarray(data.get("equiangle_skewness", computed["equiangle_skewness"]), dtype=float)
    owners = edge_topology(cells)
    neighbour = np.ones(len(cells))
    interface_pairs = []
    for edge, adjacent in owners.items():
        if len(adjacent) != 2:
            continue
        i, j = (record[0] for record in adjacent)
        ratio = float(max(area[i] / area[j], area[j] / area[i]))
        neighbour[i] = max(neighbour[i], ratio)
        neighbour[j] = max(neighbour[j], ratio)
        if mask[i] != mask[j]:
            wall, core = (i, j) if mask[i] else (j, i)
            wall_id = int(family[wall])
            name = wall_names[wall_id] if 0 <= wall_id < len(wall_names) else "ambiguous"
            interface_pairs.append({"edge": list(edge), "inflation": wall, "core": core,
                                    "wall": name, "ratio": ratio,
                                    "core_over_last": float(area[core] / area[wall]),
                                    "exit_aspect_proxy": float(np.sum((xy[edge[1]] - xy[edge[0]]) ** 2) / area[wall]),
                                    "core_skewness": float(skew[core])})
    # Include actual periodic neighbours in the maximum-neighbour colour field.
    periodic = dict(zip(np.asarray(level.get("slave", []), dtype=int).tolist(),
                        np.asarray(level.get("master", []), dtype=int).tolist()))
    for edge in level["boundaries"].get("periodic_right", []):
        if not all(int(node) in periodic for node in edge):
            continue
        right, left = tuple(sorted(map(int, edge))), tuple(sorted(periodic[int(node)] for node in edge))
        if right in owners and left in owners:
            i, j = owners[right][0][0], owners[left][0][0]
            ratio = float(max(area[i] / area[j], area[j] / area[i]))
            neighbour[i], neighbour[j] = max(neighbour[i], ratio), max(neighbour[j], ratio)
    interface_pairs.sort(key=lambda pair: pair["ratio"], reverse=True)
    radius = float(geometry["reference_radius_mm"])
    chart = -xy[:, ::-1] / radius
    offsets = np.r_[0, np.cumsum([len(cell) for cell in cells])]
    contours = {}
    for name in wall_names:
        q = geometry.get("wall_contours", {}).get(name)
        if q is None:
            q = _ordered_contour(xy, level["boundaries"].get(name, []))
        contours[name] = (-np.asarray(q, dtype=float)[:, ::-1] / radius).tolist()
    controls = level.get("controls", {})
    report = level.get("report", {})
    profile = controls.get("nominal_profile", report.get("nominal_profile", {}))
    validation = report.get("validation", {}) | level.get("validation", {})
    return {
        "label": level["label"], "cells": len(cells), "nodes": len(xy),
        "xy": _packed(chart.ravel(), "<f8"), "offsets": _packed(offsets, "<u4"),
        "indices": _packed(np.concatenate(cells), "<u4"), "area": _packed(area, "<f8"),
        "inflation": _packed(mask, "u1"), "family": _packed(family, "<i2"),
        "layer": _packed(data.get("reconstructed_layer", np.zeros(len(cells))), "<u2"),
        "skew": _packed(skew, "<f4"), "neighbour": _packed(neighbour, "<f4"),
        "tags": _packed(data.get("element_tag", np.arange(len(cells))), "<u4"),
        "wall_names": wall_names, "contours": contours, "pairs": interface_pairs,
        "bounds": [float(chart[:, 0].min()), float(chart[:, 1].min()),
                   float(chart[:, 0].max()), float(chart[:, 1].max())],
        "ranges": {"area": [float(area.min()), float(area.max())],
                   "neighbour": [1., float(neighbour.max())]},
        "summary": {"target_size_mm": level.get("target_size_mm"),
                    "first_height_mm": level.get("first_height_mm"),
                    "requested_growth": level.get("growth_ratio", 1.2),
                    "actual_growth": controls.get("effective_growth_ratio", report.get("configuration", {}).get("inflation_layers", {}).get("growth_ratio")),
                    "layers": profile.get("layers"), "stack_thickness_mm": profile.get("stack_thickness"),
                    "triangles": sum(len(cell) == 3 for cell in cells),
                    "quad_fraction": sum(len(cell) == 4 for cell in cells) / len(cells),
                    "maximum_skewness": float(skew.max()), "timing_seconds": level.get("timing_seconds"),
                    "minimum_scaled_jacobian": validation.get("minimum_scaled_jacobian"),
                    "interface": _stats([pair["ratio"] for pair in interface_pairs]),
                    "interface_by_wall": {name: _stats([pair["ratio"] for pair in interface_pairs if pair["wall"] == name]) for name in wall_names},
                    "exit_aspect_proxy_by_wall": {name: _stats([pair["exit_aspect_proxy"] for pair in interface_pairs if pair["wall"] == name]) for name in wall_names},
                    "first_core_skewness_by_wall": {name: _stats([pair["core_skewness"] for pair in interface_pairs if pair["wall"] == name]) for name in wall_names}},
    }


def _inline_three():
    from turbodash.visualization.impeller_assets import _nurbspy_assets
    vendor = _nurbspy_assets() / "vendor"
    imports = {}
    for name, filename in (("mesh/three-core", "three.core.js"), ("mesh/three", "three.module.js")):
        source = (vendor / filename).read_text(encoding="utf-8")
        for quote in ("'", '"'):
            source = source.replace(quote + "./three.core.js" + quote, quote + "mesh/three-core" + quote)
        imports[name] = "data:text/javascript;base64," + base64.b64encode(source.encode()).decode()
    return '<script type="importmap">' + json.dumps({"imports": imports}) + '</script>', (vendor / "LICENSE").read_text(encoding="utf-8")


def _fmt(value, digits=3):
    return "—" if value is None else f"{value:.{digits}f}"


def _table(headers, rows):
    return '<div class="table-scroll"><table><thead><tr>' + ''.join(f'<th>{html.escape(str(value))}</th>' for value in headers) + '</tr></thead><tbody>' + ''.join('<tr>' + ''.join(f'<td>{html.escape(str(value))}</td>' for value in row) + '</tr>' for row in rows) + '</tbody></table></div>'


def _phase_html(phases):
    parts = []
    for phase in phases or []:
        items = []
        for item in phase.get("items", []):
            item = {"text": item, "done": False} if isinstance(item, str) else item
            items.append('<li><input type="checkbox" disabled ' + ('checked' if item.get("done") else '') + '> ' + html.escape(item["text"]) + '</li>')
        parts.append('<div class="phase"><h3>' + html.escape(phase["title"]) + '</h3><p>' + html.escape(phase.get("status", "")) + '</p><ul class="checklist">' + ''.join(items) + '</ul></div>')
    return '<section class="card" id="phases"><div class="eyebrow">Review and continuation</div><h2>Implementation phases</h2>' + ''.join(parts) + '</section>' if parts else ''


def _comparison_section(study, levels):
    """Compare the saved previous policy with current measured cell arrays."""
    comparison = study.get("transition_comparison")
    if not comparison:
        return "", None
    baseline = comparison.get("baseline", [])
    improved = []
    for level in levels:
        summary = level["summary"]
        improved.append({"label": level["label"], "cells": level["cells"],
            "minimum_scaled_jacobian": summary["minimum_scaled_jacobian"],
            "maximum_skewness": summary["maximum_skewness"],
            "interface_by_wall": {name: {"p95": values["p95"], "max": values["max"],
                "exit_aspect_p95": summary["exit_aspect_proxy_by_wall"][name]["p95"],
                "core_skew_p95": summary["first_core_skewness_by_wall"][name]["p95"]}
                for name, values in summary["interface_by_wall"].items()}})
    previous = {level["label"]: level for level in baseline}
    quality_rows, wall_rows = [], []
    for current in improved:
        for policy, values in (("Baseline", previous.get(current["label"])), ("Improved", current)):
            if values is None:
                continue
            quality_rows.append([values["label"], policy, f'{values["cells"]:,}',
                _fmt(values.get("minimum_scaled_jacobian"), 4), _fmt(values.get("maximum_skewness"), 4)])
            for name, metrics in values.get("interface_by_wall", {}).items():
                wall_rows.append([values["label"], name.replace("_", " ").title(), policy,
                    _fmt(metrics.get("p95")), _fmt(metrics.get("max")),
                    _fmt(metrics.get("exit_aspect_p95")), _fmt(metrics.get("core_skew_p95"), 4)])
    note = html.escape(comparison.get("note", "The two mesh families use the same source geometry and user-control policy. Cell counts are shown because the automatic tangential spacing changes the generated resolution."))
    section = '<section class="card" id="transition-comparison"><div class="eyebrow">Transition policy review</div><h2>Matching the outer inflation cells to the core</h2><p>Clearance can shorten an inflation stack before its last cells approach an isotropic shape. The previous policy could leave long, thin outer cells beside much fatter core cells. The improved policy couples automatic tangential blade spacing to the resolved last-layer height. It preserves the requested first height and maximum growth, and keeps the stack inside its clearance allowance. No additional user size control is needed.</p><p>' + note + '</p><h3>Whole-mesh quality</h3>'
    section += _table(['Mesh','Policy','Cells','Minimum scaled Jacobian','Maximum skewness'], quality_rows)
    section += '<h3>Measured transition by wall</h3>' + _table(['Mesh','Wall','Policy','Area ratio p95','Area ratio max','Exit aspect proxy p95','First core skewness p95'], wall_rows)
    section += '<p>The exit aspect proxy is the shared interface-edge length squared divided by the adjoining inflation-cell area. For a near-rectangular quad it approximates tangential spacing divided by normal height; one is approximately isotropic. Core skewness is measured only in the immediately adjoining core cells. Percentiles count interface edges. Area ratios include both expansions and contractions. Inflation membership remains reconstructed, so fans and merged fronts require visual inspection.</p></section>'
    return section, {"baseline": baseline, "improved": improved, "note": comparison.get("note", "")}


def write_report(output_path, study):
    """Write a self-contained report from original numerical study arrays."""
    geometry = study["geometry"]
    levels = [_level_payload(level, geometry) for level in study["levels"]]
    surfaces = []
    for surface in geometry.get("surfaces", []):
        surfaces.append({"name": surface["name"], "xyz": _packed(surface["xyz"], "<f4"),
                         "triangles": _packed(surface["triangles"], "<u4")})
    title = study.get("title", "Impeller blade and splitter: midspan mesh study")
    rows, previous = [], None
    for level in levels:
        s = level["summary"]
        factor = np.sqrt(level["cells"] / previous) if previous else None
        s["effective_refinement"] = None if factor is None else float(factor)
        rows.append([level["label"], f'{level["cells"]:,}', _fmt(factor, 4), _fmt(s["target_size_mm"], 4),
                     _fmt(s["first_height_mm"], 5), _fmt(s["actual_growth"], 4), s["layers"], _fmt(s["stack_thickness_mm"], 4),
                     _fmt(s["quad_fraction"] * 100, 2) + "%", _fmt(s["maximum_skewness"]), _fmt(s["timing_seconds"], 1)])
        previous = level["cells"]
    quality_rows, validation_rows, clearance_rows, wall_layer_rows, spacing_rows = [], [], [], [], []
    for original, level in zip(study["levels"], levels):
        for name, values in level["summary"]["interface_by_wall"].items():
            quality_rows.append([level["label"], name.replace("_", " ").title(), values["count"],
                                 _fmt(values["median"]), _fmt(values["p95"]), _fmt(values["max"])])
        v = original.get("validation", original.get("report", {}).get("validation", {}))
        coverage = v.get("wall_inflation_coverage", {})
        validation_rows.append([level["label"], _fmt(v.get("minimum_scaled_jacobian"), 4),
            _fmt(100 * v["maximum_relative_first_height_error"], 4) + "%" if "maximum_relative_first_height_error" in v else "—",
            _fmt(100 * coverage["main_blade"], 1) + "%" if "main_blade" in coverage else "—",
            _fmt(100 * coverage["splitter"], 1) + "%" if "splitter" in coverage else "—",
            f'{v["periodic_max_error_mm"]:.2e}' if "periodic_max_error_mm" in v else "—",
            v.get("connected_fluid_regions", "—"), "Passed" if v.get("passed") else "Review"])
        controls = original.get("controls", {})
        cap = controls.get("wall_spacing_cap")
        if cap:
            estimate = cap.get("estimated_wall_spacing_over_last_height", {})
            spacing_rows.append([level["label"], _fmt(cap.get("requested_blade_size"), 4),
                _fmt(cap.get("resolved_blade_size"), 4), _fmt(cap.get("resolved_last_height"), 4),
                _fmt(estimate.get("median")), _fmt(estimate.get("max"))])
        for name, wall in controls.get("walls", {}).items():
            clearance_rows.append([level["label"], name.replace("_", " ").title(),
                _fmt(wall.get("sampled_minimum_outer_clearance")),
                _fmt(wall.get("sampled_minimum_other_wall_clearance")),
                _fmt(wall.get("sampled_minimum_periodic_image_clearance")),
                _fmt(wall.get("sampled_thickness_allowance")),
                _fmt(wall.get("tangential_spacing_estimate", {}).get("median"))])
        for name, wall in original.get("report", {}).get("inflation_by_wall", {}).items():
            first = wall.get("first_height_mm", {})
            growth = wall.get("measured_growth_ratio", {})
            thickness = wall.get("column_thickness_mm", {})
            wall_layer_rows.append([level["label"], name.replace("_", " ").title(),
                _fmt(first.get("min"), 6) + " / " + _fmt(first.get("max"), 6),
                _fmt(growth.get("min"), 6) + " / " + _fmt(growth.get("max"), 6),
                _fmt(thickness.get("min"), 4) + " / " + _fmt(thickness.get("max"), 4)])
    panes = []
    for index, level in enumerate(levels):
        panes.append(f'''<section class="mesh-pane" id="mesh-{index}"><div class="pane-header"><h3>{html.escape(level['label'])}</h3><button class="fit-button">Fit</button></div><div class="mesh-meta"></div><div class="plot"><svg aria-hidden="true"></svg></div><div class="interface-toolbar"><select class="wall-select" aria-label="{html.escape(level['label'])} interface wall"><option value="all">Both blades</option><option value="main_blade">Main blade</option><option value="splitter">Splitter</option></select><button class="worst-button">Worst interface</button></div><div class="cell-info">Click a cell to inspect it.</div></section>''')
    findings = ''.join('<li>' + html.escape(str(item)) + '</li>' for item in study.get("assessment", []))
    if not findings:
        factors = [level["summary"]["effective_refinement"] for level in levels[1:]]
        findings = '<li>Measured refinement factors from successive cell counts: ' + ', '.join(_fmt(value, 4) for value in factors) + '.</li>'
        findings += '<li>The tables report both the typical and worst inflation-to-core transitions separately for the main blade and splitter; no hard area-ratio bound is assumed.</li>'
    derivation = '<details><summary>Gap-aware stack derivation and measured wall layers</summary><p>One conservative stack extent is shared by both walls. It is shortened using sampled clearance to outer cuts, the other wall and periodic wall images. The tables below separate these limits from the actual reconstructed layer measurements; the sampled estimates do not guarantee a local cell-area bound.</p>'
    if spacing_rows:
        derivation += _table(['Mesh','Initial blade-size estimate [mm]','Resolved blade size [mm]','Resolved last height [mm]','Spacing / last height median','Spacing / last height max'], spacing_rows)
    derivation += _table(['Mesh','Wall','Outer clearance [mm]','Other wall [mm]','Periodic image [mm]','Allowed stack [mm]','Median tangential estimate [mm]'], clearance_rows)
    derivation += _table(['Mesh','Wall','First height min / max [mm]','Growth min / max','Column thickness min / max [mm]'], wall_layer_rows) + '</details>'
    css = (ASSETS / "splitter_mesh_report.css").read_text(encoding="utf-8")
    script = (ASSETS / "splitter_mesh_report.js").read_text(encoding="utf-8").replace("</script", r"<\/script")
    importmap, license_text = _inline_three()
    provenance = study.get("provenance") or {
        "source_path": study.get("source_path"), "source_sha256": study.get("source_sha256"),
        "reference_radius_mm": geometry["reference_radius_mm"], "pitch_mm": geometry.get("pitch_mm"),
        "refinement_policy": study.get("refinement_policy"),
        "midspan_correspondence_max_error_mm": geometry.get("midspan_correspondence_max_error_mm"),
    }
    comparison_html, comparison_data = _comparison_section(study, levels)
    comparison_link = '<a href="#transition-comparison">Transition improvement</a>' if comparison_html else ''
    content = f'''<nav><b>TurboDash · blade + splitter</b><a href="#geometry">3D geometry</a><a href="#meshes">Midspan meshes</a>{comparison_link}<a href="#measurements">Measurements</a><a href="#phases">Phases</a></nav><main><section class="card intro"><div class="eyebrow">Phase 1 · native Gmsh · standalone explorer</div><h1>{html.escape(title)}</h1><p class="lead">One main blade, one splitter and one main-blade pitch. Three meshes use the shared target-size, first-height and maximum-growth controls.</p><div class="status" id="viewer-status">Loading numerical geometry…</div></section>
    <section class="card" id="geometry"><div class="section-heading"><div><div class="eyebrow">Authoritative impeller model</div><h2>3D geometry and midspan location</h2></div><button id="geometry-fit">Fit geometry</button></div><div id="geometry-plot" class="geometry-plot" tabindex="0" aria-label="Interactive 3D main-blade and splitter geometry"></div><p class="legend">Blue: main blade · copper: splitter · outlined section: meshed midspan. XYZ coordinates are millimetres. Drag to rotate, right-drag to pan, scroll to zoom.</p></section>
    <section class="card" id="meshes"><div class="eyebrow">Actual numerical cells · m′–θ plane</div><h2>Midspan refinement sequence</h2><div class="toolbar"><label>Cell colours<select id="color-mode"><option value="region">Inflation / core</option><option value="area">Cell area</option><option value="neighbour">Neighbour area ratio</option><option value="skew">Equiangular skewness</option></select></label><label class="check"><input type="checkbox" id="sync-cameras" checked>Synchronize views</label><label class="check"><input type="checkbox" id="show-edges" checked>Cell edges</label><button id="fit-all">Fit all meshes</button><button id="transition-view" title="Compare the main blade's mid-body inflation/core transition in all three meshes">Blade-side transition</button></div><div class="mesh-grid">{''.join(panes)}</div><p class="legend" id="color-legend"></p></section>
    {comparison_html}<section class="card" id="measurements"><div class="eyebrow">Measured outcome</div><h2>Control and mesh quality review</h2><p>{html.escape(study.get('refinement_policy', 'The same compact control policy is applied to both blade walls at every refinement level.'))}</p><ul>{findings}</ul>{_table(['Mesh','Cells','Effective refinement','Target size [mm]','First height [mm]','Actual growth','Layers','Stack thickness [mm]','Quads','Max skewness','Time [s]'], rows)}<h3>Numerical checks</h3>{_table(['Mesh','Minimum scaled Jacobian','Maximum first-height error','Main wall coverage','Splitter coverage','Periodic error [mm]','Fluid regions','Status'], validation_rows)}<h3>Inflation-to-core interface by wall</h3>{_table(['Mesh','Wall','Interface edges','Median area ratio','95th percentile','Maximum'], quality_rows)}{derivation}<p>Area ratios are symmetric: the larger neighbouring cell area divided by the smaller. Inflation membership is reconstructed from quad columns and may be ambiguous where fronts merge. Areas and first heights refer to the conformal reference chart; they are not physical three-dimensional wall-normal spacing.</p><p>This phase constructs 3D blade geometry and meshes its midspan passage in 2D. Spanwise mesh deformation, full volume meshing and app integration belong to later phases.</p></section>
    {_phase_html(study.get('phases'))}<section class="card"><details><summary>Numerical provenance and Three.js license</summary><p>The file embeds all vertices, original polygon connectivity, cell metrics and renderer code. Filled quadrilaterals are triangulated only for GPU display; the original four-edge cell boundaries and identities are retained. No raster mesh image or external request is used.</p><pre>{html.escape(json.dumps(provenance, indent=2))}</pre><pre>{html.escape(license_text)}</pre></details></section></main>'''
    payload = {"levels": levels, "surfaces": surfaces, "geometry": {key: geometry[key] for key in ("reference_radius_mm", "pitch_mm", "midspan_lines") if key in geometry}}
    if comparison_data:
        payload["transition_comparison"] = comparison_data
    document = '<!doctype html><html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>' + html.escape(title) + '</title><style>' + css + '</style>' + importmap + '</head><body>' + content + '<script type="application/json" id="study-data">' + json.dumps(payload, separators=(",", ":"), allow_nan=False).replace("<", chr(92) + "u003c") + '</script><script type="module">' + script + '</script></body></html>'
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(document, encoding="utf-8")
    return output_path
