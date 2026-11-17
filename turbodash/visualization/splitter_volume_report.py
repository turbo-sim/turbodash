"""Standalone Three.js review of a saved main-blade/splitter volume mesh.

The viewer derives named exterior patches and span cuts from the saved volume
coordinates and original section polygons. It never remeshes geometry.
"""
from __future__ import annotations

import base64
import html
import json
from pathlib import Path

import numpy as np

from .splitter_mesh_report import _inline_three, _phase_html, _table


ASSETS = Path(__file__).with_name("assets")


def _packed(values, dtype):
    return base64.b64encode(np.ascontiguousarray(values, dtype=dtype).tobytes()).decode("ascii")


def _clean(value):
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, dict):
        return {str(k): _clean(v) for k, v in value.items()}
    if isinstance(value, np.ndarray):
        return _clean(value.tolist())
    if isinstance(value, (list, tuple)):
        return [_clean(v) for v in value]
    if isinstance(value, np.generic):
        return _clean(value.item())
    if isinstance(value, float) and not np.isfinite(value):
        return str(value)
    return value


def _text(value):
    if value is None:
        return "—"
    if isinstance(value, bool):
        return "Passed" if value else "Review"
    if isinstance(value, (int, np.integer)):
        return f"{value:,}"
    if isinstance(value, (float, np.floating)):
        return f"{value:.5g}"
    if isinstance(value, (list, tuple, np.ndarray)):
        return ", ".join(_text(x) for x in value)
    return str(value)


def _scalar_rows(values, prefix=""):
    rows = []
    for key, value in (values or {}).items():
        label = (prefix + " / " if prefix else "") + str(key).replace("_", " ")
        if isinstance(value, dict):
            rows.extend(_scalar_rows(value, label))
        elif np.isscalar(value) or value is None:
            rows.append([label, _text(value)])
        elif isinstance(value, (list, tuple, np.ndarray)) and len(value) <= 8 and all(np.isscalar(x) for x in value):
            rows.append([label, _text(value)])
    return rows


def _normalize_quality(quality, reference_cells, nslabs):
    """Map native volume blocks to slab-major reference-cell order.

    Gmsh type 6 prisms sweep section triangles (2); type 5 hexahedra sweep
    section quadrilaterals (3). Each native block is slab-major.
    """
    result = {}
    nref = sum(len(v) for v in reference_cells.values())
    for name, values in (quality or {}).items():
        if isinstance(values, dict):
            pieces = []
            for kind, cells in reference_cells.items():
                volume_kind = 6 if kind == 2 else 5
                array = values.get(volume_kind, values.get(str(volume_kind)))
                if array is None:
                    raise ValueError(f"Missing volume quality block {volume_kind} for {name}.")
                pieces.append(np.asarray(array, dtype=float).reshape(nslabs, len(cells)))
            array = np.concatenate(pieces, axis=1)
        else:
            array = np.asarray(values, dtype=float).reshape(nslabs, nref)
        result[name] = array
    return result


def build_payload(study):
    """Return embedded arrays and a numerical summary, with zero-based cells."""
    xyz = np.asarray(study["xyz_sections"], dtype=float)
    if xyz.ndim != 3 or xyz.shape[2] != 3 or len(xyz) < 2:
        raise ValueError("xyz_sections must contain at least two saved XYZ sections.")
    blocks = {int(k): np.asarray(v, dtype=np.uint32) for k, v in study["reference_cells"].items()}
    blocks = dict(sorted(blocks.items()))
    cells = [cell for block in blocks.values() for cell in block]
    if not cells:
        raise ValueError("The volume report needs reference cells.")
    offsets = np.r_[0, np.cumsum([len(c) for c in cells])].astype(np.uint32)
    indices = np.concatenate(cells).astype(np.uint32)
    nspan, nnode, _ = xyz.shape
    qualities = _normalize_quality(study.get("volume_quality"), blocks, nspan - 1)
    boundaries = {str(name): np.asarray(edges, dtype=np.uint32).reshape(-1, 2)
                  for name, edges in study["boundaries"].items()}
    # Exterior edges have exactly one adjacent reference polygon. Keep that
    # original polygon identity on the swept boundary for quality and picking.
    owners = {}
    for cell_id, nodes in enumerate(cells):
        for a, b in zip(nodes, np.roll(nodes, -1)):
            owners.setdefault(tuple(sorted((int(a), int(b)))), []).append(cell_id)
    boundary_owners = {}
    for name, edges in boundaries.items():
        found = [owners.get(tuple(sorted(map(int, edge))), []) for edge in edges]
        if any(len(owner) != 1 for owner in found):
            raise ValueError(f"{name} must contain exterior reference edges.")
        boundary_owners[name] = np.asarray([owner[0] for owner in found], dtype=np.uint32)
    spans = np.asarray(study.get("span_fractions", np.linspace(0, 1, nspan)), dtype=float)
    if spans.shape != (nspan,):
        raise ValueError("span_fractions must match xyz_sections.")
    ranges = {}
    for name, values in qualities.items():
        finite = values[np.isfinite(values)]
        ranges[name] = [float(finite.min()), float(finite.max())] if len(finite) else [0., 1.]
    payload = {
        "xyz": _packed(xyz, "<f8"), "nspan": nspan, "nnode": nnode,
        "ncell": len(cells), "offsets": _packed(offsets, "<u4"),
        "indices": _packed(indices, "<u4"), "span_fractions": spans.tolist(),
        "boundaries": {name: {"edges": _packed(edges, "<u4"),
                              "owners": _packed(boundary_owners[name], "<u4")}
                       for name, edges in boundaries.items()},
        "quality": {name: _packed(values, "<f4") for name, values in qualities.items()},
        "quality_ranges": ranges,
        "wall_names": list(study.get("wall_names", [n for n in boundaries if n in ("main_blade", "splitter", "blade")])),
    }
    summary = {"saved_span_stations": nspan, "span_intervals": nspan - 1,
               "reference_nodes": nnode, "reference_cells": len(cells),
               "volume_nodes": nspan * nnode, "volume_cells": (nspan - 1) * len(cells),
               "hexahedra": (nspan - 1) * len(blocks.get(3, [])),
               "prisms": (nspan - 1) * len(blocks.get(2, [])),
               "named_patches": list(boundaries) + ["hub", "shroud"]}
    return payload, summary


def _sanity_table(checks):
    if not checks:
        return ""
    preferred = ("label", "span_fraction", "splitter_length_fraction", "cells", "minimum_scaled_jacobian", "maximum_skewness", "quality_targets_passed")
    keys = [key for key in preferred if any(key in row for row in checks)]
    extras = sorted({key for row in checks for key, value in row.items()
                     if key not in keys and key not in ("passed", "valid") and np.isscalar(value)})
    keys.extend(extras)
    rows = []
    for row in checks:
        valid = row.get("valid", row.get("passed"))
        quality_passed = row.get("quality_targets_passed")
        status = ("Valid / review quality" if valid and quality_passed is False else
                  "Valid / quality targets passed" if valid and quality_passed else
                  "Valid" if valid else "Review mesh")
        rows.append([_text(row.get(key)) for key in keys] + [status])
    return _table([key.replace("_", " ").title() for key in keys] + ["Status"], rows)


def _spacing_table(spacing):
    rows = []
    def median(value):
        return value.get("median", value.get("p50")) if isinstance(value, dict) else value
    for name, values in spacing.get("walls", {}).items():
        normal = values.get("physical_normal_height_mm", {})
        rows.append([name.replace("_", " ").title(),
            _text(100 * values["coverage_fraction"]) + "%" if "coverage_fraction" in values else "—",
            _text(values.get("chart_first_height_mm")),
            *[_text(normal.get(key)) for key in ("min", "median", "p95", "max")],
            _text(median(values.get("physical_normal_over_chart_height"))),
            _text(median(values.get("physical_center_offset_mm")))])
    if not rows:
        return _table(["Quantity", "Value"], _scalar_rows(spacing))
    content = "<p>" + html.escape(str(spacing.get("method", "Measured from saved volume cells and wall faces."))) + "</p>"
    content += _table(["Wall", "Measurement coverage", "Chart first height [mm]",
        "Physical normal min [mm]", "Physical normal median [mm]", "Physical normal p95 [mm]",
        "Physical normal max [mm]", "Normal / chart median", "Wall-to-opposite-face centre offset [mm]"], rows)
    content += '<details><summary>Wall-spacing definitions and detailed measurements</summary>'
    content += _table(["Quantity", "Value"], _scalar_rows(spacing)) + "</details>"
    return content


def write_report(output_path, study):
    """Write a self-contained review of actual volume boundary and span cuts."""
    payload, derived_summary = build_payload(study)
    title = study.get("title", "Impeller main blade and splitter: coarse 3D mesh")
    summary = derived_summary | study.get("summary", {})
    summary_rows = _scalar_rows(summary)
    validation_rows = _scalar_rows(study.get("validation", {}))
    spacing = study.get("wall_spacing", {})
    spacing_table = _spacing_table(spacing)
    phases = study.get("phases", [])
    findings = "".join("<li>" + html.escape(str(x)) + "</li>" for x in study.get("assessment", []))
    quality_options = '<option value="patch">Boundary patch</option>' + "".join(
        f'<option value="{html.escape(name)}">{html.escape({"signed_inverse_condition":"Signed inverse condition (Gmsh minSICN)","scaled_jacobian":"Scaled Jacobian (Gmsh minSJ)","skewness":"Volume face skewness","orthogonality":"Volume orthogonality","aspect_ratio":"Volume edge aspect ratio"}.get(name,name.replace("_"," ").title()))}</option>'
        for name in payload["quality"])
    patch_names = list(payload["boundaries"]) + ["hub", "shroud"]
    wall_names = set(payload["wall_names"])
    patch_controls = "".join(f'<label class="check"><input type="checkbox" data-patch="{html.escape(name)}" {"checked" if name in wall_names else ""}>{html.escape(name.replace("_"," ").title())}</label>' for name in patch_names)
    content = f'''<nav><b>TurboDash · splitter volume prototype</b><a href="#volume">Explore the mesh</a><a href="#checks">Numerical checks</a><a href="#span-checks">2D checks</a><a href="#phases">Phases</a></nav><main>
      <section class="card intro"><div class="eyebrow">Native kernel · one periodic passage · standalone report</div><h1>{html.escape(title)}</h1><p class="lead">One coarse volume mesh contains the main blade, splitter and shared fluid passage. Every displayed face and span cut comes from the saved numerical mesh.</p><p>The prototype extends the validated 2D reference through the span with separate wall identities and protected inflation layers. Full refinement and web-app integration remain later steps.</p><div id="viewer-status" class="status">Loading saved mesh arrays…</div></section>
      <section class="card" id="volume"><div class="section-heading"><div><div class="eyebrow">Actual volume boundary and section connectivity</div><h2>Explore the coarse 3D mesh</h2></div><div><button id="worst-skewness">Worst skewness</button> <button id="fit-view">Fit view</button></div></div>
      <div class="toolbar"><label>Cell colours<select id="colour-mode">{quality_options}</select></label><label class="check"><input type="checkbox" id="show-edges" checked>Cell edges</label><label class="check"><input type="checkbox" id="show-section" checked>Saved span cut</label><label class="span-control">Span station<input id="span-station" type="range" min="0" max="{payload['nspan']-1}" step="1" value="{payload['nspan']//2}"><output id="span-value"></output></label></div>
      <div class="patch-controls" aria-label="Boundary patch visibility">{patch_controls}</div><div class="viewer" id="volume-view" tabindex="0" aria-label="Actual 3D volume mesh. Drag to orbit, right-drag to pan, scroll to zoom, click a face to inspect."><svg aria-hidden="true"></svg></div><p id="colour-legend" class="legend"></p><div class="cell-info" id="cell-info">Click a boundary face or span-cut cell to inspect its identity and volume quality.</div><p class="small">XYZ coordinates are millimetres. The slider selects saved span stations; colours on a cut use the immediately adjacent swept volume layer. Wall and outer-passage patches can be shown independently.</p></section>
      <section class="card" id="checks"><div class="eyebrow">Measured prototype outcome</div><h2>Numerical checks and mesh size</h2><ul>{findings}</ul>{_table(['Quantity','Value'],summary_rows)}<h3>Validity and periodicity</h3>{_table(['Quantity','Value'],validation_rows)}<p>Positive cell Jacobians and consistent periodicity establish mesh validity. Low signed inverse-condition values can also reflect the intended anisotropy of near-wall cells; this coarse prototype still requires engineering quality review and refinement before CFD use.</p><h3>Measured physical near-wall spacing</h3>{spacing_table}<p>The inflation coordinates are transferred in section-normal frames. They do not constitute a true three-dimensional wall-normal extrusion; the physical spacing measurements and their definitions must be reviewed separately from the reference-chart first height.</p></section>
      <section class="card" id="span-checks"><div class="eyebrow">Before the volume sweep</div><h2>Independent 2D span and splitter checks</h2>{_sanity_table(study.get('sanity_checks',[]))}<p>These checks exercise the shared controls without per-case manual tuning. They provide evidence for this bounded prototype and do not establish robustness for every geometry.</p></section>
      {_phase_html(phases)}<section class="card"><details><summary>Numerical provenance and Three.js license</summary><p>The HTML embeds the complete saved XYZ sections, reference polygons, patch edges and quality arrays. The viewer draws original cell boundaries; quadrilaterals are triangulated only for GPU fill. Display changes do not regenerate geometry or the mesh.</p><pre>{html.escape(json.dumps(_clean(study.get('provenance',{})),indent=2))}</pre><pre>LICENSE_TEXT</pre></details></section></main>'''
    importmap, license_text = _inline_three()
    content = content.replace("LICENSE_TEXT", html.escape(license_text))
    css = (ASSETS / "splitter_volume_report.css").read_text(encoding="utf-8")
    javascript = (ASSETS / "splitter_volume_report.js").read_text(encoding="utf-8").replace("</script", r"<\/script")
    document = '<!doctype html><html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>' + html.escape(title) + '</title><style>' + css + '</style>' + importmap + '</head><body>' + content + '<script type="application/json" id="volume-data">' + json.dumps(payload,separators=(",",":"),allow_nan=False).replace("<",r"\u003c") + '</script><script type="module">' + javascript + '</script></body></html>'
    output = Path(output_path)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(document,encoding="utf-8")
    return output
