"""Lossless standalone actual-cell report packing."""
import base64
from pathlib import Path
import numpy as np
from turbodash.visualization.splitter_mesh_report import _ordered_contour

def _pack(value, dtype):
    return base64.b64encode(np.ascontiguousarray(value, dtype=dtype).tobytes()).decode("ascii")

def _clean(value):
    if isinstance(value, dict):
        return {str(k): _clean(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_clean(v) for v in value]
    if isinstance(value, np.ndarray):
        return _clean(value.tolist())
    if isinstance(value, np.generic):
        return _clean(value.item())
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, float) and not np.isfinite(value):
        return str(value)
    return value

def _skew(xy, cells):
    values = []
    for cell in cells:
        p = xy[:, cell]
        a, b = np.roll(p, -1, axis=1) - p, np.roll(p, 1, axis=1) - p
        den = np.linalg.norm(a, axis=2) * np.linalg.norm(b, axis=2)
        angles = np.degrees(np.arccos(np.clip(np.sum(a * b, axis=2) / den, -1, 1)))
        ideal = 90. if len(cell) == 4 else 60.
        values.append(np.maximum((angles.max(axis=1) - ideal) / (180 - ideal),
                                 (ideal - angles.min(axis=1)) / ideal))
    return np.asarray(values).T

def build_payload(study):
    reference = study["reference"]
    blocks = dict(sorted((int(k), np.asarray(v, dtype=np.uint32))
                         for k, v in reference["cells"].items()))
    cells = [cell for block in blocks.values() for cell in block]
    boundaries = {name: np.asarray(value, dtype=np.uint32)
                  for name, value in reference["boundaries"].items()}
    # Wall polygons retain exact mesh-node identities at every station.
    wall_loops = {}
    count = max(int(np.max(block)) for block in blocks.values()) + 1
    identity_xy = np.column_stack((np.arange(count), np.arange(count)))
    for name in ("main_blade", "splitter", "blade"):
        if name in boundaries:
            wall_loops[name] = _ordered_contour(identity_xy, boundaries[name])[:, 0].astype(int).tolist()
    radius = float(reference["reference_radius_mm"])
    stations = np.asarray(study["stations"], dtype=float)
    methods = []
    for method in study["methods"]:
        raw = {key: _clean(method.get(key, default)) for key, default in
               (("name", "method"), ("label", "Method"), ("status", "complete"),
                ("summary", {}), ("timings", {}), ("description", ""))}
        if method.get("xy_sections") is not None:
            xy = np.asarray(method["xy_sections"], dtype=float)
            if xy.shape != (len(stations), count, 2):
                raise ValueError(f"{raw['name']}: section array does not match reference nodes/stations")
            chart = -xy[..., ::-1] / radius
            chart_skew = _skew(xy, cells)
            physical = np.asarray(method.get("section_skewness", chart_skew), dtype=float)
            if physical.shape != chart_skew.shape:
                raise ValueError("Physical skewness must be station-major, original cell order")
            raw.update(xy=_pack(chart, "<f8"), chart_skew=_pack(chart_skew, "<f4"),
                       physical_skew=_pack(physical, "<f4"),
                       bounds=[float(chart[..., 0].min()), float(chart[..., 1].min()),
                               float(chart[..., 0].max()), float(chart[..., 1].max())],
                       station_bounds=[[float(q[:, 0].min()), float(q[:, 1].min()),
                                        float(q[:, 0].max()), float(q[:, 1].max())] for q in chart],
                       section_rows=[{"station": float(eta),
                                      "physical_max": float(physical[i].max()),
                                      "physical_p95": float(np.quantile(physical[i], .95)),
                                      "physical_above_09": int((physical[i] > .9).sum()),
                                      "chart_max": float(chart_skew[i].max())}
                                     for i, eta in enumerate(stations)])
        methods.append(raw)
    payload = {"stations": stations.tolist(), "nnode": count, "ncell": len(cells),
               "indices": _pack(np.concatenate(cells), "<u4"),
               "offsets": _pack(np.r_[0, np.cumsum([len(c) for c in cells])], "<u4"),
               "wall_loops": wall_loops, "reference_radius_mm": radius,
               "methods": methods, "provenance": _clean(study.get("provenance", {})),
               "recommendation": _clean(study.get("recommendation", ""))}
    return payload
