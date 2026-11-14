"""Physical first-row measurements from actual swept mesh faces."""
from __future__ import annotations

import numpy as np

from .quality import edge_topology


def _distribution(values):
    values = np.asarray(values, dtype=float)
    return {"count": int(values.size), "min": float(values.min()),
            "p05": float(np.quantile(values, .05)), "median": float(np.median(values)),
            "p95": float(np.quantile(values, .95)), "max": float(values.max())}


def measure_first_layer_spacing(section, xyz_sections, span_fractions):
    """Measure full first-row height against the swept discrete wall normal.

    The normal is the area-vector normal of each four-node wall face. Project
    the vector between wall-face and opposite-face centers onto it. This is a
    face-based mesh estimate, not an analytic CAD-normal distance or a CFD cell
    center distance. XYZ and the returned distances share the caller's units.
    """
    xyz = np.asarray(xyz_sections, dtype=float)
    eta = np.asarray(span_fractions, dtype=float)
    if xyz.ndim != 3 or xyz.shape[2] != 3 or len(xyz) < 2 or len(eta) != len(xyz):
        raise ValueError("Need XYZ sections and matching span fractions.")
    if not np.isfinite(xyz).all() or not np.isfinite(eta).all():
        raise ValueError("Spacing measurements require finite mesh coordinates.")
    cells = [np.asarray(cell) for kind in sorted(section["cells"]) for cell in section["cells"][kind]]
    owners = edge_topology(cells)
    names = section.get("wall_names", ["blade"])
    result = {"method": "Full first-row height: wall/opposite face-center offset projected onto discrete wall area normal",
              "normal_definition": "Area-vector normal of the swept quadrilateral wall face; warped faces use their summed triangle area vector",
              "coordinate_units": "mm", "walls": {}}
    for name in names:
        inner, outer = [], []
        edges = np.asarray(section["boundaries"][name], dtype=int)
        for edge in edges:
            adjacent = owners[tuple(sorted(map(int, edge)))]
            cell = cells[adjacent[0][0]]
            if len(adjacent) != 1 or len(cell) != 4:
                continue
            other = [int(node) for node in cell if node not in edge]
            inner.append(edge)
            outer.append(other)
        if not inner:
            result["walls"][name] = {"measured_wall_columns": 0, "wall_columns": len(edges)}
            continue
        inner, outer = np.asarray(inner), np.asarray(outer)
        # Matching reference columns retain their material identities at every
        # native station; no nearest-wall rematching enters this measurement.
        a, b = xyz[:-1, inner[:, 0]], xyz[:-1, inner[:, 1]]
        c, d = xyz[1:, inner[:, 1]], xyz[1:, inner[:, 0]]
        normal = np.cross(b - a, c - a) + np.cross(c - a, d - a)
        magnitude = np.linalg.norm(normal, axis=2)
        if np.any(magnitude <= 0):
            raise ValueError("A degenerate wall face has no physical normal.")
        normal /= magnitude[:, :, None]
        wall_center = (a + b + c + d) / 4
        outer_center = (xyz[:-1, outer].sum(axis=2) + xyz[1:, outer].sum(axis=2)) / 4
        offset = outer_center - wall_center
        projected = np.abs(np.sum(offset * normal, axis=2))
        distance = np.linalg.norm(offset, axis=2)
        chart_height = float(section["profile"]["heights"][0])
        result["walls"][name] = {"measured_wall_columns": len(inner), "wall_columns": len(edges),
            "coverage_fraction": float(len(inner) / len(edges)), "chart_first_height_mm": chart_height,
            "physical_normal_height_mm": _distribution(projected),
            "physical_center_offset_mm": _distribution(distance),
            "physical_normal_over_chart_height": _distribution(projected / chart_height),
            "span_intervals": [{"span_fraction": float((eta[j] + eta[j + 1]) / 2),
                                "physical_normal_height_mm": _distribution(projected[j])}
                               for j in range(len(eta) - 1)]}
    return result
