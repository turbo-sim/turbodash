"""Feature sizing and a conforming transition patch for a straight blade cap.

The cap and the complete first cell ring stay fixed. Structured outer cap
rows spread tangentially; a local harmonic patch accommodates their motion.
Only mesh coordinates move. CAD geometry and mesh connectivity are retained.
"""

from __future__ import annotations

import numpy as np
from scipy.sparse import diags
from scipy.sparse.linalg import splu


def configure(blade, blade_curves, numerics, profile, *, wall_blades=None):
    """Configure all actual cap entities and combine their sizing fields."""
    if not isinstance(blade_curves, dict):
        return _configure_one(blade, blade_curves, numerics, profile)
    import gmsh
    if wall_blades is None:
        raise ValueError("Named cap curves require their named blade profiles.")
    background = [f for f in gmsh.model.mesh.field.list()
                  if gmsh.model.mesh.field.getType(f) not in ("Distance", "BoundaryLayer")]
    features = {}
    for name, curves in blade_curves.items():
        feature = _configure_one(wall_blades[name], curves, numerics, profile,
                                 set_background=False)
        if feature is not None:
            features[name] = feature
    if not features:
        return None
    combined = gmsh.model.mesh.field.add("Min")
    gmsh.model.mesh.field.setNumbers(combined, "FieldsList",
        background + [f["size_field"] for f in features.values()])
    gmsh.model.mesh.field.setAsBackgroundMesh(combined)
    result = dict(features=features, fan_elements=max(f["fan_elements"] for f in features.values()),
                  combined_size_field=combined)
    set_fans(result, result["fan_elements"])
    return result


def _configure_one(blade, blade_curves, numerics, profile, *, set_background=True):
    import gmsh

    count = numerics.get("cutoff_resolution", 0)
    index = blade.get("cutoff_cap_index")
    if not count or index is None:
        return None
    cap = int(blade_curves[index])
    points = np.asarray(blade["boundary_splines"][index]([0.0, 1.0]))
    width = float(np.linalg.norm(points[1] - points[0]))
    if width <= 0:
        return None
    endpoints = [tag for dim, tag in gmsh.model.getBoundary([(1, cap)], oriented=False)]
    distance = gmsh.model.mesh.field.add("Distance")
    gmsh.model.mesh.field.setNumbers(distance, "CurvesList", [cap])
    gmsh.model.mesh.field.setNumber(distance, "Sampling", 101)
    threshold = gmsh.model.mesh.field.add("Threshold")
    for name, value in dict(
        InField=distance,
        SizeMin=min(numerics["blade_size"], width / count),
        SizeMax=numerics["domain_size"],
        DistMin=width,
        DistMax=6 * width,
    ).items():
        gmsh.model.mesh.field.setNumber(threshold, name, value)
    if set_background:
        gmsh.model.mesh.field.setAsBackgroundMesh(threshold)
    gmsh.model.mesh.setSize([(0, p) for p in endpoints], width / count)
    # At least the requested number of cap edges, while retaining finer global
    # settings. Neighboring blade sides are refined by the same distance field.
    elements = max(count, int(np.ceil(width / numerics["blade_size"])))
    gmsh.model.mesh.setTransfiniteCurve(cap, elements + 1)
    fans = max(2, min(4, int(np.ceil(count / 2))))
    contour = np.column_stack((blade["blade_curve"]["x"], blade["blade_curve"]["y"]))
    area = np.sum(contour[:-1, 0] * contour[1:, 1] - contour[:-1, 1] * contour[1:, 0])
    tangent = (points[1] - points[0]) / width
    outward = np.sign(area) * np.array([tangent[1], -tangent[0]])
    feature = dict(
        cap_curve=cap,
        cap_points=points.tolist(),
        cap_width_mm=width,
        outward_normal=outward.tolist(),
        requested_elements=count,
        cap_elements=elements,
        fan_elements=fans,
        size_field=threshold,
    )
    if set_background:
        set_fans(feature, fans)
    return feature


def _areas_skew(xy, blocks):
    # Same equiangle definition as the maintained quality report, vectorized
    # here so candidate selection does not rebuild expensive full diagnostics.
    areas, skew, centers, determinant = [], [], [], []
    for block in blocks.values():
        p = xy[block]
        a, b = np.roll(p, -1, axis=1) - p, np.roll(p, 1, axis=1) - p
        cross = a[..., 0] * b[..., 1] - a[..., 1] * b[..., 0]
        angle = np.degrees(np.arctan2(cross, (a * b).sum(axis=2)))
        ideal = 60.0 if block.shape[1] == 3 else 90.0
        skew.append(
            np.maximum(
                (angle.max(axis=1) - ideal) / (180 - ideal),
                (ideal - angle.min(axis=1)) / ideal,
            )
        )
        q = np.roll(p, -1, axis=1)
        areas.append(
            np.abs((p[..., 0] * q[..., 1] - p[..., 1] * q[..., 0]).sum(axis=1)) / 2
        )
        determinant.append(cross.min(axis=1))
        centers.append(p.mean(axis=1))
    return tuple(np.concatenate(v) for v in (areas, skew, centers, determinant))


def set_fans(feature, count):
    import gmsh

    features = feature.get("features", {"blade": feature})
    endpoints = sorted({
        tag
        for item in features.values()
        for dim, tag in gmsh.model.getBoundary([(1, item["cap_curve"])], oriented=False)
    })
    for field in gmsh.model.mesh.field.list():
        if gmsh.model.mesh.field.getType(field) == "BoundaryLayer":
            gmsh.model.mesh.field.setNumbers(
                field, "FanPointsList", endpoints if count else []
            )
            gmsh.model.mesh.field.setNumbers(
                field, "FanPointsSizesList", [count] * len(endpoints) if count else []
            )
    feature["fan_elements"] = count
    for item in features.values():
        item["fan_elements"] = count


def transition(xy, blocks, boundaries, feature, profile, *, protected_nodes=None):
    """Build/select a local semi-structured cap-strip transition patch."""
    from .mesh_3d import _mean_value_adjacency
    from .quality import edge_topology

    points = np.asarray(feature["cap_points"])
    width, center = feature["cap_width_mm"], points.mean(axis=0)
    tangent = (points[1] - points[0]) / width
    # Outward cap normal is supplied by the geometry adapter; no axes or
    # blade-angle assumptions enter the patch construction.
    normal = np.asarray(feature["outward_normal"])
    local = np.column_stack(((xy - center) @ normal, (xy - center) @ tangent))
    cells = [cell for block in blocks.values() for cell in block]
    owners = edge_topology(cells)
    pairs = np.array(
        [[items[0][0], items[1][0]] for items in owners.values() if len(items) == 2],
        int,
    ).reshape(-1, 2)
    outer_nodes = np.unique(
        np.concatenate([np.asarray(e).ravel() for e in boundaries.values()])
    )
    on_boundary = np.zeros(len(xy), bool)
    on_boundary[outer_nodes] = True
    fixed = on_boundary.copy()
    for block in blocks.values():
        first = block[on_boundary[block].any(axis=1)]
        fixed[first.ravel()] = True
    radius = max(8 * width, 2 * profile["stack_thickness"])
    fixed[np.linalg.norm(local, axis=1) > radius] = True
    if protected_nodes is not None:
        fixed[np.asarray(protected_nodes, dtype=int)] = True
    h1 = profile["heights"][0]
    driver = (
        (local[:, 0] > h1 * 1.01)
        & (local[:, 0] <= profile["stack_thickness"] * 1.001)
        & (np.abs(local[:, 1]) <= width / 2 + width * 1e-8)
        & ~fixed
    )
    _, baseline_skew, centers, _ = _areas_skew(xy, blocks)
    statistics_radius = max(3 * width, 3 * h1)
    near = np.linalg.norm(centers - center, axis=1) <= statistics_radius
    near_pairs = pairs[near[pairs].any(axis=1)]
    if not near.any() or not len(near_pairs):
        return xy, dict(
            policy="feature-sizing-only",
            **feature,
            reason="No interior transition cells in the feature neighborhood",
        )

    def metrics(p):
        area, skew, _, det = _areas_skew(p, blocks)
        if np.any(det <= 0) or not np.isfinite(p).all():
            return None
        jump = np.maximum(
            area[near_pairs[:, 0]] / area[near_pairs[:, 1]],
            area[near_pairs[:, 1]] / area[near_pairs[:, 0]],
        )
        return dict(
            skewness_p95=float(np.quantile(skew[near], 0.95)),
            skewness_max=float(skew[near].max()),
            global_skewness_max=float(skew.max()),
            area_ratio_p95=float(np.quantile(jump, 0.95)),
            area_ratio_max=float(jump.max()),
        )

    initial = metrics(xy)
    report = dict(
        policy="structured-cap-harmonic-transition-v1",
        **feature,
        initial=initial,
        selected=initial,
        spread_factor=0.0,
        candidates=[],
        first_ring_nodes_fixed=True,
        connectivity_changed=False,
        affected_radius_mm=radius,
        statistics_radius_mm=statistics_radius,
    )
    if initial is None:
        # Keep the original mesh for the normal kernel diagnostics. The patch
        # must never turn a failed quality measurement into a geometry gate.
        report["reason"] = "Original mesh has no convex-cell candidate metric"
        return xy, report
    if not driver.any() or not len(near_pairs):
        return xy, report
    prescribed = fixed | driver
    free, constrained = np.flatnonzero(~prescribed), np.flatnonzero(prescribed)
    weights = _mean_value_adjacency(xy, blocks)
    laplace = diags(np.asarray(weights.sum(axis=1)).ravel()) - weights
    unit = np.zeros_like(xy)
    unit[driver] = (local[driver, 1] * (local[driver, 0] - h1) / width)[
        :, None
    ] * tangent
    if len(free):
        unit[free] = splu(laplace[free][:, free].tocsc()).solve(
            -(laplace[free][:, constrained] @ unit[constrained])
        )
    best, best_metrics = xy, initial

    def cost(value):
        return np.log(value["area_ratio_max"]) + 2 * value["skewness_max"]

    for factor in (0.2, 0.4, 0.6, 0.8, 1.0):
        candidate = xy + factor * unit
        value = metrics(candidate)
        accepted = (
            value is not None
            and value["global_skewness_max"]
            <= max(0.85, float(baseline_skew.max()) + 0.02)
            and value["skewness_max"] <= max(0.75, initial["skewness_max"] + 0.03)
            and value["area_ratio_max"] <= initial["area_ratio_max"]
            and cost(value) < cost(best_metrics) - 1e-6
        )
        report["candidates"].append(
            dict(
                factor=factor,
                valid=value is not None,
                accepted=bool(accepted),
                metrics=value,
            )
        )
        if accepted:
            best, best_metrics = candidate, value
            report.update(spread_factor=factor, selected=value)
    if not np.array_equal(best[fixed], xy[fixed]):
        raise RuntimeError(
            "A transition patch changed protected boundary/first-ring nodes."
        )
    report["moved_nodes"] = int(np.sum(np.any(best != xy, axis=1)))
    return best, report


def apply(blade_curves, surface, boundaries, feature, profile):
    import gmsh
    from .mesh_2d import collect_fluid_mesh

    xy, cells, edges, local = collect_fluid_mesh(surface, boundaries)
    blocks = {
        kind: np.asarray([cell - 1 for cell in cells if len(cell) == width], int)
        for kind, width in ((2, 3), (3, 4))
        if any(len(c) == width for c in cells)
    }
    boundary = {name: values[:, :2] - 1 for name, values in edges.items()}
    if "features" in feature:
        moved, reports, protected = xy.copy(), {}, np.empty(0, dtype=int)
        for name, item in feature["features"].items():
            moved, reports[name] = transition(moved, blocks, boundary, item, profile,
                                              protected_nodes=protected)
            radius = max(8*item["cap_width_mm"], 2*profile["stack_thickness"])
            neighborhood = np.flatnonzero(np.linalg.norm(
                moved-np.asarray(item["cap_points"]).mean(axis=0), axis=1) <= radius)
            protected = np.union1d(protected, neighborhood)
        report = dict(policy="named-cap-transitions", by_wall=reports,
                      overlap_policy="Previously processed cap neighborhoods remain fixed",
                      first_ring_nodes_fixed=True, connectivity_changed=False)
    else:
        moved, report = transition(xy, blocks, boundary, feature, profile)
    tags = np.empty(len(xy), dtype=np.int64)
    for tag, index in local.items():
        tags[index - 1] = tag
    for i in np.flatnonzero(np.any(moved != xy, axis=1)):
        gmsh.model.mesh.setNode(int(tags[i]), [*moved[i], 0.0], [])
    return report
