"""Physical endwall spacing on a conforming family of swept mesh columns.

All coordinates/heights use millimetres. Geometry is evaluated by the caller;
this module only redistributes its sampled columns. No geometry is screened.
"""

from __future__ import annotations

import numpy as np
from scipy.interpolate import PPoly
from scipy.optimize import brentq


def settings(value=None):
    defaults = dict(
        first_height_hub_mm=None,
        first_height_shroud_mm=None,
        growth_hub=1.2,
        growth_shroud=1.2,
        minimum_layers=25,
        hub_mode="auto",
        shroud_mode="auto",
        hub_layers=10,
        shroud_layers=10,
        hub_thickness_mm=None,
        shroud_thickness_mm=None,
    )
    if not isinstance(value or {}, dict) or set(value or {}) - defaults.keys():
        raise ValueError("Unknown endwall inflation settings.")
    result = defaults | (value or {})
    for name, number in result.items():
        if name.endswith("mode"):
            if number not in ("auto", "layers", "thickness"):
                raise ValueError(f"{name} must be auto, layers or thickness.")
            continue
        if number is None and (
            name.startswith("first_height") or name.endswith("thickness_mm")
        ):
            continue
        if (
            isinstance(number, (bool, np.bool_))
            or not np.isscalar(number)
            or not np.isfinite(float(number))
            or float(number) <= 0
        ):
            raise ValueError(f"{name} must be finite and positive.")
        if name.endswith("layers"):
            if int(number) != number or not 2 <= number <= 2000:
                raise ValueError(f"{name} must be an integer from 2 to 2000.")
            result[name] = int(number)
        elif name.startswith("growth") and float(number) <= 1:
            raise ValueError(f"{name} must exceed one.")
        else:
            result[name] = float(number)
    for side in ("hub", "shroud"):
        if (
            result[side + "_mode"] == "thickness"
            and result[side + "_thickness_mm"] is None
        ):
            raise ValueError(f"Specify {side} inflation stack thickness.")
    return result


def _stack(first, growth, mode, layers, thickness):
    if mode == "auto":
        return np.asarray([first])
    if mode == "thickness":
        if thickness < first:
            raise ValueError(
                "Inflation stack thickness cannot be smaller than its first layer."
            )
        layers = max(
            2, int(np.ceil(np.log1p(thickness * (growth - 1) / first) / np.log(growth)))
        )
        if thickness < layers * first:
            raise ValueError(
                "Stack thickness is incompatible with complete growing layers and the first height."
            )
        growth = (
            brentq(
                lambda g: first * np.sum(g ** np.arange(layers)) - thickness,
                1.0,
                growth,
            )
            if thickness > layers * first
            else 1.0
        )
    return first * growth ** np.arange(layers)


def layer_heights(lengths, first_hub, first_shroud, options):
    """Resolve a common topology, exact first heights and bounded size changes.

    Each column has its own smooth plateau. Upper/lower geometric envelopes
    bound every adjacent ratio in the free core, including both joins.
    Manual stacks are pinned; the automatic regions and core absorb changes.
    """
    options = settings(options)
    lengths, first_hub, first_shroud = np.broadcast_arrays(
        lengths, first_hub, first_shroud
    )
    lengths, first_hub, first_shroud = [
        np.asarray(x, dtype=float).ravel() for x in (lengths, first_hub, first_shroud)
    ]
    if not all(
        np.isfinite(x).all() and (x > 0).all()
        for x in (lengths, first_hub, first_shroud)
    ):
        raise ValueError(
            "Span lengths and first heights must be positive finite distances."
        )
    # First heights are local path distances supplied by the normal-height
    # solve. Explicit stack thicknesses are already lengths along the column.
    stacks = []
    for side, first in (("hub", first_hub), ("shroud", first_shroud)):
        arrays = [
            _stack(
                float(h),
                options["growth_" + side],
                options[side + "_mode"],
                options[side + "_layers"],
                options[side + "_thickness_mm"],
            )
            for h in first
        ]
        # Thickness mode may require different counts on curved columns. Pad
        # with equal smaller growth by solving the same physical total again.
        count = max(map(len, arrays))
        if options[side + "_mode"] == "thickness":
            arrays = []
            total = options[side + "_thickness_mm"]
            for h in first:
                if count * h > total:
                    raise ValueError(
                        "Requested stack thickness cannot fit the common layer topology."
                    )
                g = (
                    brentq(
                        lambda g: h * np.sum(g ** np.arange(count)) - total,
                        1.0,
                        options["growth_" + side],
                    )
                    if count * h < total
                    else 1.0
                )
                arrays.append(h * g ** np.arange(count))
        stacks.append(np.stack(arrays))
    hub, shroud = stacks
    remaining = lengths - hub.sum(axis=1) - shroud.sum(axis=1)
    if np.any(remaining <= 0):
        raise ValueError("Endwall mesh settings leave no distance for a core region.")
    growth = min(options["growth_hub"], options["growth_shroud"])
    count = max(1, options["minimum_layers"] - hub.shape[1] - shroud.shape[1])
    for count in range(count, 2049):
        i = np.arange(1, count + 1)[None, :]
        j = count + 1 - i
        left, right = hub[:, -1, None], shroud[:, -1, None]
        upper = np.minimum(
            left * np.exp(np.minimum(i * np.log(growth), 700)),
            right * np.exp(np.minimum(j * np.log(growth), 700)),
        )
        lower = np.maximum(
            left * np.exp(-i * np.log(growth)), right * np.exp(-j * np.log(growth))
        )
        if np.all(upper >= lower) and np.all(upper.sum(axis=1) >= remaining):
            if np.any(lower.sum(axis=1) > remaining * (1 + 1e-10)):
                raise ValueError(
                    "Minimum layers, stack extents and growth limits are incompatible."
                )
            break
    else:
        raise ValueError(
            "Endwall settings require more than 2048 core layers; adjust mesh resolution."
        )
    lo, hi = lower.min(axis=1), upper.max(axis=1)
    for _ in range(55):
        middle = (lo + hi) / 2
        total = np.clip(middle[:, None], lower, upper).sum(axis=1)
        lo = np.where(total < remaining, middle, lo)
        hi = np.where(total >= remaining, middle, hi)
    core = np.clip(((lo + hi) / 2)[:, None], lower, upper)
    return np.concatenate((hub, core, shroud[:, ::-1]), axis=1).T, dict(
        pinned_hub_layers=hub.shape[1],
        pinned_shroud_layers=shroud.shape[1],
        free_layers=count,
        total_layers=hub.shape[1] + count + shroud.shape[1],
    )


def _normals(points, cells):
    normals = np.zeros_like(points)
    for block in cells.values():
        values = np.asarray(block)
        p = points[values]
        area = np.cross(p[:, 1] - p[:, 0], p[:, 2] - p[:, 0])
        if values.shape[1] == 4:
            area += np.cross(p[:, 2] - p[:, 0], p[:, 3] - p[:, 0])
        for j in range(values.shape[1]):
            np.add.at(normals, values[:, j], area)
    size = np.linalg.norm(normals, axis=1)
    if np.any(size == 0):
        raise ValueError("Cannot measure a normal on a degenerate endwall mesh face.")
    return normals / size[:, None]


def _stats(value):
    value = np.asarray(value)
    return dict(
        min=float(value.min()), median=float(np.median(value)), max=float(value.max())
    )


def _face_spacing(wall, neighbor, cells):
    values = []
    for block in cells.values():
        p = wall[block]
        area = np.cross(p[:, 1] - p[:, 0], p[:, 2] - p[:, 0])
        if block.shape[1] == 4:
            area += np.cross(p[:, 2] - p[:, 0], p[:, 3] - p[:, 0])
        area /= np.linalg.norm(area, axis=1)[:, None]
        offset = (neighbor[block] - p).mean(axis=1)
        values.extend(np.abs(np.sum(offset * area, axis=1)))
    return _stats(values)


def redistribute(
    xyz, source_eta, cells, options, *, slave=None, master=None, periodic_transform=None
):
    """Place sections locally in physical space, retaining both original walls.

    Piecewise-linear interpolation follows each geometry-owned, harmonically
    deformed column without cubic overshoot, and commutes with rigid periodic
    rotations. The first station is solved against its discrete endwall normal.
    Endwall nodes are exact. Intermediate coordinates are C0 approximations of
    the supplied samples (currently 65 sections in the volume mesher), rather
    than exact evaluations of the intermediate CAD surfaces.
    """
    options = settings(options)
    xyz, source_eta = np.asarray(xyz, float), np.asarray(source_eta, float)
    nodes = np.arange(xyz.shape[1])
    slope = np.diff(xyz, axis=0) / np.diff(source_eta)[:, None, None]
    zero = np.zeros_like(slope)
    # Retain the polynomial layout used by _evaluate while reducing its degree
    # to one. Linear interpolation cannot overshoot a column's source segment.
    spline = PPoly(np.stack((zero, zero, slope, xyz[:-1])), source_eta)
    fine_eta = np.linspace(0, 1, max(257, len(source_eta) * 4 - 3))
    fine = spline(fine_eta)
    arc = np.vstack(
        (
            np.zeros(len(nodes)),
            np.cumsum(np.linalg.norm(np.diff(fine, axis=0), axis=2), axis=0),
        )
    )
    length = arc[-1]
    normals = [_normals(xyz[index], cells) for index in (0, -1)]
    if slave is not None and periodic_transform is not None:
        rotation = np.asarray(periodic_transform)[:3, :3]
        for normal in normals:
            combined = normal[master] + normal[slave] @ rotation
            combined /= np.linalg.norm(combined, axis=1)[:, None]
            normal[master] = combined
            normal[slave] = combined @ rotation.T
    first = []
    for side, index, normal in (("hub", 0, normals[0]), ("shroud", -1, normals[1])):
        projected = np.abs(np.sum((fine - xyz[index]) * normal, axis=2))
        target = options["first_height_" + side + "_mm"]
        if target is None:
            # A conservative starter based on the narrowest physical column.
            target = float(np.min(length) / 200)
        order = (
            np.arange(len(fine_eta))
            if side == "hub"
            else np.arange(len(fine_eta) - 1, -1, -1)
        )
        distances = projected[order]
        crossing = distances >= target
        if not np.all(crossing.any(axis=0)):
            raise ValueError(
                f"The {side} first height exceeds the sampled column's normal reach."
            )
        after = np.argmax(crossing, axis=0)
        a, b = fine_eta[order[after - 1]], fine_eta[order[after]]
        low, high = np.minimum(a, b), np.maximum(a, b)
        for _ in range(32):
            eta = (low + high) / 2
            # Evaluate the diagonal of a vector-valued spline without creating
            # a nodes-by-nodes temporary array.
            point = _evaluate(spline, eta, nodes)
            distance = np.abs(np.sum((point - xyz[index]) * normal, axis=1))
            lower_half = distance < target if side == "hub" else distance >= target
            low = np.where(lower_half, eta, low)
            high = np.where(lower_half, high, eta)
        eta = (low + high) / 2
        s = np.array([np.interp(v, fine_eta, arc[:, n]) for n, v in enumerate(eta)])
        first.append(s if side == "hub" else length - s)
        options["first_height_" + side + "_mm"] = target
    working = dict(options)
    limit = max(options["growth_hub"], options["growth_shroud"])
    for attempt in range(8):
        heights, counts = layer_heights(length, *first, working)
        stations = np.vstack((np.zeros(len(nodes)), np.cumsum(heights, axis=0)))
        local_eta = np.column_stack(
            [np.interp(stations[:, n], arc[:, n], fine_eta) for n in nodes]
        )
        if slave is not None:
            local_eta[:, slave] = local_eta[:, master]
        result = _evaluate(spline, local_eta, nodes)
        result[0], result[-1] = xyz[0], xyz[-1]
        edge_lengths = np.linalg.norm(np.diff(result, axis=0), axis=2)
        edge_ratios = np.maximum(
            edge_lengths[1:] / edge_lengths[:-1], edge_lengths[:-1] / edge_lengths[1:]
        )
        actual = float(edge_ratios.max())
        if actual <= limit * (1 + 1e-8):
            break
        # Curved columns have chord lengths slightly different from their
        # path intervals. Tighten the numerical distribution, never geometry.
        factor = max(0.5, min(0.99, (limit - 1) / (actual - 1) * 0.995))
        for side in ("hub", "shroud"):
            working["growth_" + side] = 1 + (working["growth_" + side] - 1) * factor
    measured = {}
    for side, wall, neighbor, normal in (
        ("hub", 0, 1, normals[0]),
        ("shroud", -1, -2, normals[1]),
    ):
        measured[side] = _stats(
            np.abs(np.sum((result[neighbor] - result[wall]) * normal, axis=1))
        )
    ratios = np.maximum(heights[1:] / heights[:-1], heights[:-1] / heights[1:])
    regions = {}
    for side, reverse in (("hub", False), ("shroud", True)):
        ordered = heights[::-1] if reverse else heights
        count = (
            np.maximum(1, np.argmax(ordered, axis=0))
            if options[side + "_mode"] == "auto"
            else np.full(len(nodes), counts["pinned_" + side + "_layers"])
        )
        totals = np.cumsum(ordered, axis=0)[count - 1, nodes]
        regions[side] = dict(
            layers=_stats(count), stack_path_thickness_mm=_stats(totals)
        )
    report = dict(
        policy="physical-endwall-v1",
        coordinate_units="mm",
        settings=options,
        **counts,
        first_normal_height_mm=measured,
        maximum_column_height_ratio=float(ratios.max()),
        maximum_mesh_edge_height_ratio=float(edge_ratios.max()),
        regions=regions,
        edge_growth_limit_achieved=actual <= limit * (1 + 1e-8),
        numerical_growth_hub=working["growth_hub"],
        numerical_growth_shroud=working["growth_shroud"],
        source_sections=len(source_eta),
        geometry_interpolation="Piecewise-linear interpolation of geometry-owned sampled physical columns",
        height_definition="Full layer height projected on area-weighted discrete endwall vertex normals, joined across periodic cuts",
    )
    report["first_cell_normal_height_mm"] = dict(
        hub=_face_spacing(result[0], result[1], cells),
        shroud=_face_spacing(result[-1], result[-2], cells),
    )
    return result, local_eta, report


def _evaluate(spline, eta, nodes):
    index = np.clip(
        np.searchsorted(spline.x, eta, side="right") - 1, 0, len(spline.x) - 2
    )
    delta = eta - spline.x[index]
    c = spline.c[:, index, nodes, :]
    return ((c[0] * delta[..., None] + c[1]) * delta[..., None] + c[2]) * delta[
        ..., None
    ] + c[3]
