"""Thin native-mesh adapter for ScaMesh's controlled hybrid meshing policy.

TurboDash owns CAD, Gmsh node identities, inflation and named patches. ScaMesh
owns the reusable potential guide and constrained coordinate optimization.
Native coordinates remain millimetres; ScaMesh normalizes the numerical work
internally and returns coordinates in the caller's units.
"""

from __future__ import annotations

from copy import deepcopy
from importlib import import_module
from time import perf_counter

import numpy as np

POLICY = "controlled_potential"
_OPTIMIZER_DEFAULTS = {"epochs": 1, "iterations": 80}
_GENERATION_KEYS = {"algorithm", "recombination_algorithm", "smoothing_steps"}
_INSTALL = (
    "Controlled potential-assisted meshing currently uses the isolated "
    "ScaMesh development package. For adjacent source checkouts install it with "
    "python -m pip install -e ../scalable_meshing/development_roberto. "
    "The production ScaMesh src/ tree is not modified."
)


def uses_policy(numerics):
    """Select the shared default while honoring explicit native opt-outs."""
    selected = numerics.get("meshing_policy")
    if selected is not None and selected not in ("native", POLICY):
        raise ValueError(
            "mesh.numerics.meshing_policy must be native or controlled_potential."
        )
    if not numerics.get("recombine", True):
        # An explicitly triangular mesh remains an explicitly triangular mesh.
        return False
    if selected is not None:
        return selected == POLICY
    return numerics.get("core_quality_optimization", True)


def _backend():
    try:
        module = import_module("scamesh_roberto.hybrid")
        if not all(
            hasattr(module, name) for name in ("generation_policy", "optimize_mesh")
        ):
            raise ImportError("The isolated development package lacks the hybrid API.")
        return module
    except ImportError as error:
        raise ImportError(_INSTALL) from error


def effective_numerics(numerics, profile):
    """Return independent generation settings and their requested/effective record.

    First height, normal growth and normal extent are unchanged. The dense
    core cap follows the nominal final-row height and scales with requested
    sizes. Without inflation, retain the requested core target.
    """
    effective = deepcopy(numerics)
    if not uses_policy(numerics):
        return effective, {"enabled": False, "policy": "native"}
    last = [float(profile["last_height"])] if profile.get("enabled", False) else None
    policy = _backend().generation_policy(
        float(numerics["domain_size"]),
        outer_layer_heights=last,
        wall_size=float(numerics["blade_size"]),
        core_cap_factor=4.0,
    )
    effective.update(
        {
            name: policy[name]
            for name in (
                "algorithm",
                "recombination_algorithm",
                "smoothing_steps",
                "core_area_growth",
            )
        }
    )
    overrides = numerics.get("generation_overrides", {})
    if not isinstance(overrides, dict) or set(overrides) - _GENERATION_KEYS:
        raise ValueError(
            "mesh.numerics.generation_overrides must map only algorithm, "
            "recombination_algorithm and smoothing_steps."
        )
    for name, value in overrides.items():
        allowed = (
            (
                value in (1, 2, 5, 6, 8, 9)
                if name == "algorithm"
                else (
                    value in range(4)
                    if name == "recombination_algorithm"
                    else value >= 0
                )
            )
            if type(value) is int
            else False
        )
        if not allowed:
            raise ValueError(f"Invalid explicit mesh generation override: {name}.")
    effective.update(overrides)
    cap = float(policy["core_size_cap"])
    if not np.isfinite(cap) or not 0 < cap <= numerics["domain_size"]:
        raise ValueError("ScaMesh returned an invalid controlled core-size cap.")
    effective.update(
        domain_size=cap, meshing_policy=POLICY, core_quality_optimization=True
    )
    return effective, {
        "enabled": True,
        "policy": POLICY,
        "implementation": "scamesh_roberto.hybrid",
        "requested_core_target_mm": float(numerics["domain_size"]),
        "effective_core_cap_mm": cap,
        "nominal_outer_layer_heights_mm": last,
        "first_height_growth_extent_unchanged": effective["inflation_layers"]
        == numerics["inflation_layers"],
        "generation": policy,
        "generation_overrides": deepcopy(overrides),
        "effective_generation": {
            name: effective[name]
            for name in (
                "algorithm",
                "recombination_algorithm",
                "smoothing_steps",
                "core_area_growth",
            )
        }
        | {"core_size_cap": cap},
    }


def _mesh_arrays(surface, boundaries, blade_curves, numerics):
    from . import mesh_2d

    xy, one_based, named, local = mesh_2d.collect_fluid_mesh(surface, boundaries)
    cells = [np.asarray(cell, dtype=int) - 1 for cell in one_based]
    blocks = {
        width: np.asarray([c for c in cells if len(c) == width], dtype=int).reshape(
            -1, width
        )
        for width in (3, 4)
    }
    edges = {name: values[:, :2] - 1 for name, values in named.items()}
    wall_names = list(mesh_2d.wall_curve_groups(blade_curves))
    wall_edges = np.concatenate([edges[name] for name in wall_names])
    frozen = np.zeros(len(xy), dtype=bool)
    frozen[np.unique(np.concatenate([e.ravel() for e in edges.values()]))] = True
    owners = mesh_2d.edge_topology(cells)
    counts = {}
    layer_mask = np.zeros(len(cells), dtype=bool)
    for name in wall_names:
        mask, _, detail = mesh_2d.reconstruct_inflation(
            xy, cells, owners, edges[name], numerics["inflation_layers"]
        )
        layer_mask |= mask
        ids = (
            np.unique(
                np.concatenate([cell for cell, belongs in zip(cells, mask) if belongs])
            )
            if mask.any()
            else np.empty(0, dtype=int)
        )
        frozen[ids] = True
        counts[name] = {
            "reconstructed_cells": int(mask.sum()),
            "protected_nodes": len(ids),
            "wall_edge_coverage_fraction": detail.get("wall_edge_coverage_fraction"),
        }
    slave, master, translation = mesh_2d.collect_periodic_nodes(boundaries, local, xy)
    # local maps actual Gmsh tags to 1-based fluid indices; CAD/unused nodes
    # must never be confused with a fluid node index during writeback.
    tags = np.empty(len(xy), dtype=np.int64)
    for tag, index in local.items():
        tags[index - 1] = tag
    return dict(
        xy=xy,
        cells=cells,
        quads=blocks[4],
        triangles=blocks[3],
        edges=edges,
        wall_edges=wall_edges,
        wall_names=wall_names,
        frozen=frozen,
        layer_mask=layer_mask,
        layer_counts=counts,
        tags=tags,
        slave=slave - 1,
        master=master - 1,
        translation=translation,
    )


def _validate_candidate(before, after, cells, frozen):
    after = np.asarray(after, dtype=float)
    if after.shape != before.shape or not np.isfinite(after).all():
        raise RuntimeError(
            "ScaMesh returned nonfinite or incorrectly shaped coordinates."
        )
    if not np.array_equal(after[frozen], before[frozen]):
        raise RuntimeError(
            "ScaMesh moved a protected wall, inflation or domain-boundary node."
        )
    for width in (3, 4):
        block = np.asarray(
            [cell for cell in cells if len(cell) == width], dtype=int
        ).reshape(-1, width)
        if not len(block):
            continue
        p = after[block]
        a, b = np.roll(p, -1, axis=1) - p, np.roll(p, -2, axis=1) - np.roll(
            p, -1, axis=1
        )
        determinant = a[..., 0] * b[..., 1] - a[..., 1] * b[..., 0]
        if np.any(determinant <= 0) or np.any(np.linalg.norm(a, axis=2) <= 0):
            raise RuntimeError("ScaMesh returned an inverted or degenerate fluid cell.")
        active = ~frozen[block].all(axis=1)
        if active.any():
            reference = before[block[active]]
            old_edges = np.roll(reference, -1, axis=1) - reference
            ratio = np.linalg.norm(a[active], axis=2) / np.linalg.norm(
                old_edges, axis=2
            )
            if np.any(ratio < 0.25 - 1e-10) or np.any(ratio > 4.0 + 1e-10):
                raise RuntimeError(
                    "ScaMesh returned a collapsed or excessively expanded active-core edge."
                )
    return after


def optimize_surface(surface, boundaries, blade_curves, numerics, pitch=None):
    """Improve final Gmsh coordinates after cap handling, retaining every tag.

    All physical boundaries and reconstructed inflation nodes stay fixed.
    Potential flow is solved on the actual mixed mesh, including multiple
    walls and periodic neighbors; no single-blade reference file is imported.
    """
    if not uses_policy(numerics):
        return {"enabled": False, "policy": "native"}
    import gmsh
    from . import mesh_2d

    started = perf_counter()
    backend = _backend()
    data = _mesh_arrays(surface, boundaries, blade_curves, numerics)
    profile = mesh_2d.calculate_inflation_profile(numerics["inflation_layers"])
    before = data["xy"]
    requested_settings = numerics.get("potential_assisted_settings")
    if requested_settings is not None and not isinstance(requested_settings, dict):
        raise ValueError("mesh.numerics.potential_assisted_settings must be a mapping.")
    settings = _OPTIMIZER_DEFAULTS | deepcopy(requested_settings or {})
    after, result = backend.optimize_mesh(
        before.copy(),
        data["quads"],
        data["triangles"],
        frozen=data["frozen"],
        wall_edges=data["wall_edges"],
        inlet_nodes=np.unique(data["edges"]["inlet"]),
        outlet_nodes=np.unique(data["edges"]["outlet"]),
        periodic_master=data["master"],
        periodic_slave=data["slave"],
        # The public convention is master + translation = slave; the
        # historical native extractor returns the opposite translation.
        periodic_translation=-data["translation"],
        near_wall_distance=(
            float(profile["stack_thickness"]) if profile["enabled"] else 0.0
        ),
        settings=settings,
    )
    after = _validate_candidate(before, after, data["cells"], data["frozen"])
    translation = after[data["master"]] - after[data["slave"]]
    if not np.allclose(translation, data["translation"], rtol=0, atol=1e-10):
        raise RuntimeError("ScaMesh changed the native periodic node correspondence.")
    # Check everything before writing; rejected candidates leave Gmsh intact.
    moved = np.flatnonzero(np.any(after != before, axis=1))
    try:
        for index in moved:
            tag = int(data["tags"][index])
            coordinates, parameter, _, _ = gmsh.model.mesh.getNode(tag)
            gmsh.model.mesh.setNode(
                tag,
                [float(after[index, 0]), float(after[index, 1]), float(coordinates[2])],
                parameter,
            )
        mesh_2d.check_periodic_conformity(boundaries)
        current = _mesh_arrays(surface, boundaries, blade_curves, numerics)
        if (
            not np.array_equal(current["tags"], data["tags"])
            or len(current["cells"]) != len(data["cells"])
            or any(
                not np.array_equal(a, b)
                for a, b in zip(current["cells"], data["cells"])
            )
        ):
            raise RuntimeError(
                "Potential-assisted coordinate improvement changed mesh topology or node tags."
            )
    except Exception:
        for index in moved:
            tag = int(data["tags"][index])
            coordinates, parameter, _, _ = gmsh.model.mesh.getNode(tag)
            gmsh.model.mesh.setNode(
                tag,
                [
                    float(before[index, 0]),
                    float(before[index, 1]),
                    float(coordinates[2]),
                ],
                parameter,
            )
        raise
    return {
        "enabled": True,
        "policy": POLICY,
        "implementation": "scamesh_roberto.hybrid.optimize_mesh",
        "coordinate_units": "mm",
        "wall_names": data["wall_names"],
        "protected_nodes": int(data["frozen"].sum()),
        "reconstructed_inflation_cells": int(data["layer_mask"].sum()),
        "inflation_by_wall": data["layer_counts"],
        "nodes_moved": len(moved),
        "periodic_translation_mm": (-data["translation"]).tolist(),
        "maximum_displacement_mm": float(
            np.linalg.norm(after - before, axis=1).max(initial=0.0)
        ),
        "connectivity_changed": False,
        "boundary_coordinates_changed": False,
        "measurement_stage": "after_cutoff_transition",
        "optimizer_budget_defaults": dict(_OPTIMIZER_DEFAULTS),
        "requested_optimizer_settings": deepcopy(requested_settings),
        "resolved_optimizer_settings": deepcopy(result.get("settings", settings)),
        "optimizer": result,
        "elapsed_seconds": perf_counter() - started,
    }
