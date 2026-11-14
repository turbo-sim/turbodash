"""Surface-quality selection and safe restoration of generated meshes."""
import numpy as np
import pytest

gmsh = pytest.importorskip("gmsh")
from turbodash.meshing.kernel.meshing import mesh_2d


def test_explicit_controls_generate_once_without_quality_optimization(monkeypatch):
    calls = []
    monkeypatch.setattr(gmsh.model.mesh, "generate", lambda dimension: calls.append(dimension))
    result = mesh_2d.generate_surface_mesh(1, {}, [],
        {"inflation_layers": {"enabled": True}})
    assert calls == [2]
    assert result == {"enabled": False, "candidates": []}


def test_surface_snapshot_restores_original_mesh_after_a_different_fill():
    gmsh.initialize(["feedback_restore", "-v", "0"], readConfigFiles=False)
    try:
        gmsh.model.add("restore")
        surface = gmsh.model.occ.addRectangle(0., 0., 0., 1., 1.)
        gmsh.model.occ.synchronize()
        gmsh.option.setNumber("Mesh.MeshSizeMax", .3)
        gmsh.model.mesh.generate(2)
        snapshot = mesh_2d._surface_snapshot(surface)
        old_nodes = gmsh.model.mesh.getNodes()
        gmsh.model.mesh.clear([(2, surface)])
        gmsh.option.setNumber("Mesh.Algorithm", 5)
        gmsh.model.mesh.generate(2)
        mesh_2d._restore_surface(surface, snapshot)
        restored = mesh_2d._surface_snapshot(surface)
        for before, after in zip(snapshot[0], restored[0]):
            np.testing.assert_allclose(before, after, atol=0, rtol=0)
        for before_group, after_group in zip(snapshot[1], restored[1]):
            for before, after in zip(before_group, after_group):
                np.testing.assert_array_equal(before, after)
        # Curve and point nodes survive the 2D clear/restore too.
        nodes = gmsh.model.mesh.getNodes()
        assert set(old_nodes[0]) == set(nodes[0])
    finally:
        gmsh.finalize()


@pytest.mark.parametrize("outcome,selected", [("better", 5), ("worse", 6), ("invalid", 6)])
def test_quality_selection_keeps_only_better_valid_candidate(monkeypatch, outcome, selected):
    gmsh.initialize(["quality_selection", "-v", "0"], readConfigFiles=False)
    try:
        gmsh.model.add("quality_selection")
        surface = gmsh.model.occ.addRectangle(0., 0., 0., 1., 1.)
        gmsh.model.occ.synchronize()
        gmsh.option.setNumber("Mesh.Algorithm", 6)
        gmsh.option.setNumber("Mesh.MeshSizeMax", .3)
        monkeypatch.setattr(mesh_2d, "mesh_statistics", lambda *_: {})
        monkeypatch.setattr(mesh_2d, "collect_fluid_mesh", lambda *_:
            (np.array([[0., 0.], [1., 0.], [0., 1.]]), [np.array([1, 2, 3])], {}, {}))
        calls = []

        def measured_report(*_args, **_kwargs):
            calls.append(True)
            if len(calls) == 2 and outcome == "invalid":
                raise ValueError("invalid candidate topology")
            maximum = 6. if len(calls) == 1 else 2. if outcome == "better" else 8.
            return {"inflation_core_area_ratio": {"p95": maximum / 2, "max": maximum},
                    "quality": {"all_cells": {"equiangle_skewness": {"max": .6}}}}

        monkeypatch.setattr(mesh_2d, "compute_mesh_report", measured_report)
        result = mesh_2d.generate_surface_mesh(surface, {}, [], {
            "algorithm": 6, "core_quality_optimization": True,
            "inflation_layers": {"enabled": True},
        })
        assert len(calls) == 2
        assert result["selected_algorithm"] == selected
        assert gmsh.option.getNumber("Mesh.Algorithm") == selected
        assert result["selected"]["area_ratio_max"] <= result["initial"]["area_ratio_max"]
        assert result["candidates"][0]["status"] == {
            "better": "accepted", "worse": "rejected", "invalid": "failed"}[outcome]
        assert len(gmsh.model.mesh.getElements(2, surface)[1][0]) > 0
    finally:
        gmsh.finalize()
