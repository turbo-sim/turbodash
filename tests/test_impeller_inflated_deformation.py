"""Actual recombined/inflated passage transfer retains valid cells and walls."""

import json

import numpy as np
import pytest

from turbodash.apps.app_impeller.model import default_config
from turbodash.geometry.impeller.meshing import generate_mesh, load_section, _project


def test_default_inflated_recombined_volume_keeps_boundary_truth(tmp_path):
    pytest.importorskip("gmsh")
    pytest.importorskip("pyvista")
    from turbodash.meshing.kernel.meshing import mesh_3d as shared

    assert shared.SUPPORTS_INDEPENDENT_SECTIONS
    manifest = generate_mesh(default_config(), tmp_path)
    settings = json.loads((tmp_path / "mesh_configuration.json").read_text())["mesh"][
        "numerics"
    ]
    assert settings["inflation_layers"]["enabled"] is True
    assert settings["recombine"] is True
    assert manifest["reference_summary"]["quadrilateral_fraction"] > 0.9
    assert manifest["summary"]["cells"]["hexahedra"] > 1000
    quality = manifest["summary"]["quality"]
    assert quality["min_determinant_jacobian"] > 0
    assert quality["min_sicn"] > 1e-4
    assert quality["max_periodic_error_mm"] < 1e-8
    diagnostics = json.loads(
        (tmp_path / manifest["paths"]["deformation"]).read_text(encoding="utf-8")
    )
    assert diagnostics == manifest["deformation"]
    assert diagnostics["coordinate_basis"] == "annular_conformal_reference_mm"
    for repair in diagnostics["repairs"]:
        assert repair["remaining_invalid_corners"] == 0
        assert repair["maximum_fixed_node_displacement_mm"] == 0
    section, design = load_section(tmp_path)
    wall = np.unique(section["boundaries"]["blade"])
    for eta in (0.0, 1.0):
        q = design.deform_section(section, settings, eta)
        splines = design.section(eta)[0]["boundary_splines"]
        owner, parameter = _project(q[wall], splines)
        reconstructed = np.empty_like(q[wall])
        for index, curve in enumerate(splines):
            selected = owner == index
            reconstructed[selected] = curve(parameter[selected])
        np.testing.assert_allclose(q[wall], reconstructed, atol=2e-7, rtol=0)
    # A thick valid layer stack may contain more nodes than the free core.
    # Identify protected nodes by geometry and reconstructed layer ownership,
    # rather than by an arbitrary core/collar count or quadrilateral cell type.
    cells = [cell for block in section["cells"].values() for cell in block]
    with np.load(tmp_path / "reference_cell_data.npz", allow_pickle=False) as data:
        layer_cells = data["reconstructed_inflation"]
    assert layer_cells.any()
    layer_nodes = np.unique(
        np.concatenate([cell for cell, belongs in zip(cells, layer_cells) if belongs])
    )
    splines = design.blade["boundary_splines"]
    owner, parameter = _project(section["xy"], splines)
    projected = np.empty_like(section["xy"])
    for index, spline in enumerate(splines):
        selected = owner == index
        projected[selected] = spline(parameter[selected])
    within_stack = np.flatnonzero(
        np.linalg.norm(section["xy"] - projected, axis=1)
        <= section["profile"]["stack_thickness"] * (1 + 1e-7)
    )
    expected_collar = np.union1d(layer_nodes, within_stack)
    np.testing.assert_array_equal(design._deformation.collar, expected_collar)
    outer = np.unique(
        np.concatenate(
            [
                edges.ravel()
                for name, edges in section["boundaries"].items()
                if name != "blade"
            ]
        )
    )
    expected_fixed = np.union1d(expected_collar, outer)
    np.testing.assert_array_equal(design._deformation.fixed, expected_fixed)
    np.testing.assert_array_equal(
        design._deformation.free,
        np.setdiff1d(np.arange(len(section["xy"])), expected_fixed),
    )
    # Actual recombined core nodes must be among those free unknowns.
    core_quad_nodes = np.setdiff1d(np.unique(section["cells"][3]), expected_fixed)
    assert core_quad_nodes.size > 0
    assert np.isin(core_quad_nodes, design._deformation.free).all()
    assert len(design._deformation.collar) > len(wall)
    assert design._deformation.weight_mode == "mean_value"
    for repair in design._deformation.untangling:
        assert repair["remaining_invalid_corners"] == 0
        assert repair["minimum_active_corner_ratio"] > 0.18
        assert repair["maximum_fixed_node_displacement_mm"] == 0
        assert 0 <= repair["span_fraction"] <= 1
