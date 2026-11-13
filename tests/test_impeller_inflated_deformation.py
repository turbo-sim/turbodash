"""Actual recombined/inflated passage transfer retains valid cells and walls."""

import json

import numpy as np
import pytest

from turbodash.apps.app_impeller.model import default_config
from turbodash.geometry.impeller.meshing import generate_mesh, load_section, _project


def test_default_inflated_recombined_volume_keeps_boundary_truth(tmp_path):
    shared = pytest.importorskip("turbo_moc.meshing.mesh_3d")
    if not getattr(shared, "SUPPORTS_INDEPENDENT_SECTIONS", False):
        pytest.skip("Updated companion TurboMoC is required for independent sections")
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
    # Recombined core quads must remain free; quads are not a layer marker.
    assert len(design._deformation.free) > len(design._deformation.collar)
    assert len(design._deformation.collar) > len(wall)
    assert design._deformation.weight_mode == "mean_value"
    for repair in design._deformation.untangling:
        assert repair["remaining_invalid_corners"] == 0
        assert repair["minimum_active_corner_ratio"] > 0.18
        assert repair["maximum_fixed_node_displacement_mm"] == 0
        assert 0 <= repair["span_fraction"] <= 1
