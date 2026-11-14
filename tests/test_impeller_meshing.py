"""Boundary truth and imported 2D-to-3D mesh integration for the impeller."""

from copy import deepcopy
from pathlib import Path
import json

import numpy as np
import pytest

from turbodash.geometry.impeller import load_config
from turbodash.geometry.impeller.meshing import (
    build_design,
    generate_mesh,
    load_section,
    resolve_options,
    _project,
)


@pytest.fixture(scope="module")
def config():
    return load_config(
        Path(__file__).parents[1]
        / "development/impeller/examples/reversible_impeller_zero_rake.yaml"
    )


@pytest.fixture(scope="module")
def design(config):
    pytest.importorskip("gmsh")
    return build_design(config)


def test_options_resolve_without_importing_or_evaluating_mesh(config, monkeypatch):
    import turbodash.geometry.impeller.meshing as meshing

    monkeypatch.setattr(
        meshing,
        "build_impeller",
        lambda *_: pytest.fail("Options must not evaluate geometry"),
    )
    options = resolve_options(config)
    assert options["span_layers"] == 25
    assert options["spanwise_distribution"] == "endwall"
    assert options["target_size_mm"] > 0
    assert options["first_height_mm"] == pytest.approx(options["target_size_mm"] / 125)
    assert options["blade_size_mm"] is None
    assert options["domain_size_mm"] is None
    assert options["inflation_thickness_mm"] is None
    assert options["inflation_enabled"] and options["recombine"]
    assert options["pinch_side"] == "shroud"
    assert options["interspace_length_mm"] > 0 and options["diffuser_length_mm"] > 0
    for change in (
        {"span_layers": True},
        {"profile_points": 99},
        {"span_stretch": np.nan},
        {"blade_size_mm": -1},
        {"inflation_enabled": "false"},
        {"unused": 1},
    ):
        with pytest.raises(ValueError):
            resolve_options(config, change)


def test_mapping_preserves_actual_impeller_profiles_and_periodicity(design):
    mapping = design.meridional_channel
    for eta in (0.0, 0.25, 0.5, 0.75, 1.0):
        section = design.geometry.section(eta)
        for side in ("plus", "minus"):
            q = -mapping.reference_radius * getattr(section, side + "_chart")[:, ::-1]
            np.testing.assert_allclose(
                mapping.map_points(q, eta),
                getattr(section, side) * 1000,
                atol=2e-10,
                rtol=2e-12,
            )
            right = mapping.map_points(q + [mapping.pitch, 0], eta)
            transform = mapping.periodic_transform()
            np.testing.assert_allclose(
                right,
                mapping.map_points(q, eta) @ transform[:3, :3].T,
                atol=2e-10,
                rtol=2e-12,
            )
    # Independent angle laws are not an isotropically scaled midspan blade.
    hub = design.section(0)[0]["boundary_splines"][0](0.35)
    template = design.blade["boundary_splines"][0](0.35) * mapping.section_scale(0)
    assert np.linalg.norm(hub - template) > 1.0


def test_cad_sides_close_with_shared_rounded_tangents(design):
    for eta in (0.0, 0.5, 1.0):
        sides = design.section(eta)[0]["boundary_splines"]
        assert len(sides) == 2
        np.testing.assert_allclose(sides[0](0), sides[1](1), atol=1e-9)
        np.testing.assert_allclose(sides[0](1), sides[1](0), atol=1e-9)
        for first, last in ((0.0, 1.0), (1.0, 0.0)):
            a, b = sides[0].derivative()(first), sides[1].derivative()(last)
            np.testing.assert_allclose(
                a / np.linalg.norm(a), b / np.linalg.norm(b), atol=1e-10
            )


def test_signed_rake_and_bowed_footprint_are_not_lost(config):
    changed = deepcopy(config)
    changed["rake"]["angle_deg"] = 8.0
    changed["blade_edges"].update(
        leading_hub=0.04, leading_shroud=0.025, trailing_hub=0.85, trailing_bow=-0.03
    )
    design = build_design(changed)
    mapping = design.meridional_channel
    for eta in (0.0, 0.5, 1.0):
        actual = design.geometry.section(eta)
        q = -mapping.reference_radius * actual.plus_chart[:, ::-1]
        np.testing.assert_allclose(
            mapping.map_points(q, eta), actual.plus * 1000, atol=2e-10
        )
        u = np.array([-0.1, 0.0, 0.5, 1.0, 1.1])
        np.testing.assert_allclose(
            mapping.meridional_points(u, eta),
            actual.mapping.point(u)[:, ::-1] * 1000,
            atol=1e-10,
        )


def test_real_reference_and_volume_preserve_boundaries(config, tmp_path):
    pytest.importorskip("gmsh")
    # Workflow metadata must not prevent the isolated worker from generating.
    (tmp_path / "request.json").write_text("{}", encoding="utf-8")
    manifest = generate_mesh(config, tmp_path)
    section, design = load_section(tmp_path)
    quality = manifest["summary"]["quality"]
    assert quality["min_determinant_jacobian"] > 0
    assert quality["min_sicn"] > 0
    assert quality["max_periodic_error_mm"] < 1e-8
    assert (
        sum(manifest["summary"]["cells"].values())
        == manifest["summary"]["endwall_inflation"]["total_layers"] * manifest["reference_summary"]["section_cells"]
    )
    assert manifest["summary"]["endwall_inflation"]["total_layers"] >= 25
    assert manifest["summary"]["cells"]["hexahedra"] > 0
    assert manifest["reference_summary"]["inflation_profile"]["enabled"]
    assert set(section["boundaries"]) == {
        "blade",
        "inlet",
        "outlet",
        "periodic_left",
        "periodic_right",
    }
    surfaces = json.loads(
        (tmp_path / "browser_surfaces.json").read_text(encoding="utf-8")
    )
    assert set(surfaces) == set(section["boundaries"]) | {"hub", "shroud"}
    numerics = json.loads(
        (tmp_path / "mesh_configuration.json").read_text(encoding="utf-8")
    )["mesh"]["numerics"]
    ids = np.unique(section["boundaries"]["blade"])
    for eta in (0.0, 1.0):
        q = design.deform_section(section, numerics, eta)[ids]
        splines = design.section(eta)[0]["boundary_splines"]
        owners, parameter = _project(q, splines)
        projected = np.empty_like(q)
        for index, spline in enumerate(splines):
            selected = owners == index
            projected[selected] = spline(parameter[selected])
        np.testing.assert_allclose(q, projected, atol=2e-7, rtol=0)
    with pytest.raises(ValueError, match="fresh artifact"):
        generate_mesh(config, tmp_path)
