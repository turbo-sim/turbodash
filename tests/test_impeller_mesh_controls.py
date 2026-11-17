"""The app uses the kept compact controls on its actual reference passage."""

from copy import deepcopy
import hashlib
import json
from pathlib import Path

import numpy as np
import pytest

from turbodash.apps.app_impeller.model import default_config
from turbodash.geometry.impeller.meshing import (
    _configuration_for_design,
    _reference_diagnostics,
    build_design,
    load_section,
    resolve_options,
)


@pytest.fixture(scope="module")
def config():
    return default_config()


def test_defaults_respect_pitch_and_keep_coarse_study_height_ratio(config):
    original = resolve_options(config)
    more = deepcopy(config)
    more["blade_count"] *= 2
    refined = resolve_options(more)
    assert original["target_size_mm"] / refined["target_size_mm"] == pytest.approx(2)
    assert original["first_height_mm"] / refined["first_height_mm"] == pytest.approx(2)
    assert original["first_height_mm"] == pytest.approx(
        original["target_size_mm"] / 125
    )
    assert original["inflation_growth"] == refined["inflation_growth"] == 1.2
    assert original["curvature_elements"] is None
    assert resolve_options(config, original) == original


@pytest.mark.parametrize(
    "change",
    [
        {"target_size_mm": 0},
        {"first_height_mm": -1},
        {"inflation_growth": 1},
        {"target_size_mm": True},
        {"curvature_elements": -1},
        {"surface_size_factor": 1.1},
        {"clearance_fraction": 1.1},
        {"outer_normal_aspect_limit": 0},
        {"core_quality_optimization": "yes"},
        {"target_size_mm": 4, "domain_size_mm": 5},
        {"target_size_mm": 4, "blade_size_mm": 2, "surface_size_factor": 0.25},
    ],
)
def test_bad_or_conflicting_settings_fail_without_geometry_screening(config, change):
    with pytest.raises(ValueError):
        resolve_options(config, change)


def test_actual_profile_uses_public_shared_resolver(config, monkeypatch):
    pytest.importorskip("gmsh")
    import turbodash.meshing.controls as controls

    source = controls.resolve_controls
    calls = []

    def counted(blade, curves, **kwargs):
        calls.append((blade, curves, kwargs))
        return source(blade, curves, **kwargs)

    monkeypatch.setattr(controls, "resolve_controls", counted)
    design = build_design(config)
    configuration, diagnostics = _configuration_for_design(design)
    assert len(calls) == 1
    assert calls[0][0] is design.blade and calls[0][1] is design.curves
    numerics = configuration["mesh"]["numerics"]
    assert diagnostics["policy"].startswith("three-input")
    assert numerics["core_transition_basis"] == "inflation_front"
    assert numerics["core_quality_optimization"]
    assert (
        numerics["inflation_layers"]["first_height"]
        == design.options["first_height_mm"]
    )
    assert (
        1
        < numerics["inflation_layers"]["growth_ratio"]
        <= design.options["inflation_growth"]
    )
    assert (
        diagnostics["nominal_profile"]["last_height"]
        > design.options["first_height_mm"]
    )


def test_explicit_legacy_api_requests_are_honored_and_identified(config):
    pytest.importorskip("gmsh")
    options = dict(
        domain_size_mm=12,
        blade_size_mm=3,
        first_height_mm=0.05,
        inflation_thickness_mm=2,
        inflation_growth=1.2,
        curvature_elements=30,
    )
    design = build_design(config, options=options)
    configuration, diagnostics = _configuration_for_design(design)
    numerics = configuration["mesh"]["numerics"]
    assert numerics["blade_size"] == 3
    assert numerics["domain_size"] == 12
    assert numerics["inflation_layers"]["thickness"] == 2
    assert numerics["inflation_layers"]["first_height"] == 0.05
    assert diagnostics["policy"] == "legacy-explicit-overrides"
    assert diagnostics["legacy_overrides"]["blade_size_mm"] == 3
    assert "automatic_recommendation" in diagnostics
    assert resolve_options(config, design.options) == design.options


def test_no_inflation_still_uses_core_size_and_honors_advanced_settings(config):
    pytest.importorskip("gmsh")
    design = build_design(
        config,
        options=dict(
            target_size_mm=20,
            first_height_mm=0.1,
            inflation_enabled=False,
            algorithm=5,
            recombine=False,
            smoothing_steps=2,
            core_quality_optimization=False,
        ),
    )
    configuration, _ = _configuration_for_design(design)
    numerics = configuration["mesh"]["numerics"]
    assert numerics["domain_size"] == 20
    assert not numerics["inflation_layers"]["enabled"]
    assert numerics["algorithm"] == 5 and not numerics["recombine"]
    assert numerics["smoothing_steps"] == 2
    assert not numerics["core_quality_optimization"]


@pytest.mark.parametrize("splitters", [False, True])
def test_default_cgns_export_preserves_named_walls_and_uses_metres(config, splitters):
    pytest.importorskip("gmsh")
    source = deepcopy(config)
    source["construction"].update(splitters=splitters, splitter_length_fraction=0.7)
    design = build_design(source)
    configuration, _ = _configuration_for_design(design)
    cgns = configuration["mesh"]["cgns"]
    assert cgns["enabled"] is True
    assert cgns["filename"] == "impeller.cgns"
    assert cgns["length_scale"] == 0.001
    walls = {"blade", "hub", "shroud"} | ({"splitter"} if splitters else set())
    exported_walls = {
        name for name, kind in cgns["boundary_types"].items()
        if kind == "BCWallViscous"
    }
    assert exported_walls == walls
    assert cgns["boundary_types"]["inlet"] == "BCInflow"
    assert cgns["boundary_types"]["outlet"] == "BCOutflow"


def test_controlled_policy_preserves_explicit_generation_choices(config):
    pytest.importorskip("gmsh")
    from turbodash.meshing.kernel.meshing import assisted, mesh_2d

    design = build_design(
        config,
        options=dict(algorithm=5, recombination_algorithm=0, smoothing_steps=2),
    )
    configuration, _ = _configuration_for_design(design)
    requested = configuration["mesh"]["numerics"]
    profile = mesh_2d.calculate_inflation_profile(requested["inflation_layers"])
    effective, _ = assisted.effective_numerics(requested, profile)
    assert assisted.uses_policy(effective)
    assert effective["algorithm"] == 5
    assert effective["recombination_algorithm"] == 0
    assert effective["smoothing_steps"] == 2


def test_real_default_reference_refinement_preserves_boundaries_and_first_height(
    config, tmp_path
):
    pytest.importorskip("gmsh")
    from turbodash.meshing import controls
    from turbodash.meshing.kernel.meshing import mesh_3d

    source = Path(controls.__file__)
    source_before = hashlib.sha256(source.read_bytes()).hexdigest()
    defaults = resolve_options(config)
    evidence = {
        "controls_source": str(source),
        "controls_sha256_before": source_before,
        "levels": [],
    }
    for scale in (1.0, 1.4):
        options = dict(
            target_size_mm=defaults["target_size_mm"] / scale,
            first_height_mm=defaults["first_height_mm"] / scale,
            inflation_growth=defaults["inflation_growth"],
        )
        design = build_design(config, options=options)
        configuration, resolved = _configuration_for_design(design)
        directory = tmp_path / ("coarse" if scale == 1 else "fine")
        directory.mkdir()
        summary = mesh_3d.reference_mesh(design, configuration, directory)
        section, _ = load_section(directory, design=design)
        measured = _reference_diagnostics(
            section, configuration["mesh"]["numerics"], directory
        )
        report = json.loads(
            (directory / "reference_report.json").read_text(encoding="utf-8")
        )
        error = float(
            np.max(
                np.linalg.norm(
                    section["xy"][section["slave"]]
                    - section["xy"][section["master"]]
                    - [design.meridional_channel.pitch, 0],
                    axis=1,
                )
            )
        )
        evidence["levels"].append(
            dict(
                scale=scale,
                options=options,
                resolved_controls=resolved,
                cell_count=summary["section_cells"],
                periodic_error_mm=error,
                boundary_counts=measured["boundary_counts"],
                inflation=report["inflation"],
                inflation_core_area_ratio=measured["inflation_core_area_ratio"],
                adjacent_area_ratio=measured["adjacent_area_ratio"],
                selected_algorithm=summary["selected_surface_algorithm"],
            )
        )
        assert set(section["boundaries"]) == {
            "blade",
            "inlet",
            "outlet",
            "periodic_left",
            "periodic_right",
        }
        assert measured["boundary_counts"]["blade"] > 0 and error < 1e-8
        assert report["inflation"]["wall_edge_coverage_fraction"] > 0.95
        assert report["inflation"]["first_height_mm"]["p50"] == pytest.approx(
            options["first_height_mm"], rel=0.03
        )
        assert measured["inflation_core_area_ratio"]["count"] > 0
        assert np.isfinite(measured["inflation_core_area_ratio"]["p95"])
    evidence["controls_sha256_after"] = hashlib.sha256(source.read_bytes()).hexdigest()
    (tmp_path / "controls_evidence.json").write_text(
        json.dumps(evidence, indent=2), encoding="utf-8"
    )
    coarse, fine = evidence["levels"]
    assert fine["cell_count"] > coarse["cell_count"]
    assert fine["boundary_counts"]["blade"] > coarse["boundary_counts"]["blade"]
    assert evidence["controls_sha256_after"] == source_before
