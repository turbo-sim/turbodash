"""The ScaMesh adapter preserves native ownership, constraints and tags."""

from copy import deepcopy
from types import SimpleNamespace

import numpy as np
import pytest

from turbodash.meshing.kernel.meshing import assisted


@pytest.mark.parametrize(
    "values,expected",
    [
        ({}, True),
        ({"core_quality_optimization": False}, False),
        ({"meshing_policy": "native"}, False),
        (
            {
                "meshing_policy": "controlled_potential",
                "core_quality_optimization": False,
            },
            True,
        ),
        ({"recombine": False}, False),
    ],
)
def test_policy_default_and_explicit_native_controls(values, expected):
    assert assisted.uses_policy(values) is expected


def test_controlled_generation_scales_without_changing_wall_inputs(monkeypatch):
    calls = []

    def policy(target, **kwargs):
        calls.append((target, kwargs))
        return {
            "algorithm": 8,
            "recombination_algorithm": 1,
            "smoothing_steps": 5,
            "core_area_growth": 1.05,
            "core_size_cap": min(target, 4 * kwargs["outer_layer_heights"][0]),
        }

    monkeypatch.setattr(
        assisted, "_backend", lambda: SimpleNamespace(generation_policy=policy)
    )
    numerics = {
        "domain_size": 10.0,
        "blade_size": 0.5,
        "algorithm": 6,
        "inflation_layers": {
            "enabled": True,
            "first_height": 0.01,
            "growth_ratio": 1.2,
            "thickness": 0.5,
        },
    }
    original = deepcopy(numerics)
    result, metadata = assisted.effective_numerics(
        numerics, {"enabled": True, "last_height": 0.15}
    )
    assert numerics == original
    assert result["domain_size"] == pytest.approx(0.6)
    assert result["inflation_layers"] == original["inflation_layers"]
    assert metadata["first_height_growth_extent_unchanged"]
    assert metadata["requested_core_target_mm"] == 10.0
    assert calls[0][1]["wall_size"] == 0.5


def test_explicit_generation_overrides_are_applied_after_recipe(monkeypatch):
    recipe = {
        "algorithm": 8,
        "recombination_algorithm": 1,
        "smoothing_steps": 5,
        "core_area_growth": 1.05,
        "core_size_cap": 0.6,
    }
    monkeypatch.setattr(
        assisted,
        "_backend",
        lambda: SimpleNamespace(generation_policy=lambda *a, **k: dict(recipe)),
    )
    numerics = {
        "domain_size": 10.0,
        "blade_size": 0.5,
        "inflation_layers": {"enabled": False},
        "generation_overrides": {
            "algorithm": 6,
            "recombination_algorithm": 0,
            "smoothing_steps": 12,
        },
    }
    original = deepcopy(numerics)
    effective, metadata = assisted.effective_numerics(numerics, {"enabled": False})
    assert numerics == original
    for name, value in numerics["generation_overrides"].items():
        assert effective[name] == value
        assert metadata["effective_generation"][name] == value
    assert metadata["generation"]["algorithm"] == 8
    assert metadata["generation_overrides"] == numerics["generation_overrides"]
    assert effective["core_area_growth"] == 1.05


@pytest.mark.parametrize(
    "overrides",
    [
        None,
        {"domain_size": 4.0},
        {"algorithm": 7},
        {"smoothing_steps": -1},
        {"recombination_algorithm": True},
    ],
)
def test_generation_override_mapping_rejects_unknown_or_invalid_settings(
    monkeypatch, overrides
):
    recipe = {
        "algorithm": 8,
        "recombination_algorithm": 1,
        "smoothing_steps": 5,
        "core_area_growth": 1.05,
        "core_size_cap": 0.6,
    }
    monkeypatch.setattr(
        assisted,
        "_backend",
        lambda: SimpleNamespace(generation_policy=lambda *a, **k: dict(recipe)),
    )
    numerics = {
        "domain_size": 10.0,
        "blade_size": 0.5,
        "inflation_layers": {"enabled": False},
        "generation_overrides": overrides,
    }
    with pytest.raises(ValueError, match="override"):
        assisted.effective_numerics(numerics, {"enabled": False})


def test_no_inflation_preserves_requested_core_cap():
    pytest.importorskip("scamesh.hybrid")
    numerics = {
        "domain_size": 10.0,
        "blade_size": 0.5,
        "inflation_layers": {"enabled": False},
    }
    effective, metadata = assisted.effective_numerics(numerics, {"enabled": False})
    assert effective["domain_size"] == 10.0
    assert metadata["effective_core_cap_mm"] == 10.0
    assert metadata["nominal_outer_layer_heights_mm"] is None


def test_native_optout_does_not_import_scamesh(monkeypatch):
    monkeypatch.setattr(
        assisted, "_backend", lambda: pytest.fail("Native policy must not load ScaMesh")
    )
    value = {"core_quality_optimization": False}
    effective, metadata = assisted.effective_numerics(value, {})
    assert effective == value and effective is not value
    assert metadata["enabled"] is False


def test_missing_backend_gives_installation_instruction(monkeypatch):
    def missing(name):
        raise ModuleNotFoundError(name)

    monkeypatch.setattr(assisted, "import_module", missing)
    with pytest.raises(ImportError, match=r"scalable_meshing"):
        assisted._backend()


@pytest.fixture
def two_wall_mesh(request):
    gmsh = pytest.importorskip("gmsh")
    from test_splitter_mesh_kernel import _circle_profile, _passage, _numerics
    from turbodash.meshing.kernel.meshing import mesh_3d

    gmsh.initialize(["assisted_adapter_test", "-v", "0"], readConfigFiles=False)
    try:
        walls = {
            "main_blade": _circle_profile(np.array([-0.9, 4.0]), 0.35),
            "splitter": _circle_profile(np.array([0.9, 6.0]), 0.25, clockwise=True),
        }
        numerics = _numerics()
        numerics["inflation_layers"]["enabled"] = getattr(request, "param", True)
        section = mesh_3d.generate_section(
            walls["main_blade"], _passage(), numerics, wall_blades=walls
        )
        numerics["meshing_policy"] = "controlled_potential"
        yield gmsh, section, numerics
    finally:
        gmsh.finalize()


def test_adapter_protects_both_collars_and_writes_original_gmsh_tags(
    two_wall_mesh, monkeypatch
):
    gmsh, section, numerics = two_wall_mesh
    surface, boundaries = section["surface_tag"], section["boundary_curve_tags"]
    wall_curves = {name: boundaries[name] for name in section["wall_names"]}
    before = assisted._mesh_arrays(surface, boundaries, wall_curves, numerics)
    captured = {}

    def optimize(points, quads, triangles, **kwargs):
        captured.update(kwargs)
        result = points.copy()
        free = np.flatnonzero(~kwargs["frozen"])
        assert len(free) > 0
        result[free[len(free) // 2], 0] += 1e-6
        captured["result"] = result
        return result, {"accepted": True, "potential": {"method": "stub"}}

    monkeypatch.setattr(
        assisted, "_backend", lambda: SimpleNamespace(optimize_mesh=optimize)
    )
    report = assisted.optimize_surface(
        surface, boundaries, wall_curves, numerics, pitch=6.0
    )
    assert report["nodes_moved"] == 1
    assert report["wall_names"] == ["main_blade", "splitter"]
    assert report["connectivity_changed"] is False
    assert report["reconstructed_inflation_cells"] > 0
    assert report["inflation_by_wall"]["main_blade"]["protected_nodes"] > 0
    assert report["inflation_by_wall"]["splitter"]["protected_nodes"] > 0
    np.testing.assert_array_equal(captured["periodic_translation"], [6.0, 0.0])
    assert captured["frozen"][before["frozen"]].all()
    assert captured["settings"] == {"epochs": 1, "iterations": 80}
    assert report["optimizer_budget_defaults"] == {"epochs": 1, "iterations": 80}
    assert report["requested_optimizer_settings"] is None
    assert report["resolved_optimizer_settings"] == captured["settings"]
    after = assisted._mesh_arrays(surface, boundaries, wall_curves, numerics)
    np.testing.assert_array_equal(after["tags"], before["tags"])
    for a, b in zip(after["cells"], before["cells"]):
        np.testing.assert_array_equal(a, b)
    np.testing.assert_array_equal(after["xy"], captured["result"])
    np.testing.assert_array_equal(
        after["xy"][before["frozen"]], before["xy"][before["frozen"]]
    )


def test_invalid_backend_candidate_leaves_native_mesh_untouched(
    two_wall_mesh, monkeypatch
):
    _, section, numerics = two_wall_mesh
    surface, boundaries = section["surface_tag"], section["boundary_curve_tags"]
    wall_curves = {name: boundaries[name] for name in section["wall_names"]}
    before = assisted._mesh_arrays(surface, boundaries, wall_curves, numerics)

    def invalid(points, quads, triangles, **kwargs):
        result = points.copy()
        result[np.flatnonzero(kwargs["frozen"])[0], 0] += 0.1
        return result, {}

    monkeypatch.setattr(
        assisted, "_backend", lambda: SimpleNamespace(optimize_mesh=invalid)
    )
    with pytest.raises(RuntimeError, match="protected"):
        assisted.optimize_surface(surface, boundaries, wall_curves, numerics)
    after = assisted._mesh_arrays(surface, boundaries, wall_curves, numerics)
    np.testing.assert_array_equal(after["xy"], before["xy"])


def test_independent_collapse_check_rejects_positive_area_sliver():
    # The quadrilateral keeps positive total area while one corner collapses.
    original = np.array([[0.0, 0.0], [1.0, 0.0], [1.0, 1.0], [0.0, 1.0]])
    result = original.copy()
    result[1] = [1e-4, 0.0]
    with pytest.raises(RuntimeError, match="collapsed"):
        assisted._validate_candidate(
            original, result, [np.arange(4)], np.zeros(4, bool)
        )


@pytest.mark.parametrize(
    "provided,expected",
    [
        (None, {"epochs": 1, "iterations": 80}),
        ({"epochs": 0}, {"epochs": 0, "iterations": 80}),
        (
            {"epochs": 2, "iterations": 12, "area_ratio_weight": 7.0},
            {"epochs": 2, "iterations": 12, "area_ratio_weight": 7.0},
        ),
    ],
)
def test_public_translation_convention_and_resolved_budget(
    monkeypatch, provided, expected
):
    pytest.importorskip("gmsh")
    from turbodash.meshing.kernel.meshing import mesh_2d

    xy = np.array([(x, y) for y in (0.0, 0.5, 1.0) for x in (0.0, 0.5, 1.0)])
    xy = xy @ np.array([[2.0, 1.0], [-1.0, 2.0]])
    cells = [
        np.array(v) for v in ((0, 1, 4, 3), (1, 2, 5, 4), (3, 4, 7, 6), (4, 5, 8, 7))
    ]
    frozen = np.ones(9, bool)
    frozen[4] = False
    data = {
        "xy": xy,
        "cells": cells,
        "quads": np.asarray(cells),
        "triangles": np.empty((0, 3), int),
        "edges": {
            "inlet": np.array([[0, 1], [1, 2]]),
            "outlet": np.array([[6, 7], [7, 8]]),
        },
        "wall_edges": np.array([[0, 1]]),
        "wall_names": ["blade"],
        "frozen": frozen,
        "layer_mask": np.zeros(4, bool),
        "layer_counts": {},
        "tags": np.arange(1, 10),
        "master": np.array([0, 3, 6]),
        "slave": np.array([2, 5, 8]),
        "translation": np.array([-2.0, -1.0]),
    }
    monkeypatch.setattr(assisted, "_mesh_arrays", lambda *args: data)
    monkeypatch.setattr(mesh_2d, "check_periodic_conformity", lambda boundaries: None)

    def optimize(points, quads, triangles, **kwargs):
        np.testing.assert_array_equal(kwargs["periodic_translation"], [2.0, 1.0])
        np.testing.assert_array_equal(
            points[kwargs["periodic_master"]] + kwargs["periodic_translation"],
            points[kwargs["periodic_slave"]],
        )
        assert kwargs["settings"] == expected
        return points.copy(), {"settings": expected | {"hard_min_sj": 0.45}}

    monkeypatch.setattr(
        assisted, "_backend", lambda: SimpleNamespace(optimize_mesh=optimize)
    )
    numerics = {"inflation_layers": {"enabled": False}}
    if provided is not None:
        numerics["potential_assisted_settings"] = provided
    report = assisted.optimize_surface(1, {}, [1], numerics)
    assert report["nodes_moved"] == 0
    assert report["periodic_translation_mm"] == [2.0, 1.0]
    assert report["requested_optimizer_settings"] == provided
    assert report["resolved_optimizer_settings"] == expected | {"hard_min_sj": 0.45}


@pytest.mark.parametrize("two_wall_mesh", [True, False], indirect=True)
def test_live_public_scamesh_api_handles_named_walls_and_optional_inflation(
    two_wall_mesh,
):
    pytest.importorskip("scamesh.hybrid")
    _, section, numerics = two_wall_mesh
    numerics["potential_assisted_settings"] = {"epochs": 1, "iterations": 8}
    surface, boundaries = section["surface_tag"], section["boundary_curve_tags"]
    wall_curves = {name: boundaries[name] for name in section["wall_names"]}
    before = assisted._mesh_arrays(surface, boundaries, wall_curves, numerics)
    report = assisted.optimize_surface(surface, boundaries, wall_curves, numerics)
    after = assisted._mesh_arrays(surface, boundaries, wall_curves, numerics)
    assert report["enabled"]
    assert (
        report["optimizer"]["potential"]["method"] == "periodic_scalar_Laplace_on_seed"
    )
    assert report["optimizer"]["potential"]["order"] == "P1"
    assert report["optimizer"]["potential_is_operating_point_cfd"] is False
    np.testing.assert_array_equal(before["tags"], after["tags"])
    np.testing.assert_array_equal(
        before["xy"][before["frozen"]], after["xy"][before["frozen"]]
    )
