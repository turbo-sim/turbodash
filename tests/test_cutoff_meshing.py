"""Cut-off feature resolution and the conforming transition preserve walls."""

import json
import numpy as np
import pytest
from turbodash.apps.app_impeller.model import default_config
from turbodash.geometry.impeller.meshing import (
    build_design,
    _configuration_for_design,
    generate_mesh,
)
from turbodash.meshing.kernel.meshing import mesh_3d, mesh_2d


@pytest.mark.parametrize(
    "change",
    [
        "default",
        "thin",
        "thick",
        "angle_15",
        "angle_50",
        "rounded",
        "legacy",
        "four",
        "twelve",
        "no_inflation",
    ],
)
def test_reference_cutoff_feature_and_transition(change, tmp_path, monkeypatch):
    import gmsh

    config = default_config()
    for section in config["sections"]:
        section["thickness"]["trailing_edge_shape"] = "cut_off"
        if change in ("thin", "thick"):
            section["thickness"]["trailing_edge_thickness_m"] *= (
                0.6 if change == "thin" else 1.4
            )
        if change.startswith("angle_"):
            section["camberline"]["outlet_metal_angle_deg"] = -float(
                change.split("_")[1]
            )
        if change == "rounded":
            section["thickness"]["trailing_edge_shape"] = "rounded"
    resolution = {"legacy": 0, "four": 4, "twelve": 12}.get(change, 8)
    design = build_design(
        config,
        options=dict(
            cutoff_resolution=resolution, inflation_enabled=change != "no_inflation"
        ),
    )
    configuration, _ = _configuration_for_design(design)
    from turbodash.meshing.kernel.meshing import cutoff

    original_apply = cutoff.apply
    protected_checks = []

    def checked_apply(curves, surface, boundaries, feature, profile):
        before, cells, edges, local = mesh_2d.collect_fluid_mesh(surface, boundaries)
        walls = np.unique(
            np.concatenate([e[:, :2].ravel() - 1 for e in edges.values()])
        )
        first = np.unique(
            np.concatenate([c - 1 for c in cells if np.isin(c - 1, walls).any()])
        )
        report = original_apply(curves, surface, boundaries, feature, profile)
        after, newcells, _, _ = mesh_2d.collect_fluid_mesh(surface, boundaries)
        np.testing.assert_array_equal(before[first], after[first])
        assert len(cells) == len(newcells)
        for a, b in zip(cells, newcells):
            np.testing.assert_array_equal(a, b)
        protected_checks.append(True)
        return report

    monkeypatch.setattr(cutoff, "apply", checked_apply)
    gmsh.initialize(["cutoff_test", "-v", "2"], readConfigFiles=False)
    gmsh.option.setNumber("General.Terminal", 0)
    try:
        section = mesh_3d.generate_section(
            design.blade, design.curves, configuration["mesh"]["numerics"]
        )
        report = section["transition"].get("cutoff_transition")
        if change in ("legacy", "rounded"):
            assert report is None
        elif change == "no_inflation":
            assert report["cap_elements"] >= resolution
            assert report["policy"] == "feature-sizing-only"
            assert not protected_checks
        else:
            assert report["cap_elements"] >= resolution
            assert protected_checks == [True]
            assert report["first_ring_nodes_fixed"]
            assert not report["connectivity_changed"]
            assert report["selected"]["area_ratio_max"] <= report["initial"][
                "area_ratio_max"
            ] * (1 + 1e-10)
            assert (
                report["selected"]["skewness_max"]
                <= max(0.75, report["initial"]["skewness_max"] + 0.03) + 1e-12
            )
        assert section["summary"]["minimum_scaled_jacobian"] > 0
        error = np.linalg.norm(
            section["xy"][section["slave"]]
            - section["xy"][section["master"]]
            - [design.meridional_channel.pitch, 0],
            axis=1,
        )
        assert error.max() < 1e-8
        (tmp_path / "evidence.json").write_text(
            json.dumps(
                dict(case=change, summary=section["summary"], transition=report),
                indent=2,
            )
        )
        np.savez_compressed(
            tmp_path / "mesh.npz",
            xy=section["xy"],
            **{f"cells_{k}": v for k, v in section["cells"].items()},
        )
    finally:
        gmsh.finalize()


def test_cutoff_volume_with_independent_physical_endwalls(tmp_path):
    config = default_config()
    for section in config["sections"]:
        section["thickness"]["trailing_edge_shape"] = "cut_off"
    manifest = generate_mesh(
        config,
        tmp_path,
        options=dict(
            target_size_mm=30.0,
            first_height_mm=0.24,
            profile_points=201,
            endwall_linked=False,
            endwall_hub_first_height_mm=0.12,
            endwall_shroud_first_height_mm=0.18,
        ),
    )
    quality = manifest["summary"]["quality"]
    assert quality["min_determinant_jacobian"] > 0
    assert quality["max_periodic_error_mm"] < 1e-8
    feature = manifest["reference_summary"]["core_transition"]["cutoff_transition"]
    assert feature["cap_elements"] >= 8
    wall = manifest["summary"]["endwall_inflation"]["first_normal_height_mm"]
    assert wall["hub"]["median"] == pytest.approx(0.12, rel=0.01)
    assert wall["shroud"]["median"] == pytest.approx(0.18, rel=0.01)
