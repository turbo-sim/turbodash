"""Public method choices and actual shared/periodic volume expansion."""

import numpy as np
import pytest

from turbodash.apps.app_impeller.model import default_config
from turbodash.geometry.impeller.meshing import resolve_options, build_design
from turbodash.meshing.deformation import DEFAULT_METHOD, METHODS
from turbodash.meshing.kernel.meshing.quality import analyze_volume
from turbodash.visualization import vtk


def test_method_choice_changes_job_identity_and_default_is_explained():
    from turbodash.apps.shared.mesh_jobs import impeller_fingerprint
    from turbodash.apps.app_impeller.meshing_view import build_layout

    config = default_config()
    original = resolve_options(config)
    assert original["deformation_method"] == DEFAULT_METHOD == "rbf_tps"
    identities = {
        impeller_fingerprint(
            config, resolve_options(config, {"deformation_method": name})
        )
        for name in METHODS
    }
    assert len(identities) == 6
    with pytest.raises(ValueError, match="Unknown mesh deformation"):
        resolve_options(config, {"deformation_method": "missing"})

    def find(component):
        if getattr(component, "id", None) == "impeller-mesh-deformation_method":
            return component
        children = getattr(component, "children", [])
        for child in children if isinstance(children, list) else [children]:
            found = find(child)
            if found is not None:
                return found

    control = find(build_layout())
    assert control.value == DEFAULT_METHOD
    assert {item["value"] for item in control.options} == set(METHODS)
    default = next(item for item in control.options if item["value"] == DEFAULT_METHOD)
    assert "recommended" in default["label"]
    assert "Recommended default" in default["title"]


def test_public_design_retains_single_wall_contract_and_exposes_splitter():
    config = default_config()
    single = build_design(config)
    assert single.wall_names == ("blade",)
    config["construction"]["splitters"] = True
    split = build_design(config)
    assert split.wall_names == ("blade", "splitter")
    assert split.mapping.pitch_angle == pytest.approx(2 * np.pi / config["blade_count"])
    row = {
        "id": "impeller",
        "num_blades": config["blade_count"],
        "surfaces": {name: {} for name in (*split.wall_names, "hub", "shroud")},
    }
    default = vtk.appearance_settings(row, pane="mesh")
    assert default["surfaces"] == ["blade", "splitter", "hub"]
    blade_only = vtk.update_appearance({}, row, "preset", "blade", pane="mesh")
    assert vtk.appearance_settings(row, blade_only, pane="mesh")["surfaces"] == list(
        split.wall_names
    )


@pytest.mark.parametrize("periodic", [False, True])
def test_neighbor_expansion_uses_actual_shared_and_periodic_neighbors(periodic):
    cube = np.array(
        [
            [0, 0, 0],
            [1, 0, 0],
            [1, 1, 0],
            [0, 1, 0],
            [0, 0, 1],
            [1, 0, 1],
            [1, 1, 1],
            [0, 1, 1],
        ],
        float,
    )
    if periodic:
        other = cube * np.array([2, 1, 1]) + [3, 0, 0]
        xyz = np.vstack((cube, other))
        cells = np.array([np.arange(8), np.arange(8, 16)])
        slave = np.array([9, 10, 13, 14])
        master = np.array([0, 3, 4, 7])
        transform = np.eye(4)
        transform[0, 3] = 5
        options = dict(
            periodic_faces={"right": slave[None]},
            slave=slave,
            master=master,
            periodic_transform=transform,
        )
    else:
        xyz = np.vstack((cube, cube[4:] + [0, 0, 2]))
        cells = np.array([np.arange(8), np.arange(4, 12)])
        options = {}
    blocks, tags = {5: cells}, {5: np.array([1, 2])}
    report, fields = analyze_volume(xyz, blocks, tags, volumes=[1, 2], **options)
    np.testing.assert_array_equal(fields["neighbor_volume_ratio"], [2, 2])
    assert report["metrics"]["neighbor_volume_ratio"]["max"] == 2
    # Legacy callers with no volume field retain their original diagnostics.
    _, legacy = analyze_volume(xyz, blocks, tags, **options)
    assert "neighbor_volume_ratio" not in legacy
