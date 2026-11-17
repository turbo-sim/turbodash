"""Both wall families retain reference identity during the shared core solve."""
from copy import deepcopy
import json
from pathlib import Path

import numpy as np
import pytest

from turbodash.geometry.impeller import load_config
from turbodash.geometry.impeller import splitter_meshing
from turbodash.geometry.impeller.meshing import _project
from turbodash.meshing.kernel.meshing.mesh_2d import calculate_inflation_profile


ROOT = Path(__file__).parents[1]
DATA = ROOT / "development/meshing_controls/splitter_2d/data"


@pytest.fixture(scope="module")
def prepared():
    design = splitter_meshing.SplitterMeshDesign(load_config(DATA / "source_case.yaml"))
    report = json.loads((DATA / "level_0/report.json").read_text(encoding="utf-8"))
    numerics = report["configuration"]
    with np.load(DATA / "level_0/section.npz", allow_pickle=False) as saved:
        section = {key: saved[key].copy() for key in ("xy", "slave", "master")}
        section["cells"] = {int(key[6:]): saved[key].copy() for key in saved.files if key.startswith("cells_")}
        section["boundaries"] = {key[9:]: saved[key].copy() for key in saved.files if key.startswith("boundary_")}
    section.update(profile=calculate_inflation_profile(numerics["inflation_layers"]),
                   wall_names=["main_blade", "splitter"])
    design.prepare_reference(section, numerics)
    return design, section, numerics


def test_prepared_geometry_and_span_profiles_are_cached(monkeypatch):
    config = load_config(DATA / "source_case.yaml")
    original = deepcopy(config)
    calls = []
    builder = splitter_meshing.build_impeller

    def counted(value):
        calls.append(value)
        return builder(value)

    monkeypatch.setattr(splitter_meshing, "build_impeller", counted)
    design = splitter_meshing.SplitterMeshDesign(config)
    reference = design.passage(.5)
    for eta in (0., .25, .75, 1.):
        passage = design.passage(eta)
        assert passage.geometry is design.geometry
        assert passage.mapping is design.mapping
        assert design.passage(eta) is passage
    assert design.passage(.5) is reference
    assert len(calls) == 1
    assert config == original


def test_wall_ownership_is_disjoint_and_includes_both_inflation_collars(prepared):
    design, section, numerics = prepared
    main = design.collar_correspondence["main_blade"]["nodes"]
    splitter = design.collar_correspondence["splitter"]["nodes"]
    assert not np.intersect1d(main, splitter).size
    np.testing.assert_array_equal(np.union1d(main, splitter), design._deformation.collar)
    for name, values in design.collar_correspondence.items():
        wall = np.unique(section["boundaries"][name])
        assert np.isin(wall, values["nodes"]).all()
        assert len(values["nodes"]) > len(wall)
    factor = design._deformation.factor
    assert design.prepare_reference(section, numerics).factor is factor


@pytest.mark.parametrize("eta", [0., .25, .75, 1.])
def test_actual_reference_mesh_maps_both_walls_without_losing_layers(prepared, eta):
    design, section, numerics = prepared
    original = section["xy"].copy()
    ownership = {name: {key: value.copy() for key, value in values.items()}
                 for name, values in design.collar_correspondence.items()}
    prescribed = design.prescribed_section(section, numerics, eta)
    actual = design.deform_section(section, numerics, eta)
    np.testing.assert_array_equal(actual[design._deformation.collar], prescribed[design._deformation.collar])
    np.testing.assert_array_equal(section["xy"], original)
    np.testing.assert_allclose(actual[section["slave"]] - actual[section["master"]],
        np.tile([design.mapping.pitch, 0], (len(section["slave"]), 1)), atol=1e-10, rtol=0)
    for name, values in design.collar_correspondence.items():
        for key, value in values.items():
            np.testing.assert_array_equal(value, ownership[name][key])
        wall = np.unique(section["boundaries"][name])
        splines = design.passage(eta).wall_blades[name]["boundary_splines"]
        owners, parameters = _project(actual[wall], splines)
        nearest = np.empty_like(actual[wall])
        for number, spline in enumerate(splines):
            selected = owners == number
            nearest[selected] = spline(parameters[selected])
        np.testing.assert_allclose(actual[wall], nearest, atol=2e-7, rtol=0)
    for block in section["cells"].values():
        a = original[block]
        b = actual[block]
        for j in range(block.shape[1]):
            r0, r1 = a[:, (j + 1) % block.shape[1]] - a[:, j], a[:, (j + 2) % block.shape[1]] - a[:, j]
            d0, d1 = b[:, (j + 1) % block.shape[1]] - b[:, j], b[:, (j + 2) % block.shape[1]] - b[:, j]
            reference = r0[:, 0] * r1[:, 1] - r0[:, 1] * r1[:, 0]
            target = d0[:, 0] * d1[:, 1] - d0[:, 1] * d1[:, 0]
            assert np.all(target / reference > 0)


def test_reference_span_is_exact_identity(prepared):
    design, section, numerics = prepared
    np.testing.assert_array_equal(design.deform_section(section, numerics, .5), section["xy"])
