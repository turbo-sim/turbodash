"""Actual two-hole sweeps retain both walls through volume assembly/export."""
from types import SimpleNamespace

import numpy as np
import pytest

gmsh = pytest.importorskip("gmsh")
from turbodash.meshing.kernel.meshing import mesh_3d
from turbodash.meshing.kernel.meshing.quality import analyze_volume
from test_splitter_mesh_kernel import _circle_profile, _passage, _numerics


def _mapping():
    transform = np.eye(4)
    transform[0, 3] = 6.0
    return SimpleNamespace(orientation=1, characteristic_length=6., is_linear=True,
                           periodic_transform=lambda: transform)


@pytest.fixture
def swept():
    gmsh.initialize(["splitter_volume_test", "-v", "0"], readConfigFiles=False)
    try:
        walls = {"main_blade": _circle_profile(np.array([-.9, 4.]), .35),
                 "splitter": _circle_profile(np.array([.9, 6.]), .25)}
        numerics = _numerics()
        section = mesh_3d.generate_section(walls["main_blade"], _passage(), numerics,
                                           wall_blades=walls)
        xy = section["xy"]
        xyz = np.stack([np.column_stack((xy, np.full(len(xy), z)))
                        for z in (0., .4, 1.)])
        mapping = _mapping()
        counts = mesh_3d.assemble_volume(section, xyz, mapping)
        yield section, xyz, mapping, numerics, counts
    finally:
        if gmsh.isInitialized():
            gmsh.finalize()


def test_two_wall_volume_has_positive_cells_and_audited_export(swept, tmp_path):
    section, sections_xyz, mapping, _, counts = swept
    validation = mesh_3d.validate_volume(section, sections_xyz, mapping)
    assert validation["min_determinant_jacobian"] > 0
    assert validation["min_sicn"] > 0
    names = {"main_blade", "splitter", *mesh_3d.BOUNDARIES[1:]}
    assert set(validation["boundary_names"]) == names
    xyz, blocks, tags, periodic = mesh_3d.collect_volume_arrays()
    assert sum(len(value) for value in blocks.values()) == sum(counts.values())
    report, _ = analyze_volume(xyz, blocks, tags, **periodic)
    assert report["metrics"]["skewness"]["max"] < 1
    surface_xyz, patches = mesh_3d.collect_surface_mesh()
    np.testing.assert_array_equal(surface_xyz, xyz)
    assert set(patches) == names
    assert all(sum(len(block) for block in values) > 0 for values in patches.values())
    exported = mesh_3d.export_cgns(tmp_path / "two_wall.cgns",
        {"boundary_types": {"main_blade": "BCWallViscous", "splitter": "BCWallViscous"},
         "length_scale": .001}, mapping)
    assert set(exported["boundaries"]) == names
    assert exported["boundaries"]["splitter"]["bc_type"] == "BCWallViscous"
    assert exported["volume_cells"] == sum(counts.values())


def test_both_wall_collars_are_fixed_and_excluded_from_outer_constraints(swept):
    section, _, _, numerics, _ = swept
    walls = np.unique(np.concatenate([section["boundaries"][name].ravel()
                                     for name in section["wall_names"]]))
    deformation = mesh_3d.CoreDeformation(section, numerics, protected_nodes=walls,
        wall_names=section["wall_names"], sliding_boundaries=("inlet", "outlet"),
        weight_mode="mean_value", untangle=True)
    assert deformation.wall_names == ("main_blade", "splitter")
    np.testing.assert_array_equal(deformation.collar, walls)
    assert not np.intersect1d(walls, deformation.free).size
    deformed = deformation.deform_prescribed(section["xy"], 6.)
    np.testing.assert_allclose(deformed, section["xy"], atol=1e-11, rtol=0)
    # Both walls are prescribed in the tangential inlet/outlet solve as well.
    assert np.isin(walls, deformation.tangential[0]).all()


def test_native_reload_discovers_named_wall_patches(swept, tmp_path):
    path = tmp_path / "two_wall.msh"
    gmsh.write(str(path))
    gmsh.finalize()
    surfaces = mesh_3d.load_mesh_surfaces(path)
    assert set(surfaces) == {"main_blade", "splitter", *mesh_3d.BOUNDARIES[1:]}
    for points, polygons in surfaces.values():
        assert len(points) and len(polygons)


def test_export_existing_named_wall_mesh_with_provider_mapping(swept, tmp_path):
    _, _, mapping, _, counts = swept
    gmsh.write(str(tmp_path / "stator_mesh_3d.msh"))
    gmsh.finalize()
    settings = {
        "filename": "two_wall.cgns", "length_scale": .001,
        "boundary_types": {"main_blade": "BCWallViscous", "splitter": "BCWallViscous"},
    }
    exported = mesh_3d.export_mesh(
        tmp_path, {"mesh": {"cgns": settings}}, tmp_path, meridional_channel=mapping,
    )
    assert exported["volume_cells"] == sum(counts.values())
    assert set(exported["boundaries"]) == {"main_blade", "splitter", *mesh_3d.BOUNDARIES[1:]}
    assert exported["boundaries"]["splitter"]["bc_type"] == "BCWallViscous"


def test_native_export_preserves_named_walls_and_physical_coordinates(swept, tmp_path):
    _, _, mapping, _, counts = swept
    xyz, _, _, _ = mesh_3d.collect_volume_arrays()
    gmsh.write(str(tmp_path / "stator_mesh_3d.msh"))
    gmsh.finalize()
    settings = {
        "filename": "impeller.cgns",
        "length_scale": .001,
        "boundary_types": {
            "main_blade": "BCWallViscous",
            "splitter": "BCWallViscous",
        },
    }
    exported = mesh_3d.export_mesh(
        tmp_path, {"mesh": {"cgns": settings}}, tmp_path,
        meridional_channel=mapping,
    )

    zone = mesh_3d.read_adf(tmp_path / "impeller.cgns").get(
        label="CGNSBase_t").get(label="Zone_t")
    coordinates = zone.get(label="GridCoordinates_t")
    restored_xyz = np.column_stack([
        coordinates.get(name=name).data
        for name in ("CoordinateX", "CoordinateY", "CoordinateZ")
    ])
    np.testing.assert_allclose(restored_xyz, xyz * .001, atol=1e-14, rtol=0)
    assert exported["volume_cells"] == sum(counts.values())
    assert exported["validation"]["boundary_partition_complete"]
    assert exported["validation"]["boundary_normals_outward"]
    boundaries = zone.get(label="ZoneBC_t")
    for name in ("main_blade", "splitter"):
        assert boundaries.get(name=name).data == "BCWallViscous"
        assert exported["boundaries"][name]["bc_type"] == "BCWallViscous"
    assert not gmsh.isInitialized()


def test_legacy_boundary_contract_remains_unchanged():
    assert mesh_3d._section_surfaces({"wall_names": ["blade"],
        "boundaries": {name: np.empty((0, 2), int) for name in mesh_3d.BOUNDARIES[:-2]}}) == mesh_3d.SURFACES
    assert set(mesh_3d.boundary_types()) == set(mesh_3d.BOUNDARIES)
