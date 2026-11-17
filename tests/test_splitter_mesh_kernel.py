"""Two independently named wall holes share one periodic reference mesh."""
import numpy as np
import pytest
from scipy.interpolate import BSpline

gmsh = pytest.importorskip("gmsh")
from turbodash.meshing.kernel.meshing import mesh_2d, mesh_3d


def _circle_profile(center, radius, *, clockwise=False):
    kappa = 4 * (np.sqrt(2) - 1) / 3
    angles = np.arange(5) * np.pi / 2
    direction = -1 if clockwise else 1
    angles *= direction
    splines = []
    for a, b in zip(angles[:-1], angles[1:]):
        start, end = np.array([np.cos(a), np.sin(a)]), np.array([np.cos(b), np.sin(b)])
        tangent_a = direction * np.array([-np.sin(a), np.cos(a)])
        tangent_b = direction * np.array([-np.sin(b), np.cos(b)])
        points = np.array([start, start + kappa*tangent_a,
                           end - kappa*tangent_b, end]) * radius + center
        splines.append(BSpline([0]*4+[1]*4, points, 3))
    return {"pitch": 6., "boundary_splines": splines}


def _passage():
    line = BSpline([0, 0, 1, 1], [[0., 0.], [0., 10.]], 1)
    return {"reference_spline_names": ("centre",), "reference_sample_counts": (2,),
            "centre": line, "periodic_left": np.array([[-3., 0.], [-3., 10.]]),
            "periodic_right": np.array([[3., 0.], [3., 10.]]),
            "inlet": np.array([[-3., 0.], [3., 0.]]),
            "outlet": np.array([[-3., 10.], [3., 10.]])}


def _numerics():
    return {"blade_size": .12, "domain_size": .5, "curvature_elements": 20,
            "algorithm": 6, "recombine": True, "recombination_algorithm": 1,
            "smoothing_steps": 3, "core_transition_basis": "inflation_front",
            "core_quality_optimization": False,
            "inflation_layers": {"enabled": True, "first_height": .02,
                                 "growth_ratio": 1.2, "thickness": .11}}


def test_two_named_walls_have_separate_inflation_and_one_periodic_fluid_region():
    gmsh.initialize(["two_wall_test", "-v", "0"], readConfigFiles=False)
    try:
        walls = {"main_blade": _circle_profile(np.array([-.9, 4.]), .35),
                 "splitter": _circle_profile(np.array([.9, 6.]), .25, clockwise=True)}
        numerics = _numerics()
        section = mesh_3d.generate_section(walls["main_blade"], _passage(), numerics,
                                           wall_blades=walls)
        report = mesh_2d.compute_mesh_report(
            section["surface_tag"], section["boundary_curve_tags"],
            inflation=numerics["inflation_layers"], wall_names=section["wall_names"])
        assert section["wall_names"] == ["main_blade", "splitter"]
        assert set(section["boundaries"]) == {"main_blade", "splitter", "inlet", "outlet",
                                               "periodic_left", "periodic_right"}
        assert report["summary"]["connected_cell_regions"] == 1
        assert report["summary"]["fluid_area_mm2"] == pytest.approx(
            60 - np.pi*(.35**2+.25**2), rel=.002)
        assert report["quality"]["all_cells"]["scaled_jacobian"]["min"] > 0
        assert report["periodic_node_pairs"] == len(section["slave"]) > 10
        assert set(report["cell_data"]["inflation_wall"]) >= {-1, 0, 1}
        for name in walls:
            layers = report["inflation_by_wall"][name]
            assert layers["wall_edge_coverage_fraction"] > .95
            assert layers["first_height_mm"]["p50"] == pytest.approx(.02, rel=.05)
            assert report["inflation_core_area_ratio_by_wall"][name]["count"] > 10
        # The two disconnected wall loops change the Euler characteristic
        # of the connected fluid region to 1 - 2 holes.
        cells = [cell for block in section["cells"].values() for cell in block]
        edges = mesh_2d.edge_topology(cells)
        assert len(section["xy"]) - len(edges) + len(cells) == -1
    finally:
        gmsh.finalize()


def test_each_wall_winding_has_its_own_convex_front_metric():
    gmsh.initialize(["wall_winding_test", "-v", "0"], readConfigFiles=False)
    try:
        gmsh.model.add("opposite_winding")
        profiles = {"main_blade": _circle_profile(np.array([-.9, 4.]), .35),
                    "splitter": _circle_profile(np.array([.9, 6.]), .25, clockwise=True)}
        curves = {name: mesh_2d.add_blade_boundary(profile, .12)
                  for name, profile in profiles.items()}
        gmsh.model.occ.synchronize()
        profile = {"enabled": True, "stack_thickness": .2, "last_height": .04}
        values = mesh_2d.configure_core_transition(curves, _numerics(), profile)
        # Both convex offset fronts must expand even though the two CAD
        # contours are oppositely oriented.
        assert values["nominal_front_spacing_min_mm"] > values["tangential_spacing_min_mm"] * 1.4
        assert values["wall_names"] == ["main_blade", "splitter"]
    finally:
        gmsh.finalize()


def test_legacy_single_blade_section_keeps_its_boundary_contract():
    gmsh.initialize(["single_wall_compatibility", "-v", "0"], readConfigFiles=False)
    try:
        section = mesh_3d.generate_section(_circle_profile(np.array([0., 5.]), .35),
                                           _passage(), _numerics())
        assert section["wall_names"] == ["blade"]
        assert set(section["boundaries"]) == {"blade", "inlet", "outlet",
                                               "periodic_left", "periodic_right"}
        assert section["summary"]["minimum_scaled_jacobian"] > 0
    finally:
        gmsh.finalize()
