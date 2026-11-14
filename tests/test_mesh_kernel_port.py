"""Native kernel ownership and a real reference/sweep/export integration check."""

from pathlib import Path
import subprocess
import sys

import numpy as np
import pytest


def test_kernel_modules_work_with_companion_imports_blocked():
    """Optional mesh support must no longer rely on a companion installation."""
    pytest.importorskip("gmsh")
    pytest.importorskip("pyvista")
    code = r'''
import importlib
import importlib.abc
from pathlib import Path
import sys

class BlockCompanion(importlib.abc.MetaPathFinder):
    def find_spec(self, fullname, path=None, target=None):
        if fullname == "turbo_moc" or fullname.startswith("turbo_moc."):
            raise AssertionError("External companion import: " + fullname)

sys.meta_path.insert(0, BlockCompanion())
from turbodash.meshing import kernel
root = Path(kernel.__file__).parent
for source in root.rglob("*.py"):
    parts = source.relative_to(root).with_suffix("").parts
    if parts[-1] == "__init__":
        parts = parts[:-1]
    importlib.import_module(".".join((kernel.__name__, *parts)))
assert not any(name == "turbo_moc" or name.startswith("turbo_moc.") for name in sys.modules)
assert (root / "LICENSE.md").is_file()
assert (root / "app" / "assets" / "orientation_cube.js").is_file()
'''
    result = subprocess.run(
        [sys.executable, "-c", code],
        cwd=Path(__file__).resolve().parents[1],
        text=True,
        capture_output=True,
        timeout=120,
    )
    assert result.returncode == 0, result.stdout + result.stderr


@pytest.mark.parametrize("endwalls", [False, True])
def test_native_reference_sweep_and_cgns_roundtrip(tmp_path, endwalls):
    pytest.importorskip("gmsh")
    pytest.importorskip("pyvista")
    from turbodash.meshing.kernel.configuration.project import (
        default_project,
        row_configuration,
    )
    from turbodash.meshing.kernel.geometry.blade_row import build_design
    from turbodash.meshing.kernel.io.cgns_adf import read_adf
    from turbodash.meshing.kernel.meshing import mesh_3d

    config = row_configuration(default_project(), "stator_1")
    config["meridional_channel"]["num_blades"] = 12
    config["blade_geometry"].update(
        r_trailing=0.1, num_baseline_points=100, num_curve_points=100, n_cp=15
    )
    for end in ("inlet", "outlet"):
        config["flow_domain"][end]["extension_length"] = 0.5
    config["flow_domain"]["number_of_points"] = 40
    config["mesh"]["numerics"].update(
        terminal_output=False,
        blade_size=0.7,
        domain_size=3,
        curvature_elements=16,
        smoothing_steps=1,
        span_layers=3,
        span_stretch=0.8,
        algorithm=6,
    )
    config["mesh"]["numerics"]["inflation_layers"].update(
        first_height=0.03, growth_ratio=1.4, thickness=0.15
    )
    if endwalls:
        config["mesh"]["numerics"]["endwall_inflation"] = dict(
            first_height_hub_mm=.05, first_height_shroud_mm=.08,
            minimum_layers=4, growth_hub=1.2, growth_shroud=1.2)
    x = np.linspace(0, 0.01, 80)
    nozzle = {
        "converged": True,
        "wall_final": {
            "x": x.tolist(),
            "y": (0.002 + 0.001 * (x / x[-1]) ** 2).tolist(),
        },
    }
    design = build_design(nozzle, config)
    reference = mesh_3d.reference_mesh(design, config, tmp_path)
    section, restored = mesh_3d.load_section(tmp_path)
    volume = mesh_3d.volume_mesh(section, restored, config, tmp_path)
    exported = mesh_3d.export_mesh(tmp_path, config, tmp_path)

    assert reference["section_cells"] > 0
    assert section["profile"]["enabled"]
    assert volume["cells"]["hexahedra"] > 0
    actual_layers = len(volume["span_stations"]) - 1
    assert sum(volume["cells"].values()) == actual_layers * reference["section_cells"]
    if endwalls:
        assert actual_layers >= 4
        report = volume["endwall_inflation"]
        assert report["first_normal_height_mm"]["hub"]["median"] == pytest.approx(.05, rel=.01)
        assert report["first_normal_height_mm"]["shroud"]["median"] == pytest.approx(.08, rel=.01)
        assert report["edge_growth_limit_achieved"]
    else:
        assert actual_layers == 3
    assert volume["quality"]["min_determinant_jacobian"] > 0
    assert volume["quality"]["max_periodic_error_mm"] < 1e-8
    assert exported["validation"]["boundary_partition_complete"]
    assert exported["validation"]["boundary_normals_outward"]
    filename = tmp_path / config["mesh"]["cgns"]["filename"]
    base = read_adf(filename).get(label="CGNSBase_t")
    np.testing.assert_array_equal(base.data, [3, 3])
