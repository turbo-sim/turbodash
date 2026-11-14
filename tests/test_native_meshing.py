"""Application adapters use packaged numerical source without TurboMoC."""

from pathlib import Path
import subprocess
import sys
import textwrap

import pytest


def test_row_impeller_preview_and_assets_work_with_turbomoc_imports_blocked():
    pytest.importorskip("gmsh")
    pytest.importorskip("pyvista")
    pytest.importorskip("dash_vtk")
    code = textwrap.dedent("""
        import sys

        class BlockTurboMoC:
            def find_spec(self, fullname, path=None, target=None):
                if fullname == "turbo_moc" or fullname.startswith("turbo_moc."):
                    raise ImportError("External TurboMoC import attempted: " + fullname)

        sys.meta_path.insert(0, BlockTurboMoC())
        from pathlib import Path
        import yaml
        from turbodash.meshing import turbomoc as rows
        from turbodash.geometry.blade_parametrization import turbomoc_adapter as adapter
        from turbodash.geometry.impeller.meshing import build_design
        from turbodash.apps.app_impeller.model import default_config
        from turbodash.visualization import vtk_assets, impeller_assets

        assert rows.dependency_status()[0]
        results = yaml.safe_load(Path("demos/basic_demo/demo_axial_turbine.yaml").read_text())
        design, metadata = rows.build_blade_row(results)
        assert metadata["meshing_backend"] == "turbodash.meshing.kernel"
        assert rows.geometry_zip(results)
        assert build_design(default_config()).meridional_channel is not None
        assert vtk_assets.available()
        assert adapter.meshing_source() == vtk_assets._asset_directory().parents[1]
        cube, source = impeller_assets._orientation_source()
        assert cube.is_relative_to(adapter.meshing_source())
        assert "turbomocOrientation" in source
        assert "MIT License" in impeller_assets._cube_license(cube)
        assert not any(name == "turbo_moc" or name.startswith("turbo_moc.") for name in sys.modules)
    """)
    completed = subprocess.run(
        [sys.executable, "-c", code],
        cwd=Path(__file__).resolve().parents[1],
        capture_output=True,
        text=True,
        timeout=120,
    )
    assert completed.returncode == 0, completed.stdout + completed.stderr
