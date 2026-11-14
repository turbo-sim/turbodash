# Native geometry and meshing in TurboDash

TurboDash owns its meshing source in `turbodash/meshing/kernel/`. The code was
ported from the companion TurboMoC checkout, with its MIT license and source
fingerprints preserved in that directory. Neither an installed `turbo_moc`
package nor the companion checkout is used at runtime. The source checkout is
retained independently; changing it no longer changes TurboDash's mesher.

## Installation and ownership

Install the optional numerical and viewer dependencies with:

```bash
python -m pip install -e ".[mesh]"
```

The `mesh` extra supplies Gmsh, PyVista and Dash VTK directly. Its geometry,
mesh, CGNS, inspection, plotting and browser-renderer modules are packaged with
TurboDash. There is no source-directory environment override or automatic
sibling discovery for this code.

| Responsibility | Native source |
| --- | --- |
| Reference CAD, inflation, core sizing, recombination and periodic checks | `kernel/meshing/mesh_2d.py` |
| Section deformation, 3D sweep, validation and export | `kernel/meshing/mesh_3d.py` |
| Structured nozzle sections, planar slabs and axisymmetric O-grids | `kernel/meshing/nozzle_mesh.py` |
| Preserved structured O-H blade topology and other legacy mesh routines | `kernel/legacy/meshing/` |
| Cell quality and saved-artifact inspection | `kernel/meshing/quality.py`, `inspection.py` |
| Annular and linear mappings, periodic passages and spline geometry | `kernel/geometry/` |
| CGNS ADF writing, reading and stage assembly | `kernel/io/` |
| Geometry previews and saved-mesh plots | `kernel/visualization/`, `kernel/app/plots.py` |
| VTK actor lifecycle, cell-edge rendering and navigation | `kernel/app/assets/` |

The port contains meshing and supporting geometry capabilities. It does not run
a method-of-characteristics solver to construct a TurboDash turbine blade.
Standalone mesh runners that previously solved a nozzle require precomputed
nozzle results. See the kernel provenance notes for the exact port boundary.

## Existing turbine and impeller adapters

`turbodash.meshing.turbomoc` remains the public turbine-row adapter for backwards
compatibility. Its module name is historical; every geometry, preview, mesh and
inspection import resolves to `turbodash.meshing.kernel`.

The turbine adapter meshes an independent axial blade row. It retains midspan
metal angles and physical meridional chord across cylindrical hub and shroud
boundaries, using averaged meanline radii and heights. This adapter does not
model free-vortex twist, endwall flare, tip clearance or coupled multistage
interfaces. Existing TurboGrid geometry export remains separate.

The impeller adapter in `geometry/impeller/meshing.py` evaluates independent
sections of the original impeller geometry, generates a midspan reference mesh,
then deforms and sweeps that connectivity. Splitter meshing and tip clearance
remain outside its scope. A valid reference mesh is retained when a subsequent
3D sweep fails.

Both paths use Gmsh quadrilateral blade inflation and optional recombination of
the triangular core. Quads sweep into hexahedra; remaining triangles become
triangular prisms. Turbine meshing selects Frontal-Delaunay algorithm 6 with
inflation and algorithm 8 without inflation; impeller advanced controls can
override the selection. Blossom recombination, five smoothing steps and
curvature refinement remain the starting policy. The port preserves existing
controls; experimental control policies live separately under `development/`
until evaluated.

## Coordinate conventions and resolution

| Artifact | Length units | Rotation axis |
| --- | --- | --- |
| Solved meanline results | metres | Meanline convention |
| Native reference geometry, Gmsh meshes and STL | millimetres | Z |
| Annular conformal chart | reference millimetres | $q=(-R_{ref}\theta,-R_{ref}m')$ |
| Turbine CGNS export | metres | Z |
| Existing TurboGrid geometry | millimetres | X |

Linear-cascade reference sizes are physical millimetres. Annular and impeller
reference sizes are conformal-chart lengths. Mapping and deformation change
physical spacing; an input first-layer height is not a guaranteed uniform 3D
wall-normal distance. Spanwise layer count and stretching control the sweep,
separately from the 2D inflation stack.

Existing inflation inputs are first height, normal growth ratio and maximum
stack thickness. Layer count is derived. Gmsh may shorten or merge stacks near
curvature and neighbouring boundaries. Core grading uses actual blade-edge
spacing and nominal last-layer height. Mesh statistics establish topology and
geometric quality; CFD resolution requires a convergence study and checks
against the selected near-wall treatment.

## Usage and artifacts

```python
from pathlib import Path
import yaml
from turbodash.meshing.turbomoc import generate_mesh, geometry_zip, inspect_mesh

results = yaml.safe_load(Path("demos/basic_demo/demo_axial_turbine.yaml").read_text())
Path("stator_model.zip").write_bytes(geometry_zip(results, stage_index=0, row="stator"))
manifest = generate_mesh(
    results,
    "output/stage_01_stator",
    stage_index=0,
    row="stator",
    options={"span_layers": 12, "inflation_enabled": False},
)
inspection = inspect_mesh("output/stage_01_stator", mode="worst", n=20, metric="skewness")
```

Run Gmsh jobs in separate processes because Gmsh owns process-global state. Use a
fresh output directory for each mesh. The web apps launch isolated workers,
invalidate stale results when inputs change, and require an explicit
generation click. Display and inspection changes read saved artifacts.

Turbine bundles include native reference and volume meshes, CGNS, saved design
and mesh arrays, quality reports, source settings and a manifest. Impeller
bundles currently contain native Gmsh meshes and corresponding reports and
arrays. Boundary names are `blade`, `hub`, `shroud`, `inlet`, `outlet`,
`periodic_left` and `periodic_right`. Reports include quality definitions, which
can differ from a CFD solver's definitions. Metadata identifies the native
kernel and its source version; no external TurboMoC installation is required
to read or regenerate these artifacts.
