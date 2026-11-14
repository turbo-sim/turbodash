# Native meshing kernel

This directory contains TurboDash's numerical meshing implementation. Its source
was transferred from the local TurboMoC 1.2.2 checkout, retaining the MIT license
in [LICENSE.md](LICENSE.md). TurboDash imports and maintains this code directly;
the companion repository and its installed Python package are not required.

`source_manifest.json` records the source commit, the dirty source-worktree
status at transfer, and SHA-256 hashes of the original files. The source checkout
was not modified or deleted. In particular, its uncommitted improvements to
spanwise deformation and geometry preview were included in the transfer.

## Capabilities

- `meshing.mesh_2d`: spline CAD transfer, periodic 1D correspondence, blade
  inflation, automatically graded core sizing, triangle-to-quad recombination,
  quality reports and 2D CGNS export.
- `meshing.mesh_3d`: persisted reference sections, independent span-section
  deformation, conforming hex/prism sweeps, quality validation and audited CGNS.
- `meshing.nozzle_mesh`: structured 2D nozzle sections, planar slab meshes and
  axisymmetric O-grid volumes, accepting an already computed nozzle contour.
- `meshing.inspection` and `meshing.quality`: cell metrics, saved-artifact
  inspection, slices, span layers and threshold/worst-cell selections.
- `legacy.meshing`: the preserved O–H structured blade mesh, alternate stator and
  rotor section meshers, swept passage volume construction and wall-height
  estimator. These are optional APIs, separate from the current staged workflow.
- `geometry`, `configuration`, `io`, `visualization`, and `app.plots/assets`:
  supporting numerical geometry, historical mesh-case readers, CGNS/ADF I/O and
  renderers. The `app` directory contains plotting utilities and static assets;
  it is not a second web application.

The callable `mesh_2d.main` and `mesh_3d.main` case runners accept an explicit
`nozzle_result` supplied by the caller. They do not invoke a method-of-
characteristics solver. The purely geometric circular-arc nozzle inlet was
extracted into `geometry.convergent`; historical fluid-state conversions were
extracted into `configuration.thermodynamics`. No nozzle solver was transferred.

Importing `kernel` itself is lightweight. Gmsh, VTK and thermodynamic helpers
are loaded only by the modules that need them. The existing numerical controls
retain their previous meanings; experimental controls live separately in
`turbodash.meshing.controls`.
