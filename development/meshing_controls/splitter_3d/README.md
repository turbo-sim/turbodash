# Coarse 3D main-blade and splitter prototype

[Open the standalone interactive report](../impeller_main_blade_splitter_volume.html).
The [phased checklist](../splitter_2d/IMPLEMENTATION_PLAN.md) records this bounded
group separately from quality refinement and web-app integration.

The saved report below is historical capability evidence. New runs now use
the native meridional-correspondence elasticity baseline, with cached sparse
factors and no free-core repair. Use the
[current two-geometry benchmark](../spanwise_benchmark/README.md) for current
deformation quality and timing conclusions.

## Reproduce

From the TurboDash repository root:

```powershell
.venv\Scripts\python.exe development/meshing_controls/splitter_3d/run_prototype.py
```

This runs independent 2D hub/shroud checks and shorter/longer splitter checks,
reuses the matching accepted coarse reference, maps 17 native span stations,
assembles and validates the volume, exports native Gmsh and CGNS files, and
writes the HTML report. It uses one main-blade pitch, one main blade and one
splitter. Source geometry is prepared once per design; the elastic sparse
factors and meridional collar correspondence are reused along the span.

`--skip-sanity` reuses saved checks only when their input signature matches.
`--regenerate-reference` regenerates the reference with the same shared compact
controls. The default 16 span intervals use symmetric tanh clustering with
stretch 1.5. These are prototype resolution settings, not endwall inflation
controls.

To update only the report:

```powershell
.venv\Scripts\python.exe development/meshing_controls/splitter_3d/run_prototype.py --report-only
```

To verify the standalone report against its saved native mesh arrays and exercise
its Three.js controls at desktop, high display scale and mobile sizes:

```powershell
.venv\Scripts\python.exe tests/browser_splitter_volume_report.py
```

Browser screenshots and verification evidence stay under the ignored
`build/splitter_volume_report_qa/` directory.

## Historical saved outcome and limits

- 208,496 hexahedra, 230,979 nodes and eight distinct boundary patches.
- All volume determinant Jacobians and signed inverse-condition values are positive.
- 3,655 periodic node pairs; maximum physical periodic error approximately $2.54\times10^{-13}$ mm.
- Both blade walls remain on their target CAD within approximately $2.43\times10^{-13}$ mm in the conformal chart.
- The core solve leaves all prescribed collar coordinates unchanged. Nine local
  free-core repairs were required at the sampled end-span sections.
- Native MSH and CGNS preserve separate `main_blade` and `splitter` patches.
  CGNS coordinates are metres; native arrays and MSH coordinates are millimetres.

The result demonstrates a valid coarse volume, not a finished CFD mesh.
Volume face skewness has p95 0.687 and maximum 0.979; the quality tail needs
improvement before the three-level volume study or app integration. The minimum
signed inverse condition is 0.00350; near-wall anisotropy also affects this metric.

There are 305 cells above 0.9 skewness (0.146% of the volume). End-span chart
checks locate these in movable core cells; none of the poor hub/shroud cells
touch either blade wall or lie entirely within a protected inflation collar.
The next quality pass should improve free-core shapes with walls, collars and
periodic boundaries held fixed. More span layers alone cannot fix those
deformed section shapes. Use the report's Worst skewness action to inspect the
peak cell directly.

All four independent 2D checks are valid and have full reconstructed inflation
coverage. The hub misses the stricter midspan transition-quality review targets
(minimum scaled Jacobian 0.105 and maximum skewness 0.858). The shroud and the
50%/85% splitter-length cases pass those targets. The report keeps validity and
quality-review outcomes separate.

Physical full first-row normal-height estimates range from 0.0953 to 0.3301 mm
on the main blade and from 0.1071 to 0.3301 mm on the splitter, against a
reference-chart first height of 0.2049 mm. These are face-based projections from
the actual swept mesh, not analytic CAD-normal distances or CFD cell-center
distances. Constant physical 3D first height and hub/shroud endwall inflation
are not imposed by this prototype.

## Saved artifacts

- `data/source_case.yaml`: effective geometry.
- `data/reference_section.npz`, `reference_report.json` and `reference.msh`:
  the exact reference topology and controls.
- `data/collar_correspondence.npz`: stable wall family, CAD segment, reference
  parameter and material-coordinate arrays.
- `data/volume_data.npz`: actual saved XYZ span stations and deformed chart coordinates.
- `data/volume_mesh.npz`, `surface_mesh.npz` and `volume_quality.npz`: native
  volume connectivity, all boundary faces and per-volume-cell measurements.
- `data/volume.msh` and `volume.cgns`: native and audited CGNS exports.
- `data/sanity/`: four independent 2D checks, their controls and numerical reports.
- `data/summary.json`, `validation.json`, `deformation.json`, `wall_spacing.json`
  and `manifest.json`: measurements, repairs, provenance and artifact hashes.

The HTML embeds numerical geometry and quality arrays, so it needs no adjacent
files, server or network connection. Its span slider displays actual saved
stations and original cell edges. Surface visibility and colours do not
regenerate geometry or the mesh.
