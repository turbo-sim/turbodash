# Impeller meshing integration review

This records the initial integration. The updated downstream domain, default inflation/recombination, deformation corrections, and retained 2D results are documented in [the subsequent revision review](meshing_revision_review.md).

The existing TurboMoC mesher is suitable for a midspan reference mesh followed by a conforming spanwise sweep. Its original blade-row adapter is **not** sufficient for the impeller: that adapter scales one section isotropically, whereas this impeller has independent hub/shroud angles and thicknesses, a prescribed rake, and independently placed blade edges. The implemented integration adds an impeller geometry adapter while retaining TurboMoC's CAD meshing, sparse deformation, volume assembly, validation, quality analysis, and viewer.

This review concerns geometry transfer and mesh construction. It does not assess aerodynamic performance or establish CFD resolution requirements.

## Existing implementation and reuse

| Responsibility | Existing implementation | Integration decision |
| --- | --- | --- |
| Actual impeller sections and physical mapping | `turbodash.geometry.impeller.geometry`, `mapping` | Evaluate these unchanged at the requested span stations. |
| Blade CAD conversion | `turbodash.geometry.blade_parametrization.turbomoc_adapter` | Reuse common sampled-profile/spline conversion where its input contract applies; keep impeller coordinate conversion explicit. |
| Reference 2D mesh | `turbo_moc.meshing.mesh_3d.reference_mesh`, `mesh_2d` | Import directly. |
| Sparse harmonic core deformation | `turbo_moc.meshing.mesh_3d.CoreDeformation` | Reuse its factorization and mesh checks; support prescribed impeller boundary displacement through a small generic extension. |
| Hexahedron/prism volume assembly | `turbo_moc.meshing.mesh_3d.volume_mesh` | Import directly, supplying the actual impeller section deformation. |
| Jacobians, exterior patches, periodic correspondence | `turbo_moc.meshing.mesh_3d.validate_volume` | Retain unchanged. These are mesh validity checks, not the removed blade collision checks. |
| Volume metrics and cell selection | `turbo_moc.meshing.quality`, `inspection` | Import directly; preserve original cell IDs and metric values. |
| 2D mesh plotting | `turbo_moc.app.plots` | Reuse reference-edge extraction and meridional projection; adapt axes and presentation. |
| Browser 3D rendering and controls | `turbodash.visualization.vtk`, `vtk_assets` | Serve the installed TurboMoC renderer, edge shader, and orientation widget. Do not copy their JavaScript. |
| Background workers and artifacts | `turbodash.apps.shared.mesh_jobs` | Extend the existing trusted backend dispatch; reuse opaque handles, cancellation, timeout, and atomic status files. |

The installed companion package is the **editable TurboMoC 1.2.2 checkout** at `../method_of_characteristics`. The small `CoreDeformation`/`volume_mesh` extensions are changes in that checkout, not copied into TurboDash and not yet a published dependency release. Running this integration elsewhere requires that updated checkout, including `SUPPORTS_INDEPENDENT_SECTIONS`; installing an older package with the same nominal version is insufficient. An explicit capability check reports the missing integration rather than falling back to the wrong section model.

The companion upgrade also exposed a pre-existing export assumption: newer previews add a small display overhang at the blade ends. The preview now accepts an optional padding value, and physical turbine STL exports explicitly request zero. Its normal display default remains unchanged. This compatibility fix prevents a rendering adjustment from changing exported endwall dimensions.

## What the mesher does

1. Transfer the closed midspan profile into OpenCASCADE spline curves. Build one passage whose two periodic curves are exact pitch-translated copies. The blade is an internal boundary of the fluid surface.
2. Generate the one-dimensional edge mesh and verify periodic node correspondence. Apply the selected blade/domain sizes, optional inflation, core grading, and recombination settings. Generate triangles/quadrilaterals and save the reference connectivity.
3. Retain that connectivity at every span station. Prescribe the blade and periodic boundaries at the new span, then solve a positive-weight harmonic displacement problem for free interior nodes. Inlet/outlet caps retain their streamwise coordinate while interior cap nodes may slide tangentially; periodic corners remain anchored. Factor the sparse systems once and reuse them across span.
4. Map each deformed chart onto its actual impeller stream surface. Join consecutive triangles into prisms and consecutive quadrilaterals into hexahedra. This is a conforming sweep, not an independent remesh at each span.
5. Check positive element Jacobians and signed inverse condition numbers, all seven exterior patches, and a complete one-pitch periodic node bijection. Compute quality on the physical volume cells. Save the native mesh, connectivity/metrics, and browser boundary datasets.

The original `volume_mesh` fast path skips deformation whenever the scalar section scale is one. Independent angle, thickness, or rake changes can exist even when the two sections have the same conformal chord. A correct impeller extension must therefore select the custom deformation before that scale-only shortcut.

## Physical coordinates and fidelity

The impeller's original geometry uses metres and mathematical positive circumferential angle $\theta$. At each span $v$ its blade chart is

$$m'(u,v)=\int_{\mathrm{LE}}^{u}\frac{dm}{r}.$$

Both $m'$ and $\theta$ are dimensionless. TurboMoC's meshing chart is a dimensional, reflected/swapped representation:

$$\mathbf{q}=(-R_{\mathrm{ref}}\theta,\;-R_{\mathrm{ref}}m'),$$

where $R_{\mathrm{ref}}$ is in millimetres. Mapping back to the blade uses the original impeller's `StreamSurfaceSection`, including its actual channel beyond the blade footprint and its explicit endpoint tangent extensions. Cartesian coordinates are

$$\mathbf{x}=(r\cos\theta,\;r\sin\theta,\;z).$$

The adapter preserves the independently normalized wall arclengths, bowed leading/trailing-edge locations, spanwise inlet-angle interpolation, thickness laws, stacking offsets, and rake. Replacing those with TurboMoC's generic identical-parameter B-spline wall interpolation or with a cylindrical averaged row would change the geometry.

The right periodic chart boundary is the left boundary translated by the positive chart pitch. Because $q_x=-R_{\mathrm{ref}}\theta$, its physical transform is rotation by **minus** one blade pitch about $+Z$. The blade-to-blade plot should use $m'/m'_{\mathrm{tot}}$ by default and $θ$ in radians, with the actual midspan blade chord defining the normalization. Upstream/downstream extensions legitimately lie outside $[0,1]$.

The meridional mesh view is a projection of the actual swept periodic-boundary stations onto $(z,r)$. It is not a separately generated two-dimensional channel CFD mesh. This distinction should appear in its caption.

Native Gmsh meshes, volume NPZ datasets, and browser XYZ coordinates use **mm**. The impeller source configuration remains in **m**. The current ZIP contains these native mesh artifacts and reports; it does not expose a new impeller CGNS export. Any later CGNS integration must explicitly apply the existing $10^{-3}$ conversion to metres and reconstruct the impeller mapping correctly.

## Strengths and limitations

- The reference topology is shared across span. Periodic faces therefore retain node correspondence, and the three-dimensional mesh has conforming interfaces between span layers.
- The sparse core matrix can be reused across the sweep. The expensive CAD and planar meshing stages run once per generated mesh, rather than once per section.
- Inspection uses saved physical volume cells. Worst-cell, threshold, slice, and span-layer selections neither regenerate the mesh nor interpolate its quality values.
- A swept mesh is only as good as its deformation. Strong hub-to-shroud turning changes, rake, rapid endwall curvature, or too few span layers can produce very skewed or inverted cells despite a good midspan mesh. Invalid cells must produce a clear failure, not a displayed successful mesh.
- The initial impeller integration uses a triangular reference mesh and prismatic volume cells. A recombined quadrilateral trial developed a concave cell during the spanwise deformation. The imported mesher supports quads/hexes, but enabling that path here requires further deformation/resolution work; the current default should not be described as a hexahedral mesh.
- The mesh has no tip-clearance volume, splitters, or independent hub/shroud boundary-layer construction. These require additional topology. Existing blade-normal inflation in a section is not a full three-dimensional wall-normal extrusion.
- Inflation remains experimental for this impeller sweep. A real trial with a 0.02 mm reference first layer and a 0.2 mm stack retained valid inflation quads but inverted ten core triangles near the hub/leading-edge region. It was rejected by the mesh checks. Keeping inflation optional does not mean arbitrary layer settings are reliable.
- Reference-chart spacing is not a uniform physical spacing around a centrifugal passage. Locally the physical in-surface scale is $r/R_{\mathrm{ref}}$, before any additional span deformation. A single chart size cannot prescribe the same physical first-layer height everywhere.
- Reference-cell quality and physical-volume quality answer different questions. The viewer's volume quality is the relevant check after mapping and sweep. TurboMoC uses explicit geometric definitions: maximum face equiangular skewness; minimum face-normal/centroid-connector orthogonality; maximum/minimum edge-length aspect ratio. They are not claimed to match an identically named CFD-solver metric.
- The generic TurboMoC saved-design loader reconstructs its own `Design` and `MeridionalChannel`. It cannot reconstruct arbitrary impeller profiles. Impeller artifacts need their source configuration and an impeller-aware loader; a successful saved/reloaded mesh must not silently fall back to a scaled midspan blade.

## App responsiveness and artifact handling

Gmsh owns process-global state and installs signal handlers. Mesh generation runs in the existing isolated worker, launched explicitly from the Meshing tab. Geometry edits retain the existing fast update path and mark any earlier mesh as stale. They do not initiate a new mesh automatically.

The job identity includes the accepted geometry and resolved mesh settings. Server and browser guards prevent a late result from an older design from becoming the current mesh or an enabled current-design download. Inspection and archive reads resolve server-owned opaque handles, not browser-supplied filesystem paths. Worker status uses atomic writes; cancellation and the shared timeout prevent an abandoned native calculation from occupying the server indefinitely.

Cost grows mainly with CAD/2D generation, the number of reference nodes, and the product of reference cells and span layers. Volume metric calculation, compressed artifact output, and browser surface extraction can be significant on fine meshes. The impeller's existing monotone mapping tables avoid repeated nonlinear inverse solves. The viewer already bounds displayed datasets and cached inspection results; changing viewing controls should never remesh.

## Verification record

The generic TurboMoC extension has passed **20 tests**: seven new independent tests in `method_of_characteristics/tests/test_span_shape_deformation.py`, the six existing `test_stator_mesh_3d.py` cases, and seven existing `test_design_meshing.py` cases. They exercise the real volume writer for equal-conformal-chord sections with different blade shapes, the unchanged original path, harmonic factor reuse with free interior nodes, explicit protected-collar indices and outer-boundary overlap rejection, inlet/outlet tangential sliding with fixed normal coordinates, malformed targets, loss of periodicity, inverted cells, and existing axial/radial/curved CGNS exports. Both custom and original paths retain positive Jacobians and complete periodic maps. The broader seven-case suite includes actual CAD/reference meshing, tapered axial sections, radial inflow/outflow, and curved channels; it passed in 53.32 s.

Command, run from the `method_of_characteristics` checkout:

```powershell
..\turbodash\.venv\Scripts\python.exe -m pytest tests/test_span_shape_deformation.py tests/test_stator_mesh_3d.py -q --basetemp .pytest_cache/span_hook_collar_verified
..\turbodash\.venv\Scripts\python.exe -m pytest tests/test_design_meshing.py -q --basetemp .pytest_cache/span_hook_legacy_sweep
```

The impeller adapter's five tests also pass, including a real eight-layer volume, coordinate transfer at five spans, signed-rake/bowed-footprint preservation, closed CAD tangents, saved reconstruction, seven exterior patches, and direct blade-wall agreement with its target CAD to $2\times10^{-7}$ mm. The explicit node-to-CAD projection was tightened after the initial sweeps to retain the very small rounded-tip nodes correctly.

Two real impeller meshes were generated again after the projection and protected-collar refinements, and their saved reports were independently inspected:

| Quantity | Default geometry | Modified geometry |
| --- | ---: | ---: |
| Reference nodes | 3,037 | 2,934 |
| Reference triangles | 5,789 | 5,613 |
| Span layers | 16 | 12 |
| Volume nodes | 51,629 | 38,142 |
| Volume prisms | 92,624 | 67,356 |
| Reference meshing time | 4.707 s | 10.461 s |
| Deformation, volume generation and quality time | 2.663 s | 3.009 s |
| Full meshing API time | 7.712 s | 14.347 s |
| Sampled CAD/polyline deviation | 0.000496 mm | 0.000922 mm |
| Minimum signed inverse condition number | 0.00825 | 0.00725 |
| Maximum periodic coordinate error | $1.42\times10^{-13}$ mm | $1.42\times10^{-13}$ mm |
| Maximum skewness | 0.9189 | 0.8254 |
| Minimum orthogonality | 0.1362 | 0.2001 |
| Maximum edge aspect ratio | 286.1 | 311.5 |
| Cells with skewness $>0.8$ | 568 | 13 |
| Cells with orthogonality $<0.2$ | 173 | 0 |
| Cells with edge aspect ratio $>100$ | 1,708 | 1,618 |

Both meshes have strictly positive minimum determinant Jacobians. The default has 969 paired periodic nodes. The CAD/polyline deviation is measured against the densely sampled source boundary; it is not a proven analytic CAD error bound. These single-run timings include construction within the meshing API; they exclude worker startup, browser transfer, and rendering, and are not a controlled performance benchmark. Other default runs took 8.46–11.88 s, illustrating normal timing variability.

The modified case changes rake to $8^\circ$, leading-edge hub/shroud stations to 0.04/0.025, trailing-edge hub/shroud stations to 0.85/1.0, trailing-edge bow to -0.03, shroud inlet angle to $-50^\circ$, and shroud maximum thickness to 1.2 times its original value. It uses 401 boundary samples and 12 span layers. The default uses the resolved meshing defaults. Local final artifacts are in `output/mesh_review_final/` and `output/mesh_review_variant_final/`; each retains its source configuration, resolved settings, reference and volume reports, topology, and original cell metrics.

**The construction succeeds, but the default mesh has a measurable poor-quality tail.** Positive cells and exact periodicity establish a valid mesh topology, not adequate CFD resolution. The inspection controls are useful precisely because these high-skewness and high-aspect-ratio cells remain present and visible. Mesh resolution, near-wall spacing, and the span distribution still need application-specific study.

Saved-artifact inspection also passed independently for all five modes: boundary surfaces, 25 worst-skewness cells, the 173 cells with orthogonality $\leq0.2$, span layer 8 containing 5,789 cells, and a physical mid-extent $Z$ slice intersecting 386 cells. No rendering limit was reached. Both final designs produced both 2D mesh figures in all four requested coordinate modes. These operations read saved arrays and did not initialize a new Gmsh mesh.

The app verification is complete:

| Check | Result |
| --- | --- |
| Mesh jobs, app transactions, client guards, and mesh views | 71 passed, 1 skipped |
| Shared meshing, app, workbench, and plotting regressions | 55 passed |
| Shared VTK renderer and asset regressions | 45 passed |
| Companion geometry previews and physical export compatibility | 11 passed |
| `development/impeller/check_meshing.py` | 10 browser checks passed; no page/server errors |
| Existing `development/impeller/check_workbench.py` | 15 browser checks passed; no page/server errors |
| Browser request to completed default mesh | 12.161 s in the recorded run |
| Existing delayed tooltips | 751 ms in the recorded workbench run |

The new browser check ran a real isolated mesh worker, displayed both 2D meshes and all five 3D inspection modes, downloaded the ZIP, invalidated an outdated mesh after settings changes, confirmed the mesh did not mutate geometry, and returned to the geometry tab. The existing workbench checks covered the current geometry editing behavior. Both suites used an isolated headless browser, with no control of the user's browser.

Mesh plots and downloads also reject delayed responses after geometry, mesh settings, or native wall edits change. Browser-returned numbers are normalized before checking geometry identity. Atomic worker-status publication retries brief Windows file-sharing locks; a regression test covers this observed integration failure.
