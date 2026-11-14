# Impeller mesh domain and deformation revision

This is a historical integration review. The current mesh inputs, defaults and native Three.js views are described in [passage mesh controls](docs/meshing.md). Its browser regression is `tests/browser_impeller_mesh.py`; the former Plotly check scripts have been retired.

The downstream extension is now defined by physical channel dimensions, inflation and quad recombination are enabled by default, and a successful 2D reference remains visible and downloadable if the 3D sweep fails. The deformation investigation distinguishes defects in the integration from limits of a particular deformation method; the first implementation's failed 3D trials are not evidence that inflation or recombination should generally be disabled.

## Common downstream channel

The old adapter extended each section by a fraction of its own conformal blade chord. Hub and shroud have different chords and different radius histories, so equal fractional extensions did **not** end at the same physical radius. This produced the sloping downstream cap observed in the app.

The revised domain starts at the original full-channel outlet radius $R_2$, independently of where each blade section's trailing edge lies. Its interfaces are

$$R_3=R_2+L_{\mathrm{interspace}},\qquad R_4=R_3+L_{\mathrm{diffuser}}.$$

Both lengths are physical radial distances, entered in millimetres. Every span shares $R_2$, $R_3$, and $R_4$. The defaults are $0.1R_2$ and $0.2R_2$, respectively; they are editable. The mesh plots show the impeller outlet, interspace exit, and diffuser outlet explicitly.

The pinch ratio is $b_3/b_2$, defaulting to one. As requested, its default moves the **shroud toward the fixed hub**. A quintic smoothstep applies the displacement over the interspace, with zero first and second derivatives of the added displacement at both ends. The constant-width vaneless diffuser follows it. A short unchanged tangent region accommodates any rounded trailing-edge overhang before the pinch starts, so the new domain does not move the original blade surface. Other pinch sides are available explicitly in the selector.

`geometry/impeller/mesh_domain.py` supplies this physical extension and its conformal/physical distance maps. The original blade section laws and stream surfaces upstream of the channel exit remain authoritative. The blade-to-blade plot still defaults to $m'/m'_{\mathrm{tot}}$; its physical-$m$ alternatives now include the appended channel's actual arclength.

## Mesh settings

The adapter imports TurboDash's `_mesh_configuration` and no longer forces a triangular core or disables recombination. The visible settings expose the same algorithm controls:

| Control | Revised default |
| --- | --- |
| Blade inflation | Enabled |
| Quad recombination | Enabled |
| Gmsh 2D algorithm | Automatic: 6 with inflation, 8 without |
| Recombination algorithm | 1, Blossom |
| Curvature elements | 30 |
| Smoothing steps | 5 |
| Spanwise layers | 25 |
| Spanwise stretching | 1.5 |
| Inflation growth | 1.2 |

Blank blade/domain sizes resolve from the channel dimensional estimate at factors $1/35$ and $1/8$. Blank first-layer height and stack thickness use factors $1/1000$ and $1/100$. These are **reference-chart millimetres**, as in the imported conformal pipeline. Their physical spacing varies with radius and deformation; the displayed geometric units do not imply a prescribed three-dimensional wall-normal spacing.

The 25-layer setting follows TurboMoC's full-app project defaults, with stretching 1.5. The initial revision used 12 layers from TurboDash's simplified row-meshing interface. This is a default-settings alignment, not a workaround requiring 25 layers: the corrected repair also passes the tested 12-layer volumes. Both counts are selectable; section validity and finite-volume validity are checked independently because positive 2D sections alone do not guarantee positive hexahedra connecting those sections.

## Why the previous sweep could fail

A valid 2D mesh and a successful linear-system solve do not by themselves guarantee positive cells after an arbitrary boundary deformation. The relevant diagnosis is which stage and which cells first lose orientation, whether the prescribed boundary correspondence is correct, and whether the selected interpolation reproduces the required displacement.

The investigation has confirmed three concrete problems:

| Problem | Evidence and correction |
| --- | --- |
| Interior interpolation did not reproduce a general affine displacement | Inverse-edge-square harmonic weights on an irregular mesh are not linearly precise. The impeller's independent profiles include rotations and shears that the original similar-section sweep did not exercise in the same way. Positive mean-value weights reproduce affine fields in direct tests. They also remove the failures in both previously failing complete test artifacts: the recombined mesh without inflation and the mesh with the thin inflation stack. |
| Inflation nodes were classified incorrectly | Treating every quad as an inflation element is false after core recombination. Conversely, a distance-only cutoff missed 131 outer-layer nodes in the thick default stack: their actual CAD distance reached 2.003 mm while the summed nominal stack height was 1.992 mm. The adapter now uses TurboMoC's inflation-column reconstruction and supplements fan nodes by CAD distance. |
| Blade-side correspondence used the wrong coordinate | Equal normalized side arclength is not the same material location when angle and thickness laws vary independently. Transfer now follows the original geometry-law coordinate $u$ rather than matching equal fractions of side arclength. |

These are integration/numerical defects, not an aerodynamic objection to the prototype or a reason to switch off inflation by default. The corrected harmonic interpolation still requires a cell-validity check on general non-affine profiles and mixed quad/triangle meshes; positivity of its weights is not a universal proof that every deformed quad remains convex.

The thick default case initially retained folded core quads near the hub trailing edge after these corrections. A local free-core untangling step removed the folds while retaining the prescribed blade, inflation, and outer-boundary coordinates. An initial small-margin repair made every 2D section positive, but five hexahedra in the first hub layer still failed the physical-volume check. The repair therefore targets a positive margin, rather than merely crossing zero. Its acceptance is based on explicit mesh checks; optimizer termination flags alone neither approve nor reject a mesh.

## Retaining the 2D result

After reference meshing passes its own checks, the backend atomically publishes a `stage: reference` manifest containing its topology, settings, and source geometry. The application can display it while 3D generation is still running. A later volume error leaves this manifest and the reference files available and reports the 3D failure separately.

The 2D plot loader depends on `reference_mesh.npz`, not `mesh_summary.json` or other volume outputs. If a meridional projection itself fails, it does not erase the blade-to-blade reference. The 3D inspection controls remain unavailable until a valid volume exists. A **Download 2D mesh ZIP** action includes the reference files and excludes unavailable or partial volume files. Editing the geometry or any mesh setting marks this retained reference stale and disables its download; it does not launch a new mesh automatically.

## Verified reference and browser behavior

`development/impeller/check_mesh_partial.py` generated a real default reference with the imported Gmsh pipeline, then deliberately failed **only** the volume stage. This is a controlled retention test, not a successful-volume claim.

| Measured reference result | Value |
| --- | ---: |
| Nodes | 8,795 |
| Quadrilaterals | 8,577 |
| Remaining triangles | 2 |
| Quad fraction | 99.9767% |
| Inflation layers | 6 |
| Actual inflation stack | 1.99158 mm in the reference chart |
| Minimum scaled Jacobian reported for the 2D mesh | 0.10437 |
| Full API time through the forced post-reference failure | 7.11 s |

The isolated headless-browser test passed six checks: the real inflated/recombined reference was retained; both the reference and separate failure message were visible; all four coordinate modes worked without any volume file; the three meridional interfaces had common hub/shroud radii; the reference ZIP downloaded without volume files; and a channel edit invalidated it without remeshing. There were no browser or server errors. Six focused view tests also passed, including reference display during a running or failed sweep and stale-response rejection.

Artifacts and screenshots from this run are in `output/mesh_revision_reference/9f4aef9532/`. The check creates a new directory on each run and does not use the user's browser or running app.

## Full-volume deformation verification

The strengthened repair passed the complete 12-layer thick-inflation/recombined test: minimum determinant Jacobian $2.3458\times10^{-4}$ mm³, minimum signed inverse condition number 0.007047, and maximum periodic mismatch $1.27\times10^{-13}$ mm. Four sections needed repair; the largest additional free-core displacement was 0.399 mm measured in the reference chart, not physical XYZ coordinates. The prescribed blade, full inflation stack, and periodic boundaries remained unchanged by the repair.

A fresh 12-layer shroud-pinch test also passed with 102,876 hexahedra, minimum determinant Jacobian $2.28285\times10^{-4}$ mm³, and minimum signed inverse condition number 0.007047. The earlier five failed first-layer hexahedra were therefore a weak-repair-margin problem, not evidence that 12 span layers must always fail.

An early version let three local optimizations reach their 5,000-iteration budget even after obtaining usable cells. The final version targets 0.2 of the reference corner Jacobian and stops once every active corner reaches at least 0.19 and all section corners are positive, then still applies the independent full-volume checks. It reports this explicit geometric acceptance separately from optimizer convergence. This avoids spending iterations minimizing an objective after the required local margin is achieved.

Independent code review confirmed that repair works on copied coordinates, moves only free interior nodes, checks all affected cell corners, restores the optimizer's returned point before validation, and then rechecks the whole section. An explicit finite-coordinate guard was added after review and independently exercised by injecting NaN into a free, non-periodic node. The direct section validator now rejects it, in addition to the volume hook's existing nonfinite-array check.

The final repair passed the complete 25-layer default generated through the browser and an independently repeated shroud-pinched volume:

| Quantity | Default channel | Shroud pinch |
| --- | ---: | ---: |
| Interspace / diffuser radial length | 31.855 / 63.710 mm | 30 / 60 mm |
| Pinch ratio | 1.0 | 0.6 |
| Reference quads / triangles | 8,414 / 10 | 8,472 / 6 |
| Volume hexahedra / prisms | 210,350 / 250 | 211,800 / 150 |
| Volume nodes | 224,536 | 226,018 |
| Minimum determinant Jacobian | $1.39698\times10^{-4}$ mm³ | $1.28060\times10^{-4}$ mm³ |
| Minimum signed inverse condition number | 0.014724 | 0.014724 |
| Maximum periodic error | $1.42\times10^{-13}$ mm | $1.42\times10^{-13}$ mm |
| Maximum skewness | 0.9817 | 0.9766 |
| Minimum orthogonality | 0.07874 | 0.10617 |
| Maximum edge aspect ratio | 178.64 | 178.64 |
| Volume-stage time | 15.95 s | 13.26 s |
| Complete API time | 23.94 s | Reference reused for this repeat |

These timings are individual verification runs, not a controlled performance comparison. The complete default browser update took 27.64 s, including job startup, polling and display. Its downloaded artifact ZIP is in `output/mesh_revision_full_browser_final/`; the independently repeated pinch is in `output/mesh_revision_pinch25/updated_margin_volume/`.

Both meshes retain the full recombined topology and inflation, and neither publishes negative-volume cells. They still contain a poor-quality tail, as the skewness and orthogonality extremes show. The quality viewer therefore remains relevant after the validity failure has been fixed; positive Jacobians alone are not a CFD-resolution or accuracy claim.

Earlier API runs with a 0.1 repair target passed, but a browser-submitted default generated different reference connectivity and rejected two hexahedra during volume validation; its valid 2D mesh remained available as intended. Geometry, mesh settings and the saved CAD definition were identical. Gmsh's free-core connectivity varied between runs; the default pipeline does not enable `Mesh.Reproducible`. Inspection located those cells within the first four span layers. Both neighboring sections had already been repaired, so a change between repair-on and repair-off sections was not the cause of those observed failures.

Raising the target to 0.2 and the early acceptance margin to 0.19 repaired that **same** reference topology without changing the 2D sampling, layer count, blade, inflation stack, or periodic boundaries. The full volume then passed: minimum determinant Jacobian $1.71456\times10^{-4}$ mm³ and minimum signed inverse condition number 0.014724. Seven local repairs took 28–64 iterations each and 0.50 s in total; maximum added core-node motion was 0.86 mm measured in the reference chart, not physical XYZ coordinates, and maximum fixed-node motion was zero. This confirms that the weaker local margin was insufficient for that finite three-dimensional extrusion. It does not establish a universal margin guarantee for arbitrary designs.

The complete isolated browser workflow then passed ten checks with no browser or server errors: generation, tab preservation, coordinate switching, the four imported quality/slice/layer inspection modes, ZIP download, stale-result invalidation and return to the geometry plots. Its current reference also had different free-core connectivity and passed the final volume checks, as recorded in the table above. The run's screenshots and `validation.json` are in `output/mesh_revision_full_browser_final/`.

The final combined regression run finished with **79 passed and 1 skipped**, covering impeller meshing, the physical downstream domain, retained-reference jobs, job lifecycle, meshing views, shared mesh jobs and client transaction guards.
