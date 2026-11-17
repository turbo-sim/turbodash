# Impeller app integration: accepted meshing pipeline

The user authorized groups 1–4 together: one main/splitter workflow, the current
2D mesher, selectable meridional deformation, physical endwall/cap treatment
and saved-mesh inspection. Broader worker/cache performance work and the full
robustness/refinement matrix remain a separate phase.

## Implemented group

- [x] Route the public impeller mesher through shared named-wall geometry and
  collar correspondence; retain `blade` for the single-wall contract and
  `blade`/`splitter` for the two-wall passage, as requested.
- [x] Use the existing compact controls and controlled/potential-assisted 2D
  policy, considering both wall profiles when deriving automatic controls.
- [x] Maintain the six residual algorithms in
  [deformation.py](../../../turbodash/meshing/deformation.py). The benchmark
  imports that same implementation.
- [x] Use normalized physical meridional correspondence for every method, with
  global thin-plate RBF as the recommended app default after the additional
  rounded-edge integration check. Sparse elasticity remains available.
- [x] Expose method selection, default recommendation and per-method hover
  descriptions in the app. Include the selected method in job identity and
  saved diagnostics; preserve a failed method as a failure without substitution.
- [x] Combine actual cut-off cap size fields and fan specifications for both
  walls. Preserve all boundary/first-ring nodes and retain earlier cap
  neighborhoods while processing overlapping coordinate transitions.
- [x] Apply existing physical endwall redistribution after the spanwise
  deformation and validate the resulting volume.
- [x] Preserve named walls through saved reference data, reload, native volume
  assembly and boundary datasets. Preserve the existing native exports.
- [x] Display both blade fills in the 2D reference and both named walls in 3D,
  including display controls and blade-only presets.
- [x] Save actual neighboring-volume ratios across shared and periodic faces,
  including spanwise neighbors, and expose them in the volume inspector.
- [x] Preserve existing single-wall display controls and earlier saved-mesh
  inspection fields. A larger explicit impeller display budget allows the
  complete splitter boundary dataset without sampling its cells.

The existing worker, cancellation, progress and artifact infrastructure is
reused. Its architecture has not been redesigned in this group. The 2D ScaMesh
backend remains a separately installed development package; no ScaMesh source
or tests were changed.

## Evidence from representative runs

A source/working-tree snapshot and an end-to-end single-blade baseline were
recorded before the numerical changes. The same coarse public-API settings were
then exercised with the new method for the single blade and blade plus splitter:
target core size 30 mm, reference first height 0.24 mm, 201 boundary samples,
physical hub/shroud first heights 0.2 mm and minimum 12 spanwise cell layers.
The physical endwall resolver selected 45 layers.
These first three records used the original elastic candidate. A later
rounded-edge regression prompted the default change described below.

| Run | Volume cells | Minimum determinant | Minimum signed inverse condition | Maximum skewness |
|---|---:|---:|---:|---:|
| Earlier single-blade baseline | 564,960 | $9.345\times10^{-5}$ | 0.01099 | 0.9642 |
| Integrated single blade | 529,830 | $1.053\times10^{-4}$ | 0.00987 | 0.8913 |
| Integrated main blade + splitter | 1,210,680 | $1.056\times10^{-4}$ | 0.00987 | 0.8789 |

The new single-wall adapter also consolidates passage preparation, so this is
an integration comparison, not an isolated attribution of quality improvement
to the deformation algorithm. Timings were collected during shared-workstation
checks and are not used to claim a speedup. Positive determinants do not
establish CFD mesh independence or uniformly good engineering quality.

The integrated neighboring-volume maxima are approximately 11.62 for the
single-blade run and 6.09 for the splitter run. These are visible diagnostics,
not hidden by mesh validity. The original frozen two-case benchmark remains
the controlled comparison of residual methods.

The focused browser check starts a private app/worker session with splitters
enabled and deliberately different physical first heights: 0.8 mm at the hub
and 1.0 mm at the shroud. It verifies both cap treatments, completed volume,
actual wall actors, saved-layer/volume-ratio inspection, method invalidation,
hover descriptions and mobile layout. A presentation-only rerun can reuse that
same generated job.

```powershell
.venv/Scripts/python.exe tests/browser_impeller_deformation.py
.venv/Scripts/python.exe tests/browser_impeller_deformation.py --reuse-job
```

Numerical records, source snapshots, browser JSON and screenshots are under the
ignored `build/impeller_meshing_integration/` directory. The focused numerical
contracts are in
[test_impeller_deformation_library.py](../../../tests/test_impeller_deformation_library.py).
Existing mesh controls, endwall, cap, named-wall and display regressions are
also exercised. This check is bounded integration evidence, not the deferred
full matrix.

## Default chosen after the rounded-edge integration check

The existing rounded-edge Denton example passed reference generation but
inverted a small number of free-core section cells with the original elastic
candidate. Increasing its stiffness did not resolve the defect. On the same
saved reference, thin-plate and Wendland RBF passed all 17 sampled sections;
thin-plate RBF also passed the complete public 3D workflow with physical
endwall redistribution. No mesh repair or change to the reference inputs was
introduced to make that case pass.

The app therefore recommends **global thin-plate RBF**, with explicit hover
text about its higher dense setup/memory cost. Users can still select either
elastic variant, harmonic, graph biharmonic or compact RBF. Their choice is
honored exactly, with no automatic method substitution. The original two-case
benchmark remains the historical comparison; the additional integration case
changed the app default, rather than its numerical records.

New public jobs use the physical names **`blade`** and **`splitter`** in the
reference, volume, saved views and native exports. Older research artifacts can
retain their historical `main_blade` name. The public reference loader accepts
that earlier alias without changing coordinates or connectivity. A pipeline
revision in job identity prevents earlier pipeline results being presented as
fresh outputs of the new configuration.

## Next phase: performance and broader validation

The [CFD-readiness study](../industrial_validation/README.md) completes the initial rounded-edge three-level main/splitter matrix, volume/spacing/export audit, stage profiling and 2D-reference reuse. The [standalone HTML report](../impeller_cfd_readiness_validation.html) provides measured findings and interactive saved mesh geometry. Broader variants and solver qualification remain open.

- [x] Profile the real job by stage: 2D generation/optimization, correspondence,
  residual setup/solves, endwall redistribution, quality, serialization and rendering.
- [x] Separate reference and volume cache dependencies so changing only the
  deformation method can reuse the good 2D mesh. Invalidate geometry, method
  factors and backend-policy versions correctly.
- [ ] Review dense RBF memory/setup costs and large-mesh inspection payloads;
  optimize against measured bottlenecks.
- [ ] Exercise cancellation, expired/saved jobs, downloads and regeneration
  across the full new combination of settings.
- [x] Run three refinement levels with factor 1.4 and a documented coupled
  refinement policy; report achieved resolution ratios and quality tails.
- [ ] Cover rounded/cut-off edges, NACA/Denton thickness, short/default/long
  splitters, blade-count/rake variations and linked/independent endwalls.
- [ ] Review remaining blade-layer/core and endwall/core expansion outliers,
  and audit native/CGNS exports across that matrix.

The [meridional note](meridional_mesh_deformation.md) and
[algorithm note](mesh_deformation_algorithms.md) explain the numerical choices
and their remaining constraints.
