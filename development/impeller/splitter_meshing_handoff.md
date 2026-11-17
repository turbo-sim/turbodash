# Integrate splitter meshing after the deformation study

Current status: the user has resumed integration of groups 1–4: one public
main/splitter pipeline, the current 2D policy, selectable meridional deformation
methods, physical endwall/cap treatment and app inspection. Broader worker/cache
performance changes and the full robustness/refinement matrix are deferred.
The historical instructions below remain the requirements for that work.
The [integration record](../meshing_controls/docs/impeller_app_integration.md)
lists the implemented group, representative evidence and remaining phases.

Use this as the implementation prompt when the user resumes splitter meshing integration. The user has explicitly deferred that integration until the concurrent mesh-deformation study finishes. Writing this handoff does not start the integration or authorize changing the other job's work.

## Objective

After the user confirms that the deformation work is finished and asks to proceed, integrate its accepted method into the native impeller meshing pipeline. Deliver one app workflow that generates a three-dimensional passage containing a main blade and its splitter, with physical hub/shroud inflation, rounded or cut-off trailing edges, saved inspection data and consistent exports. Preserve the existing single-main-blade workflow and responsive geometry editor.

## First actions when resuming

1. Read the current repository `AGENTS.md`, inspect Git status, recent commits and staged changes, and identify concurrent work before editing. Do not assume that the snapshot below still describes the checkout.
2. Read the latest deformation-study recommendation, numerical results, input signatures, verification and timing evidence. Follow artifact paths in its current manifest. Use meridional correspondence as the accepted baseline, and review the benchmark before choosing a residual extension. App integration remains a separate phase.
3. Reconcile the completed cut-off changes and documentation with the splitter work. Preserve uncommitted files and accepted study datasets. Do not overwrite another job's changes, use `git add .`, or discard files to obtain a clean checkout.
4. Establish an end-to-end single-main-blade baseline before modifying the pipeline. Record source revision, working-tree changes, geometry, controls, tool versions, mesh counts and stage timings.
5. If the user has resumed this integration, update the stale scope statements in `AGENTS.md` and the impeller README that say splitter app meshing is outside scope. Their earlier deferral must not become a second approval loop after explicit resumption.

## Starting evidence and code locations

Snapshot at preparation on 14 November 2026; recheck it before use:

| Item | Recorded state |
| --- | --- |
| Committed app meshing | `7b78fe1` includes physical hub/shroud inflation; `f5545d2` includes native controls and Three.js mesh views |
| Cut-off treatment | Implemented and tested, with illustrated documentation; still uncommitted when this prompt was written |
| Splitter meshing | Separate native 2D/3D prototype and adapter; not connected to the app's Generate mesh path |
| Combined endwall/splitter support | Not demonstrated end to end |
| Multi-wall cut-off treatment | Not implemented; `cutoff.configure` currently skips dictionary-valued wall collections |

The original coarse splitter volume has 208,496 hexahedra, separate wall patches, positive Jacobians and audited MSH/CGNS exports. Its worst volume skewness is approximately 0.979, with 305 cells above 0.9. The recorded harmonic-plus-shape-optimization experiment reduced that tail to one cell, with maximum skewness approximately 0.906, but took approximately 120 seconds. These are historical comparison results for one geometry, not acceptance thresholds or an instruction to promote that method. The other job may supersede them.

Read these entry points:

- [Deformation study](../meshing_controls/spanwise_benchmark/README.md), its current findings, report manifest and referenced results.
- [Splitter implementation plan](../meshing_controls/splitter_2d/IMPLEMENTATION_PLAN.md) and [3D prototype](../meshing_controls/splitter_3d/README.md), including `run_prototype.py` and saved validation.
- [Splitter geometry adapter](../../turbodash/geometry/impeller/splitter_meshing.py): `build_wall_passage`, `SplitterMeshDesign` and inflation-collar correspondence.
- [Impeller meshing API](../../turbodash/geometry/impeller/meshing.py): `build_design`, `generate_mesh`, saved-design loading and configuration resolution.
- [Native 3D kernel](../../turbodash/meshing/kernel/meshing/mesh_3d.py): `generate_section`, `reference_mesh`, `CoreDeformation` and `volume_mesh`.
- [Cut-off treatment](../../turbodash/meshing/kernel/meshing/cutoff.py), [physical spanwise solver](../../turbodash/meshing/spanwise.py) and [shared mesh controls](../../turbodash/meshing/controls.py).
- [App meshing controller](../../turbodash/apps/app_impeller/meshing.py), [mesh views](../../turbodash/apps/app_impeller/meshing_view.py), [saved-mesh scenes](../../turbodash/apps/app_impeller/mesh_scenes.py) and [worker jobs](../../turbodash/apps/shared/mesh_jobs.py).
- Current [mesh controls](docs/meshing.md), [endwall equations](docs/endwall_inflation.md) and [illustrated cut-off note](docs/cutoff_trailing_edge_meshing.md).

## Rules to preserve

- Python owns geometry evaluation, mesh generation, deformation, redistribution and diagnostics. Three.js renders saved arrays; do not introduce browser geometry or meshing calculations, Plotly views, per-cell browser objects or a second meshing implementation.
- Geometry editing stays unrestricted. Folded, overlapping and poor shapes remain editable and visible. Numerical mesh validation and optimizer candidate selection may diagnose a failed mesh; they must not become geometry-input rejection gates. A failed volume stage must leave its usable reference mesh available.
- Preserve the authoritative splitter construction: one splitter halfway between each main-blade pair, with length measured against local physical meridional blade length and inherited downstream camber/thickness. Use existing geometry controls, without a second splitter-length or enable control in the meshing pane.
- One passage has the full main-blade pitch. If there are $N$ main blades, its periodic rotation is $2\pi/N$, even with $N$ additional splitters. Apply splitter phase exactly once and preserve its correct streamwise origin in the shared chart.
- Native mesh coordinates and MSH files use millimetres; geometry source values and CGNS coordinates use their documented metre conventions. Audit conversions explicitly.
- Distinguish blade-normal inflation in the conformal chart from physical hub/shroud first-layer heights. The former does not impose constant physical 3D blade-normal spacing. Do not claim that it does.
- Keep descriptive control names, compact actions, readable black sans-serif labels and the current interaction style. No small grey instructional captions or new feasibility warnings around the plots.

## Implementation sequence

### 1 Promote the accepted deformation method

Identify the exact implementation and settings selected by the completed study. Establish whether its objective is evaluated in the conformal chart, physical sections or actual volume cells. Measure final physical volume quality independently.

Reuse the existing kernel interfaces and protect the wall/collar/periodic constraints required by the accepted method. Prepare geometry once per design and cache correspondence and sparse factors only while their dependencies remain unchanged. Do not reuse factors after changing coordinates or weights if that invalidates the operator.

Retain measured timing and quality comparisons against the previous harmonic baseline. If the accepted method needs a material quality/runtime tradeoff, a new topology or a substantially more involved optimizer, prepare the concrete evidence and consult the user before expanding that scope. Continue independent integration preparation meanwhile.

### 2 Unify main and splitter geometry through the public API

Route the existing public `generate_mesh` workflow through the appropriate design implementation according to the authoritative construction settings. Inspect `reference_mesh` explicitly: the current public path does not pass the prototype's named `wall_blades` collection into `generate_section`.

Use one periodic fluid region with two distinct named walls. Preserve `main_blade` and `splitter` identity through reference generation, deformation, saved metadata, loading, quality reports, physical volume assembly and exports. Preserve the established `blade` boundary contract for the single-main-blade case where existing consumers require it.

Do not duplicate the prototype as a separate app-only pipeline. Reuse and consolidate its stable geometry and collar correspondence. Loading a saved splitter mesh must reconstruct both families and their mapping without silently reverting to a single blade.

### 3 Combine endwall inflation and trailing-edge treatments

Run the accepted deformation with both blade walls and their prescribed collars, then use the existing physical endwall redistribution with local span coordinates and conforming topology. Retain linked and independent hub/shroud first heights, growth limits, automatic matching and advanced extent modes. Recheck actual volume quality after redistribution, since a valid pre-redistribution sweep does not establish the final result.

Generalize cap identification and sizing to each named wall's actual CAD entities. Remove the multi-wall skip only after providing that support. Combine local sizing fields so that processing one cap does not replace the other cap's refinement, and preserve all relevant corner-fan specifications. Do not assume a global cap tag of two or infer cap identity from a plot axis.

For the cut-off coordinate transition, protect both blade boundaries, the entire first cell ring of every boundary and periodic coordinates. Coordinate overlapping transition neighborhoods consistently. Preserve connectivity, retain the original coordinates when no candidate improves the chosen score, and record per-wall cap resolution, fan attempts and quality measurements.

Preserve the existing rounded trailing-edge CAD and curvature treatment. The cut-off resolution control remains a local cap-count control; default eight and zero disables it. Use the existing shared control unless evidence demonstrates a need for another user-facing parameter.

### 4 Connect the app and saved views

Keep Gmsh in the existing worker process with progress, cancellation and reproducible job artifacts. Ensure the mesh contains the enabled splitter instead of only displaying splitter geometry over a main-blade mesh.

Include splitter enable/length, relevant geometry, mesh options and deformation policy in cache identity or its source-version invalidation mechanism. Test repeated same-input generation and loading saved results. An old reference packet must not replace the current job or the completed physical spanwise grid.

Display both blade metals, actual saved triangle/quad edges and all named patches in the existing views and exports. Cache unchanged artifacts and retain cameras. Viewing controls must not regenerate geometry or meshes, and progress polls must not resend unchanged topology. Geometry drags still preview only the edited plot in Python, with other geometry rebuilt after release.

### 5 Validate the combined workflow

Use a focused automated matrix, extending existing tests rather than creating parallel review scripts:

| Dimension | Required coverage |
| --- | --- |
| Blade families | Main blade alone; main blade plus splitter |
| Trailing-edge finish | Modified NACA rounded and cut-off |
| Endwalls | Linked settings and deliberately different hub/shroud first heights |
| Resolution | Coarse smoke case and three reference refinement levels for the accepted splitter example |
| Variations | Short/default/long splitter, representative rake/section changes and blade count |
| Advanced settings | Cap resolution zero/four/eight/twelve; no blade inflation; existing endwall extent modes |

For supported fixtures, verify both wall correspondences, protected collars, positive final mesh Jacobians, periodic topology/coordinates, achieved endwall spacing/growth, correct patch coverage and native/CGNS reload. Report physical first-height definitions and actual errors, rather than substituting a span-fraction stretch or loosening tolerances to hide a discrepancy. Keep mesh validity distinct from engineering quality and CFD convergence.

Exercise the browser with a real splitter mesh: generation, cancellation, repeated jobs, geometry/mesh invalidation, stale packets, partial volume failure, inspection, downloads, coordinate changes and mobile/high-display-scale layout. Inspect the actual plots visually.

Relevant maintained tests include `test_impeller_splitter_meshing.py`, `test_splitter_mesh_controls.py`, `test_splitter_mesh_kernel.py`, `test_splitter_span_deformation.py`, `test_splitter_volume_kernel.py`, `test_cutoff_meshing.py`, the existing impeller/endwall mesh tests, and `browser_impeller_mesh.py` / `browser_impeller_workbench.py`. Read their current fixtures and dependencies first; some reference the retained study data.

### 6 Measure responsiveness and cost

Benchmark the same geometries, controls and hardware before and after integration, with and without splitters and with both trailing-edge finishes. Separate reference generation, geometry preparation, deformation, endwall redistribution, volume validation/export, transport and browser rendering. Record cell counts so increased resolution is not mistaken for a software regression.

Measure initial and cached geometry updates, Python drag previews, 3D refresh and saved-mesh pan/zoom separately. These interactions must not acquire mesh-generation or optimizer work. Use a few repeated serial runs after warm-up, retain raw measurements and report medians/ranges; do not estimate a meaningful 95th percentile from three samples.

Use the previous single-main-blade workflow as the immediate regression baseline. Historical geometry-API and GUI timings near 50 ms and 500 ms refer to different operations from a full Gmsh mesh and must not be presented as mesh-generation targets.

### 7 Document and finish

Update current implementation notes in `docs/`, with actual Python-generated mesh SVGs, numerical inputs and a reproducible generator. Keep this developer handoff separate from the authoritative engineering notes. State the accepted method, equations, units, endwall/collar interactions, measured cost and remaining limitations. Link new notes from the documentation index and app.

Remove superseded production branches and disposable integration scaffolding after verification. Retain accepted numerical evidence and reproducibility inputs; do not delete another job's reports or experiments during cleanup.

Prepare coherent changes for review. If the user authorizes commits, separate the completed cut-off work, accepted deformation promotion and splitter app integration where practical. Stage explicit task-owned paths and use descriptive messages. Keep commits local; push only after new explicit user authorization.

## Completion criteria and final report

The integration is complete when the ordinary app Generate mesh action produces and reloads a real main-plus-splitter volume with the accepted deformation, both trailing-edge finishes and physical endwall controls; preserves single-main-blade behavior; passes the numerical/browser checks; and has documented quality and timing evidence. A standalone prototype, positive Jacobians alone or a geometry display containing splitters is insufficient.

Report what is implemented, what is committed, the exact cases tested, quality/timing comparisons, remaining failures and the app link. Distinguish measured geometry/mesh support from unestablished CFD solution independence. Update this handoff's status so a later session does not repeat completed work.
