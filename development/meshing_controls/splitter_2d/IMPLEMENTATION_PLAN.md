# Main blade and splitter meshing

This plan separates a reviewable midspan experiment from full 3D meshing and
web-app integration. The shared mesh implementation stays in `turbodash`.

## Phase 1 — Main blade and splitter in a 2D midspan passage

- [x] Reuse the authoritative 3D impeller and splitter geometry from a repository YAML example.
- [x] Express both midspan contours in the same $m'$-$\theta$ coordinate system.
- [x] Place periodic cuts between the two blade families and retain one main-blade pitch.
- [x] Extend the native 2D kernel to named wall contours and separate boundary patches.
- [x] Apply the same target size, first height and maximum growth inputs to both walls.
- [x] Include other walls and periodic images in the automatic inflation-clearance calculation.
- [x] Measure inflation coverage, first height, growth and inflation/core area ratios for each wall.
- [x] Provide one script that constructs the 3D geometry, generates three midspan meshes and builds the report.
- [x] Use one deterministic refinement rule targeting a factor of 1.4, with no per-level manual tuning.
- [x] Verify mesh validity, connected fluid topology, periodic conformity and achieved refinement.
- [x] Provide a standalone Three.js report with actual 3D geometry and actual 2D cell connectivity.
- [x] Visually verify the report and exercise its controls at normal and high display scales.
- [x] Run focused regression checks and record limitations and measured outcomes.

Review the report and effective refinement before advancing. A successful
midspan study demonstrates this example; it does not establish robustness for
all splitter geometries or CFD solution independence.

Completed outcome: 13,031 / 24,830 / 50,533 cells; effective refinement 1.3804
and 1.4266. Both walls have 100% reconstructed inflation coverage at all three
levels, and first-height error stays below 0.002%. All cell Jacobians are
positive. The largest remaining inflation/core area ratio is 2.831; review its
location and the conservative common-stack policy in the
[interactive report](../impeller_main_blade_splitter_midspan.html) before Phase 2.

Control/refinement tests, native 2D tests, geometry correspondence tests and
existing 3D/export regressions passed. Browser checks compare complete embedded
arrays with the native meshes and exercise real picking, zoom, per-wall
interface inspection, 3D rotation, offline operation, mobile layout and live
display-scale changes.

### Phase 1 transition-quality follow-up

- [x] Confirm that the previous meshes used the compact v3 controls and identify the missing spacing/profile coupling.
- [x] Derive wall spacing from the resolved last-layer height with a fixed dimensionless aspect target.
- [x] Preserve first height, maximum growth, normal extent and clearance constraints.
- [x] Regenerate all three levels through the same automatic refinement workflow.
- [x] Measure exit shape, adjacent core skewness, area jumps and validity at every level.
- [x] Compare the previous and improved policies in the standalone report.
- [x] Add a common blade-side camera preset for inspection across all three levels.
- [x] Recheck the updated report and retain the regression evidence.

The previous outer-layer aspect proxy stayed near 8.7 across refinement. The
coupled v4 policy holds its p95 near 2.05–2.09. Worst skewness improves from
0.88–0.90 to 0.60–0.67. All three levels pass the stated transition review
targets recorded in their numerical reports. More blade cells are needed to
resolve the available normal spacing; no new user control is required.

## Phase 2 — Full 3D mesh with splitters

- [x] Review the remaining 2D interface-area tail and decide whether local stack adaptation is needed before the volume study.
- [x] Sample hub, midspan, shroud and intermediate sections with stable wall identities.
- [x] Track each protected inflation node's wall family, CAD segment and material coordinate.
- [x] Prescribe motion for both blade walls and both inflation collars.
- [x] Reuse the native meridional correspondence and cached elastic solve for the remaining fluid core.
- [x] Preserve periodic node correspondence throughout the span.
- [x] Generalize volume boundary assembly, saved metadata and export to both wall patches.
- [x] Check physical wall spacing, volume-cell Jacobians, patch coverage and exported mesh consistency.
- [x] Compare six harmonic, elastic, graph-biharmonic and RBF residual algorithms on a common meridional baseline for the turbine and impeller/splitter cases.
- [x] Assess native 3D validity, skewness, orthogonality, neighbor expansion and serial setup/solve cost.
- [ ] Improve the hub and deformed free-core quality tails found by the coarse prototype.
- [ ] Run a three-level 3D study and review deformation and quality diagnostics.

The present 2D inflation is normal in the reference chart. True physical 3D
wall-normal spacing requires separate measurement in this phase.

The historical first group produced a [coarse 3D prototype report](../impeller_main_blade_splitter_volume.html)
and a [reproducible driver](../splitter_3d/run_prototype.py): 208,496 hexahedra,
eight distinct patches, positive volume Jacobians and audited native/CGNS
exports. Physical first-row heights vary along the walls and span. Independent
hub meshing misses the stricter 2D quality targets, and deformed end-span core
cells have a high skewness tail. These are explicit follow-up items, so the
three-level 3D study and app integration remain pending.

### Accepted deformation baseline

Meridional correspondence is now the baseline for the core, blade-body material
positions and periodic cuts. The [current two-case benchmark](../spanwise_benchmark/README.md)
compares harmonic, elastic, graph-biharmonic and RBF residual extensions on that
common baseline. Superseded conformal-deformation and optimizer trials were
removed. The 2D optimizer is developed in ScaMesh separately.

The benchmark holds the accepted 2D mesh fixed, measures actual 3D validity,
orthogonality, skewness and neighboring-volume ratios, and retains failures.
Broader refinement validation remains pending. The initial app integration is
now covered by the group below.

## Phase 3 — Efficient web-app mesher integration

- [x] Route the mesher tab through the same compact-control resolver and native multi-wall kernel.
- [x] Add splitter meshing using the existing authoritative geometry settings.
- [x] Keep long Gmsh jobs in workers with progress and reproducible artifacts.
- [x] Reuse saved mesh data between views; avoid regenerating geometry when only display controls change.
- [x] Expose the six maintained meridional deformation methods, with the recommended default and hover descriptions.
- [x] Combine named-wall cap treatment, meridional deformation and physical endwall redistribution.
- [x] Display both wall families, quality diagnostics and mesh/export status consistently.
- [ ] Test cancellation, saved jobs, configuration fingerprints, downloads and single-blade compatibility.
- [ ] Profile generation and browser rendering with and without splitters.

See the [integration record](../docs/impeller_app_integration.md) for the bounded
group completed here. Reference/volume cache separation and the full new
robustness matrix remain deferred as requested.

## Phase 4 — Broader robustness and engineering review

- [ ] Exercise splitter length, blade count, rake, thickness and narrow-gap variations.
- [ ] Extend refinement studies to additional valid geometries and document unsuccessful mesh attempts.
- [ ] Review remaining inflation/core jumps and first-height accuracy per wall.
- [ ] Establish application-specific CFD mesh-independence and physical near-wall requirements.

No new geometry-editing feasibility gates are part of these phases.
