# Impeller CFD-readiness validation

The standalone [HTML report](../impeller_cfd_readiness_validation.html) contains six interactive Three.js mesh views, full-volume and regional quality tables, physical wall-spacing measurements, export/reload results and stage timings. It embeds the real vertices/connectivity and libraries; it needs no server or adjacent files.

## Completed scope

- [x] Three levels per geometry, with target spacings reduced by $1.4$ per level.
- [x] Main-only: 20 full blades. Splitter case: 10 main blades plus 10 splitters, preserving 20 exits.
- [x] Default rounded Modified NACA, default splitter length 0.7, controlled/potential-assisted 2D generation, consistent normalized-meridional correspondence and thin-plate RBF residual deformation.
- [x] Whole-volume and first/middle/last-slab skewness, orthogonality, edge aspect ratio and actual neighboring-volume expansion, including periodic/spanwise neighbors.
- [x] Positive sampled native Jacobians and signed inverse condition; named boundary coverage and periodic conformity.
- [x] Measured physical endwall first heights and physical blade first-row projection.
- [x] Native MSH reload and CGNS/ADF coordinates, connectivity, units and boundary-tree audits.
- [x] Stage timings and cProfile records; interrupted audit repeated after the user-authorized pause.
- [x] Production reference-cache dependency separation, complete artifact hashes, expiration and independent copies.
- [x] Controlled cold/warm check using the exact same reference; actual app subprocess cache hit and identical arrays.
- [x] Standalone report checked on desktop/mobile, all six canvases nonblank, section/color/worst-cell/zoom interaction, no external requests.

## Main findings

All six volumes pass validity and format audits. Counts range from 192,180 to 1,292,914 cells. Worst face skewness is 0.9113 and minimum native orthogonality is 0.2520. Neighbor-volume-ratio p95 ranges from 1.49 to 1.92, but isolated maxima reach 13.77. All cells above ratio five belong to reconstructed inflation topology near the rounded trailing edges, within approximately the final 3% of each wall's reference-chart streamwise extent. The ordinary inflation/core interface has much smaller area jumps. Tangential sizing and rounded-cap fan grading are the next targeted 2D improvements.

The physical blade first-row height varies from approximately $0.46$ to $1.61$ times the chart input. Endwall first heights match their physical targets to numerical precision. The geometric controls therefore do not yet provide a uniform physical blade-normal height or a solver-specific $y^+$ target.

Requested size refinement is exactly 1.4. Achieved count-based ratios differ because curvature, derived stack growth, recombination and integer span counts alter the resulting resolution. All six cases selected Gmsh algorithm eight. A solution-convergence study must use the achieved ratios; no CFD solution, GCI or mesh-independence result is claimed.

The final exact-reference pair takes 29.05 s cold and 19.99 s warm, a 31.2% wall-time reduction in one controlled pair. Full reference, volume and span-grid arrays match exactly. A separate real app worker produces the same arrays from its own shared cache. Timings include profiling overhead and come from a shared workstation, so they are not statistical performance guarantees.

This is credible preparation for supervised solver trials on the tested geometry. It is not general industrial qualification: local inflation size jumps, physical blade-normal spacing, target-solver import/convergence, operating-point wall resolution, tip clearance and broader geometry coverage remain.

The recorded benchmark audited CGNS export/reload through the kernel's Python export API. Subsequent app integration now includes `impeller.cgns` automatically in **Download CGNS mesh ZIP**, using the same exporter. The recorded timings and source inventories describe the benchmark before this download integration; generation/cache timings exclude the additional export stage. See the [current app documentation](../../impeller/docs/meshing.md#cgns-download).

## Reproduce

The recorded artifacts are in the ignored `build/impeller_cfd_validation/` directory. `result.json`, `validation_audit.json`, `generation.prof`, native MSH/CGNS, NPZ arrays, inputs and source inventories are retained for each case.

Generate a fresh family in a new output directory:

```powershell
.venv/Scripts/python.exe development/meshing_controls/industrial_validation/run_validation.py --output build/impeller_cfd_validation_repeat
.venv/Scripts/python.exe development/meshing_controls/industrial_validation/build_report.py --input build/impeller_cfd_validation_repeat --report development/meshing_controls/impeller_cfd_readiness_repeat.html
```

The runner records completed cases and refuses to reuse their timings after the input/backend source identity changes. It can audit a completed native volume without remeshing using `--worker --audit-only`. Reference-cache v2 adds the actual ScaMesh development/production source hashes and Gmsh/NumPy/SciPy versions. The earlier matrix used v1; numerical source-key replay verifies its TurboDash policy, and external source timestamps predate those runs. The final paired cache run uses v2.

Rebuild and inspect the current report:

```powershell
.venv/Scripts/python.exe development/meshing_controls/industrial_validation/build_report.py
.venv/Scripts/python.exe development/meshing_controls/industrial_validation/verify_report.py
.venv/Scripts/python.exe development/meshing_controls/industrial_validation/verify_worker_cache.py
```

No ScaMesh source or tests were modified. The web app remains shut down; these checks use isolated subprocesses and the local HTML file.
