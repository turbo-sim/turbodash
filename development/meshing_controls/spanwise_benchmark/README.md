# Spanwise deformation benchmark on the meridional baseline

[Open the standalone HTML report](../spanwise_deformation_benchmark.html).
It contains two separate geometry sections, six actual-mesh comparison windows
per geometry and rotatable 3D mesh context views. All geometry, fields, scripts
and Three.js are embedded; no server or companion files are required.

The generated HTML is kept locally because its embedded meshes exceed GitHub's
regular per-file upload limit. Follow the reproduction commands below to build
it after cloning. Frozen reference inputs, source and measured findings are
included in the repository. Result meshes and generated native exports are
written locally by the study scripts.

## Scope

The 2D mesher is held fixed. Normalized physical meridional correspondence is
used for the core, main/splitter body material positions and periodic cuts.
Every deformation algorithm receives exactly the same background, full collar
and passage-cut targets. The reference graph, midspan coordinates and normal
inflation inputs remain unchanged. No iterative quality optimization,
inversion repair, remeshing or per-case parameter tuning is performed.

All residual equations use the reference 2D graph and reuse one cached operator
across span stations. The final quality statistics come from the assembled
physical 3D cells, including neighbors across span stations and periodic cuts.

The accepted baseline is reusable native code in
[meridional.py](../../../turbodash/meshing/meridional.py), with sparse vector
elasticity in [residual_elasticity.py](../../../turbodash/meshing/residual_elasticity.py).
`ElasticMeridionalDeformation` reproduces the benchmark's elasticity candidate.
The retained splitter 3D prototype driver calls this entry point. The public
app now imports the same maintained [method library](../../../turbodash/meshing/deformation.py).
An additional rounded-edge integration case favored global thin-plate RBF for
the app default; the original two-case numerical records below are unchanged.
See the [integration record](../docs/impeller_app_integration.md).

## Two stress cases

| Case | Geometry | Frozen 2D cells | 17-station volume cells |
|---|---|---:|---:|
| Synthetic steam turbine | Chord 60→120 mm; radius 250→550 mm; 15 mm axial sweep; metal angles −65°/+65° at hub to −10°/+70° at tip | 21,109 | 337,744 |
| Centrifugal impeller + splitter | Existing accepted example; one 70%-meridional-length splitter per main-blade pitch | 21,157 | 338,512 |

The turbine's impulse-like/reaction-like labels describe its geometry. No
aerodynamic reaction coefficient or operating-point flow solution is inferred.
Both cases use 17 identical nonuniform span fractions with tanh stretch 1.5.
Physical endwall-control functionality is retained, but not tuned in this test.

## Six algorithms

- Positive mean-value harmonic residual extension.
- P1 plane-strain elasticity, Poisson ratio 0.45, smooth collar stiffening
  with radius 0.5 pitch and maximum stiffness contrast 4:1.
- The same elasticity with uniform stiffness.
- Minimum squared row-normalized graph-Laplacian residual. This is a graph
  biharmonic analogue, not a continuum finite-element biharmonic solver.
- Global thin-plate RBF with affine polynomial tail.
- Compact Wendland C2 RBF with support radius three passage pitches and the
  same affine tail. Both RBFs currently use dense LU and cached dense evaluation.

RBF controls include every fixed/free collar interface and outer boundary;
interior prescribed collar nodes are imposed exactly without entering a dense
system unnecessarily. The compact support and stiffness parameters are fixed
dimensionless choices shared by both geometries, not an exhaustive search.

## Main findings

No single tested algorithm dominates both cases. Graph biharmonic performs
well on the turbine, but creates an inverted impeller cell. Collar-stiffened
elasticity is the most balanced general baseline here. Harmonic is inexpensive
but leaves a much larger volume jump on the impeller. Global thin-plate RBF is
a useful turbine alternative; neither tested RBF improves the impeller over
elasticity enough to offset its setup cost.

All extreme metrics are retained. The prescribed regions impose volume-ratio
floors of **5.256** for the turbine and **3.338** for the impeller. Their maximum
edge aspect ratios are also fixed across methods. These source/constraint
limits cannot be repaired by moving only free core nodes. See
[input_limits.json](input_limits.json). Validity is not a claim that every cell
meets a CFD solver's preferred quality threshold.

## Timing and quality definitions

Canonical timings are five serial repetitions on the shared workstation, each
with a fresh operator/factorization and all 17 residual solves. Setup and solve
are recorded separately, with minimum/median/maximum total time. Geometry
loading, common meridional-target preparation, XYZ embedding, Gmsh quality
analysis and I/O are outside the algorithm timer and retained separately.
Repeated coordinates agree within $10^{-9}$ mm. `runtime.json` records the
environment and the two-thread numerical-library setting.

Quality includes Gmsh minimum determinant/signed inverse condition, actual
3D face skewness, native face-normal/vertex-mean orthogonality, edge aspect
ratios and real shared/periodic/span neighboring-volume ratios. Native
Hex8/Prism6 fields are explicitly converted into the reference cell order.
Invalid volumes remain in the report, marked as invalid. The sign of a volume
takes precedence over absolute-volume ratios used for diagnostic display.

Two stress cases at one in-plane resolution establish comparative evidence,
not universal robustness, CFD mesh independence or a guaranteed physical
3D wall-normal first spacing.

## Reproduce

From the TurboDash repository root:

```powershell
.venv/Scripts/python.exe development/meshing_controls/spanwise_benchmark/run_benchmark.py
.venv/Scripts/python.exe development/meshing_controls/spanwise_benchmark/retime.py
.venv/Scripts/python.exe -m pytest -p no:cacheprovider development/meshing_controls/spanwise_benchmark/test_benchmark.py
.venv/Scripts/python.exe development/meshing_controls/spanwise_benchmark/report.py
.venv/Scripts/python.exe development/meshing_controls/spanwise_benchmark/browser_check.py
```

Existing results are retained rather than silently overwritten. Remove the
specific result folder intentionally before recomputing it. `cases.py` can
regenerate the turbine's 2D seed using the current mesher, but seed generation
is outside the benchmark and its timings. Normal benchmark runs load frozen
inputs and do not invoke the ScaMesh optimizer.

## Directory contents

- `inputs/`: accepted frozen section arrays, controls, geometry and prepared
  common targets. The analytic turbine definition is in `cases.py`.
- `results/<case>/<method>/`: actual XY/XYZ meshes, native volume fields,
  timings, method settings and quality reports.
- `methods.py`, `metrics.py`, `run_benchmark.py`, `retime.py`: current benchmark.
- `report.py`, `packing.py`, `assets/`, `browser_check.py`: standalone report
  generation and visual/numerical verification.
- `test_benchmark.py`: small current numerical contracts; old algorithm-screen
  tests were removed with the superseded studies.
- `cleanup_manifest.json`: removed historical study paths and sizes.

## Verification

The focused benchmark contracts, unchanged splitter-deformation regressions
and impeller-documentation checks pass: **33 tests**. The standalone report was
opened from a directory containing only that HTML file, with HTTP requests
blocked, at desktop, high-DPI and mobile sizes. Verification compares embedded
arrays and GPU geometry with saved native coordinates, connectivity and volume
fields; exercises span controls, coloring, real-cell picking, zoom and 3D orbit;
and checks layout and JavaScript errors. Screenshots were also visually reviewed.
Evidence and the exact report hash are in `browser_verification.json`.

`source_manifest.json` records input, result and implementation hashes.
`validation_summary.json` records the numerical and browser verification scope.

The ScaMesh project was not changed. Historical ScaMesh experiment scripts that
referenced deleted TurboDash study paths are superseded by this independent
benchmark; their standalone reports remain readable.
