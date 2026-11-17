# Main blade and splitter: midspan study

[Review the interactive report](../impeller_main_blade_splitter_midspan.html)
and the [phased implementation checklist](IMPLEMENTATION_PLAN.md).

## Run the complete experiment

From the repository root:

```powershell
.venv\Scripts\python.exe development/meshing_controls/splitter_2d/run_study.py
```

This single entry point constructs the authoritative full-span 3D main blade
and splitter, exports both surfaces, meshes their common midspan passage at
three resolutions, measures quality and creates a standalone Three.js report.
The report embeds actual surface triangles and actual 2D polygon connectivity;
it can be copied and opened without adjacent files or a network connection.

To update only the report from saved numerical meshes:

```powershell
.venv\Scripts\python.exe development/meshing_controls/splitter_2d/run_study.py --report-only
```

The default source is the impeller YAML retained in the preceding three-geometry
study. The script enables a splitter with 70% of the main section's physical
meridional length. The existing geometry implementation supplies its inherited
camber, thickness and half-pitch offset; the script does not approximate it by
shortening a main-blade polygon.

## Controls and refinement

The coarse target size defaults to the reference conformal chord divided by 8;
the first height defaults to that chord divided by 1000, with maximum growth
1.2. `--target-size`, `--first-height` and `--growth-ratio` override those inputs.
Lengths are reference-chart millimetres. The common inflation extent is derived
from both contours, their neighbouring periodic images and the passage cuts.
After resolving the normal layers, the automatic wall spacing is capped at
twice the last-layer height. This dimensionless policy prevents a shortened
stack from handing very long edges to the isotropic core. It preserves first
height, normal extent and maximum growth, and introduces no additional CLI input.

The sequence scales target size and first height together, keeping the maximum
growth ratio fixed. Discrete layer counts and curvature resolution make total
cell count grow nonuniformly. A bounded automatic count-feedback search targets
an effective refinement $r=\sqrt{N_{k+1}/N_k}=1.4$, with a 3% tolerance and at
most five attempts per refined level. No per-level settings are tuned by hand.
The manifest records all attempts; only the accepted mesh artifacts are kept.

The retained example produced:

| Mesh | Cells | Effective refinement | Minimum scaled Jacobian |
| --- | ---: | ---: | ---: |
| Coarse | 13,031 | — | 0.3230 |
| Medium | 24,830 | 1.3804 | 0.3200 |
| Fine | 50,533 | 1.4266 | 0.2054 |

All three have one connected two-hole fluid region, correct periodic pairs and
100% reconstructed inflation coverage on both walls. The maximum first-height
error is below 0.002%. The largest symmetric inflation/core area ratio is 2.831;
the per-wall 95th percentiles range from 1.57 to 1.75. Maximum skewness is
0.602 / 0.611 / 0.665. Measured exit-shape proxies at the 95th percentile are
2.05 / 2.07 / 2.09, compared with approximately 8.7 in the previous policy.

All three levels pass the recorded study review targets: minimum scaled
Jacobian at least 0.2, maximum skewness at most 0.75, exit-shape p95 at most 2.5
and each wall's interface-area p95 at most 2. These are explicit review targets
for this example, not universal CFD quality guarantees. The report compares the
previous and improved policies, including the additional cell count. The compact
historical measurements are retained in `baseline_transition_metrics.json`;
the previous mesh arrays remain outside the development deliverables.

## Implementation and artifacts

- `turbodash/geometry/impeller/splitter_meshing.py` prepares named contours in a
  common chart and positions the cuts without changing the blade geometry.
- `turbodash/meshing/controls.py` resolves the shared compact controls and the
  automatic refinement proposal.
- `turbodash/meshing/kernel/meshing/` owns Gmsh CAD, inflation, core sizing,
  recombination, periodicity, extraction and per-wall quality reporting.
- `data/geometry/` contains both 3D blade surfaces as STL in millimetres and
  compressed numerical surface arrays.
- `data/level_0/`, `level_1/` and `level_2/` contain the accepted native Gmsh mesh,
  compressed section/cell arrays and numerical report.
- `data/source_case.yaml` records the effective configuration;
  `data/manifest.json` records controls, refinement attempts and checks.

The native `.msh` patches distinguish `main_blade` and `splitter`. This phase
does not enable splitter CGNS/volume export or alter the app mesher.

The browser regression is reproducible with
`.venv\Scripts\python.exe tests/browser_splitter_mesh_report.py`. It checks the
standalone file against the saved native arrays and exercises rendering and
interaction in local Edge. Its temporary screenshots and measurements go to
the ignored `build/splitter_report_qa/` directory.

## Interpretation

Checks cover positive scaled Jacobians, one connected fluid region, the
two-hole Euler characteristic, translated periodic node pairs, inflation
coverage and first-height accuracy. Inflation membership is reconstructed from
quad columns; fan and merged regions can remain ambiguous.

The stack allowance is conservative and global. The controls improve grading
but do not impose an exact adjacent-cell area-ratio bound. Use each mesh's wall
selector and Worst interface action to inspect its remaining tail. Full 3D
deformation must separately check physical wall-normal spacing and volume-cell
quality. CFD solution independence is a later engineering study.
