# Impeller geometry and app performance audit

Measured on 14 November 2026. The reference is commit `a6ae504`; the feature checkpoint before performance fixes is `4ecb1f9`. The measured final implementation restores the default API performance and removes the substantial rounded-edge preparation regression. No repeatable default GUI slowdown remains in the reversed-order confirmation.

## Scope and method

All versions use the same saved [physical inputs](records/common_default_config.json): four-point cubic meridional walls, the turning-location/concentration angle law, 20 main blades, and optional one-per-pitch splitters with length fraction 0.65. Requested sampling is 161 streamwise points, 17 spanwise sections and 2001 integration points. The API matrix covers Modified NACA with cut-off and rounded finishes, and Modified Denton, each with splitters off and on.

API measurements use separate resident Python interpreters for the two checkouts, verify the imported source path, and alternate old/new calls within each sample. Imports, setup, cache clearing and profiler runs are excluded from timing samples. Each row retains nine observations after two warmups. Unique edits and explicit completed-result-cache clearing ensure that geometry-rebuild timings evaluate new geometry. Cold means an empty meridional preparation cache, with dependencies already imported.

GUI measurements use fresh local app servers and isolated headless Microsoft Edge contexts with software graphics. Actual numeric edits commit on blur; the 3D pane is in view. Completion requires the accepted revision, updated 2D draws, the matching 3D fingerprint and renderer draw, followed by two animation frames. This is a presentation proxy rather than a GPU-finish measurement. Five edits are retained per default case after a warmup. The rounded sensitivity retains three angle edits. API, browser and test batches run sequentially, without concurrent benchmark/test jobs. Background OS activity and CPU power management are not controlled.

Absolute timings varied between batches, including repeated runs of unchanged reference code. Compare old/new API values within their paired batch, and read GUI results alongside both reference runs and the raw distributions. Headless software graphics are useful for comparison; they do not predict every interactive GPU or remote deployment.

## Geometry API

Median wall time in milliseconds. Warm rebuilds change turning location while reusing only meridional preparation; full blade and optional splitter geometry are regenerated.

| Thickness law | Splitters | Previous cold | Final cold | Previous warm | Final warm | Warm change |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| Modified NACA, cut-off | Off | 163.2 | 163.5 | 155.7 | 157.3 | +1.0% |
| Modified NACA, cut-off | On | 334.4 | 341.0 | 318.5 | 320.7 | +0.7% |
| Modified NACA, rounded | Off | 54.8 | 57.2 | 37.4 | 37.4 | +0.1% |
| Modified NACA, rounded | On | 102.6 | 103.1 | 79.2 | 85.0 | +7.3% |
| Modified Denton | Off | 39.7 | 40.4 | 24.6 | 25.8 | +4.9% |
| Modified Denton | On | 75.0 | 72.0 | 56.8 | 58.3 | +2.6% |

Before these fixes, default cut-off warm rebuilds had regressed by approximately 9-14%, and rounded rebuilds took about 215 ms without splitters and 324 ms with splitters. Final rounded rebuilds take about 37 and 85 ms. The remaining rounded splitter difference against its paired reference is approximately 6 ms; its end-to-end app evaluation is faster.

Cut-off and Denton API rows come from [the final matrix](records/backend_final.json). Rounded rows come from [the final circular-only follow-up](records/backend_final_rounded.json), after removing an unused body-side mapping pass; the non-circular paths were unchanged by that last guard. Both files retain raw samples, P10/P90, environment, source hashes and separate profiles. The [initial matrix](records/backend_initial.json) records the regressions before fixes.

## GUI update and 3D generation

Default cut-off NACA: median edit commit to all views ready, in seconds. The first and confirmation reference runs use identical code; their variation bounds how strongly to interpret small differences.

| Edit | Splitters | First reference | Final app | Reference confirmation |
| --- | --- | ---: | ---: | ---: |
| Angle | Off | 1.201 | 1.206 | 1.391 |
| Thickness | Off | 1.181 | 1.302 | 1.495 |
| Channel | Off | 1.242 | 1.198 | 1.481 |
| Angle | On | 1.691 | 1.608 | 1.734 |
| Thickness | On | 1.681 | 1.663 | 1.893 |
| Channel | On | 1.806 | 1.921 | 1.856 |

Typical final updates therefore take about 1.2-1.3 seconds without splitters and 1.6-1.9 seconds with splitters. The earlier 15-21% splitter GUI gap did not persist in the fresh reversed-order check. The channel/splitter case is 3.5% above the confirmation median with overlapping observations; this does not establish a repeatable regression. No production JavaScript patch was justified by these measurements.

The isolated Python 3D payload preparation is about 92 ms without splitters and 199 ms with them for the default law. During the browser run, where browser and server share the machine, the corresponding medians are approximately 157-160 ms and 297-338 ms. Replacing the browser 3D mesh itself takes approximately 8-9 ms and 12-13 ms. Remaining update time includes geometry, disk/plot data, JSON, Dash/React work and presentation; these stages are inclusive and can overlap, so they must not be added as independent totals.

For rounded NACA, the supplementary angle-edit medians are 1.110/1.379 seconds without/with splitters, compared with 1.459/1.854 seconds for the reference. This is a feature-cost comparison: the old custom compressed cap and the restored original circular cap intentionally have different geometry. The old span-specific cap sample union produces 913 streamwise rows; the current common body/circle grid produces 280. The performance fixes preserve all 280 rows. Rounded 2D/3D response bodies shrink from approximately 6.35/1.05 MB to 5.20/0.70 MB without splitters, and from 7.14/1.72 MB to 5.82/1.02 MB with splitters.

Continuous thickness dragging keeps accepted 3D unchanged and performs no full geometry evaluation. The final gestures measured approximately 14/17 ms median Python preview time, 47/53 ms request-to-JSON time, and 1.364/1.956 seconds from release to all views ready without/with splitters. Each release causes exactly one full evaluation. These are individual gesture observations rather than the five-repeat update matrix.

The full [default stage comparison](records/gui_comparison_final.json), [rounded comparison](records/gui_comparison_rounded.json) and raw GUI records retain samples and stage distributions. All browser runs reported no JavaScript errors.

## Causes and focused fixes

1. A new rounded-tip helper mapped an endpoint during every camber evaluation, including cut-off and Denton source-curve probes that have no circular cap. It added roughly 200 endpoint mappings per default main-blade build. The helper now runs only when a circular cap exists.
2. Actual-tip rake preparation constructed over a hundred additional section integration/inverse tables. At an ordinary channel-end outlet, the established map already has an exact analytic tangent-extension inverse. Reusing that equation removes the tables while preserving the same 129 span nodes, cubic interpolation and integration settings. Interior outlets, reversed caps and unsupported cases retain the general inverse.
3. The rounded branch recomputed the terminal angle and azimuth after evaluating them on the body. It now reuses the existing endpoint, with the original fallback for partial grids.
4. Rake preparation requested 129 complete parameter dictionaries and inlet-radius evaluations when it needed only trailing thickness, wedge and outlet angle. These three inputs are now interpolated as arrays for uniform resolved families; generic cases retain their original path.
5. Circular sections mapped and measured their body-side XYZ arrays, then discarded them while constructing the completed circle. They now map the completed sides once. Cut-off source-side thickness diagnostics are retained.

These changes are in [geometry.py](../../../turbodash/geometry/impeller/geometry.py) and [rake.py](../../../turbodash/geometry/impeller/rake.py). They retain sampling, quadrature, control semantics, geometry permissiveness and release-only full rebuilds. No feasibility screening was introduced.

## Correctness evidence

Eleven geometry snapshots were captured at the feature checkpoint before optimization, covering all three thickness choices with/without splitters, nonzero signed rake, normalized inputs, interior outlets and reversed caps. Cut-off and Denton arrays are bit-for-bit identical. Ordinary rounded cases are also exact; the largest checked difference for nonzero rake is 2.22e-16 across the stored arrays. Topology and sample counts match. [Capture manifest](records/geometry_capture.json); [verification](records/geometry_verification.json).

The [preparation regression tests](../../../tests/test_impeller_performance_preparation.py) check avoided endpoint/table work, exact extension against the original inverse, fallback paths, partial endpoint sampling and a bound of $3N$ XYZ points for two completed sides plus camber. After all timing runs finished, the full impeller/thickness suite passed **1,046 tests**.

## Reproduce

Run from the repository root with the existing Python environment. Create the detached reference checkout if it is not already present:

```powershell
git worktree add --detach ../turbodash_perf_a6ae504 a6ae504
.venv/Scripts/python.exe development/impeller/performance_20261114/backend.py --current . --baseline ../turbodash_perf_a6ae504 --label audit --repeats 9 --warmups 2 --profile
.venv/Scripts/python.exe development/impeller/performance_20261114/profile_gui.py --repo . --config development/impeller/performance_20261114/records/common_default_config.json --output development/impeller/performance_20261114/output/gui_audit.json --repeats 5 --drag
```

Run API and GUI commands sequentially. Repeat the GUI command with `--repo ../turbodash_perf_a6ae504` and another output filename for the reference; reverse the order for a confirmation. Add `--edge rounded --only angle --repeats 3` for the rounded sensitivity. [summarize_gui.py](summarize_gui.py) extracts stage medians; [verify_preparation.py](verify_preparation.py) captures and verifies local frozen arrays before/after further preparation edits. Newly generated large/local artifacts go into ignored output directories; the retained audit records are in [records](records).

Large plot packets and repeated camber integration during cut-off trimming are pre-existing costs that could be considered in a separate optimization pass. The current changes restore performance without a transport, renderer or geometry-model redesign.
