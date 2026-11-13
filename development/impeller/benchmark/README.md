# Impeller API benchmark and immutable reference

Open [the timing report](api_benchmark.html). [Raw results](results.json), [geometry verification](verification.json) and the [frozen reference manifest](reference/manifest.json) contain every sample, source hashes and numerical tolerances.

The benchmark imports the pristine implementation from commit `9550c992bec74047adb6ac19bbfb4fb70e1e07d0` under the private package name `turbodash.geometry._impeller_reference`. Its archived source is [impeller_source.zip](reference/impeller_source.zip), SHA256 `5f9b6bc5389a0868cb80e80310a6d72b911c0467a638048b53947674ef9d2704`. Relative shared scalar-law imports use the unchanged maintained package, whose individual file hashes are pinned in the reference manifest. Verification checks exactly that frozen dependency set; optional scalar modules added later do not change the archived implementation or its pinned hashes. The current implementation is imported normally, in the same Python process.

The first optimized implementation, before the validation follow-up, is independently frozen as [impeller_speedup_pass1.zip](reference/impeller_speedup_pass1.zip), SHA256 `0319975635c838fdee8c22ce896113a454c59dfaebeb0fa71ed75b2b82756508`, with [source metadata](reference/impeller_speedup_pass1.json). It is loaded under a second private package alias and timed in the same process. The previous report and tooling are preserved locally under ignored `output/pass1_report`. The original geometry-reference archive, configs and NPZ files were not regenerated for the follow-up.

The frozen cases cover the default, positive/negative rake, free stacking, changed channel/footprint, varied angle/thickness controls, an interior span control, wall displacements and alternate numerics. NPZ files preserve the full original grids and geometry plus fixed off-grid position, angle, thickness, normal and curvature probes. The reference manifest itself is pinned by SHA256 `adeaf2372f72c556db549f93a319ed39ded302879bd4d1945a4977df78c100d0`; its configurations and NPZ hashes cannot drift unnoticed. Tests read these files and never regenerate them.

From the repository root:

```powershell
.venv/Scripts/python.exe -m pytest tests/test_impeller_reference.py -q
.venv/Scripts/python.exe development/impeller/benchmark/profile_api.py --repeats 10 --large-repeats 5
```

The reference test file has 29 checks: nine designs in uncached, cold-cache and warm-cache execution, archive/manifest integrity, and a query-anchoring regression. On this run all compared values were exactly numerically equal: maximum absolute XYZ, angle, thickness, normal and curvature differences were zero. Exact streamwise/spanwise grids were retained, including 994 streamwise points for the varied-section case. The tolerances recorded in the manifest were not relaxed.

Median build times in the recorded run:

| Frozen case | Old original | Old checks disabled | Previous optimized cold / warm | Current cold / warm |
| --- | ---: | ---: | ---: | ---: |
| Default, 17 × 210, n=10 | 361.19 ms | 146.42 ms | 70.70 / 48.78 ms | 68.81 / 39.56 ms |
| Varied sections, 17 × 994, n=5 | 3445.36 ms | 195.99 ms | 95.74 / 96.29 ms | 62.89 / 52.08 ms |
| Interior span, 18 × 210, n=10 | 376.96 ms | 158.04 ms | 90.67 / 58.98 ms | 65.21 / 37.30 ms |

For the default, the current code is 3.70× faster with warm preparation than the original implementation with collision checks already disabled, and 9.13× faster than the original checked default. Against the immediately previous optimized implementation, warm edit time fell from 48.78 to 39.56 ms, about 19%. The default cold medians differ by only about 3% and have overlapping ranges; that is not a clear cold-start benefit. All ranges and raw samples are retained in the report. These comparisons separate the original checks policy change, the first speed-up and the latest validation work. Repeated identical-design builds are measured separately; the cache stores meridional preparation, not complete design results.

Eight paths are interleaved in a rotating order for each case. All edit paths alternate the same frozen design and a −0.35° hub inlet-angle/+1.5° rake perturbation; the free-stacking case would retain its mode. Input normalization and the current build are timed. Imports, reference I/O, verification probes, cache clearing, app/plot generation, disk construction and exports are outside the build timer. Cold cache clearing is measured separately. Every timed warm build must register a preparation-cache hit; every timed cold build must register a miss. Original sampling shapes are asserted for every timed result. Production source hashes are checked before and after the run. Only archived original calls use `check_intersections`; the current API and implementation have no blade-collision flag or code.

The function tables come from separate cProfile runs and report instrumented means per build, with profiler overhead. Inclusive function times overlap and must not be summed or substituted for the unprofiled timing medians. Native NumPy/SciPy work is included in the wall time of Python callers. Raw profiles are [old original](profile_old_default_edit.prof), [old checks disabled](profile_old_no_checks_edit.prof), [previous optimized cold](profile_pass1_cold_edit.prof), [previous optimized warm](profile_pass1_warm_edit.prof), [current cold](profile_new_cold_edit.prof) and [current warm](profile_new_warm_edit.prof).

The separate default warm cProfile runs explain the latest change:

| Function | Previous calls/build | Current calls/build | Previous → current inclusive ms/build |
| --- | ---: | ---: | ---: |
| `_validate_value` | 3040 | 32 | 9.813 → 0.085 |
| `unit_interval` | 436 | 144 | 7.971 → 0.296 |
| `section_parameters` | 19 | 2 | 29.711 → 0.218 |
| `resolve_parameters` | 38 | 0 | 27.185 → 0 |
| `_bezier` | 112 | 112 | 8.780 → 7.657 |

The Bezier algorithm and call count are unchanged; its timing difference does not demonstrate a Bezier optimization. The repeated scalar validation/resolution work is what was removed. These cumulative entries overlap, and the profiler magnifies Python call overhead; use the unprofiled wall-time table for total speed improvements.

The finite-difference normal/mean-curvature/Gaussian-curvature probes are geometry-preservation checks, not a certification of surface smoothness. Probe stencils use physical endpoints 0 and 1 when evaluating each section, then select their interior queries. An initial v1 capture omitted the physical trailing edge in those private query calls, causing the historical rake kernel to treat the last query as the trailing edge. Its full-grid arrays were correct and remain exactly numerically equal in v2. V1 was explicitly superseded, preserved locally under ignored `output/superseded_v1`, and its manifest hash/replacement reason are recorded in v2. No baseline was silently overwritten.

`capture_reference.py` is an explicit baseline-authoring tool, not part of testing or profiling. It refuses an existing manifest/NPZ set. Corrected v2 was staged with `--output`, verified against the pinned original source, and activated only after preserving v1. Ordinary reproduction uses the frozen configuration manifest rather than generating a new baseline.
