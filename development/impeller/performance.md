# Impeller responsiveness

The impeller launcher uses the optimized reusable geometry and app packages. Geometry laws and drag previews remain in Python; engineering plots use native Three.js scenes. The full-resolution geometry and exports are unchanged.

## API verification

The integrated checkout was compared with the verified optimized prototype using the same inputs, real inlet-angle/rake edits and one resident backend at a time. Two passes reversed the checkout order, with three discarded warmups and nine retained edits per case in each pass. All benchmark geometry arrays, including splitter arrays, matched bit-for-bit.

| Geometry | Verified prototype | Integrated checkout |
| --- | ---: | ---: |
| Cut-off NACA, main blades | 69.4 ms | 65.9 ms |
| Cut-off NACA, main blades and splitters | 147.9 ms | 148.9 ms |
| Modified Denton | 33.2 ms | 33.2 ms |
| Rounded NACA | 54.0 ms | 52.2 ms |

These small differences do not indicate a port regression. The original isolated comparison measured about 163 to 53 ms for the cut-off main blade and 364 to 117 ms with splitters. Absolute timings vary with machine load, process arrangement and the exact edited geometry; compare matching configurations and methods. A separate 21-edit smoke run using the app defaults measured 86.9 ms without splitters and 194.8 ms with them.

Run the maintained current-backend benchmark from the repository root:

```powershell
.venv/Scripts/python.exe -B development/impeller/benchmark_current.py --repeats 21
```

It records raw samples, warmups, effective configurations, grid sizes, source hashes and environment under ignored `output/performance/api.json`. The timer covers direct geometry construction with warm meridional preparation. Imports, configuration copying, rendering, disk construction and exports are outside that timer; completed geometry-result caches cannot skip measured builds.

## GUI verification

The port was tested in headless Edge with software WebGL at 1440 by 1000, with the 3D view visible. Five unique numeric edits follow one discarded warmup for each case. Both timing endpoints require matching accepted revisions/fingerprints and two animation frames; the complete endpoint also requires the matching 3D draw. These are presentation proxies, not physical scanout timings.

| Edited input | Splitters | Engineering views | Including 3D |
| --- | --- | ---: | ---: |
| Metal angle | Off | 601 ms | 777 ms |
| Maximum thickness | Off | 580 ms | 788 ms |
| Channel axial extent | Off | 557 ms | 741 ms |
| Metal angle | On | 732 ms | 992 ms |
| Maximum thickness | On | 695 ms | 947 ms |
| Channel axial extent | On | 782 ms | 1032 ms |

The earlier optimized isolated run produced about 450-500 ms for engineering views and 600-660 ms including 3D. A consistent 500 ms complete refresh is not established across system loads. The app retains early 2D updates and an independent matching 3D update; combining their transport delayed the engineering plots without a consistent complete-refresh benefit.

## Retained implementation

- Direct native scenes replace duplicate Plotly geometry construction and transport. Coordinate maps are shared and only the selected blade span is sampled for display.
- Each section prepares its camber integral, rake placement and NACA coefficients once. Cut intersections reuse endpoints and evaluate only the required coordinate; wall basis constants are bounded and read-only.
- Reactive updates publish changed values, plot data travel in one native scene bundle, and empty mesh views do not trigger repaint cascades.
- Plot drawing buffers resize only with the viewport. Retired materials are released after replacement rendering, retaining compiled shader programs without leaking scene resources.
- Completed-result cache keys tolerate browser JSON converting integral metadata floats to integers. Configuration values and geometry fingerprints remain unchanged.
- During pointer motion only the edited plot and its sidebar values update. Other plots and 3D rebuild after release, preserving the selected span, projections, blade count, camera and histories.

The cut-off closing face is inexpensive. Its two endpoints must be found on the normal-offset blade sides at constant conformal distance; repeated source-side preparation caused the former slowdown. The intersections, circumferential closing arc, root tolerances and sampling are retained.

## Regression coverage

The 2D mesh views also use native Three.js scenes. Fine grid edges share a hairline GPU batch; thicker boundaries remain separate batches. Empty mesh views allocate no WebGL contexts during geometry editing. A small per-browser result key skips scene copying and transport for unchanged mesh-progress polls. Viewing saved meshes does not run Gmsh. The maintained `tests/browser_impeller_mesh.py` checks actual cell/edge counts, coordinate modes, camera persistence, stale and partial results, display scaling and mobile layouts. [Passage mesh controls](docs/meshing.md) describes the shared sizing policy and defaults.

The integrated checkout passed 1,170 automated impeller and shared-law tests, 27 frozen numerical comparisons, 19 real browser checks, and nine launcher/document/asset checks. The broad test run intentionally excludes the unchanged frozen source-hash guard because existing concurrent meshing edits change two pinned dependency files; its immutable fixtures were not refreshed. The independent numerical comparisons still passed.

The browser regression confirms real left/right drags, Python-only held previews, release-only rebuilding, shared families with independent values, span/projection/camera persistence, nose controls, splitters, reset and undo/redo. All four engineering contexts create, compile and link zero shaders over repeated updates.

```powershell
.venv/Scripts/python.exe -B tests/browser_impeller_workbench.py --software-rendering
```

Raw port timing records are retained locally under ignored `output/performance/`. Standalone geometry definitions and derivations are indexed in [docs](docs/README.md).
