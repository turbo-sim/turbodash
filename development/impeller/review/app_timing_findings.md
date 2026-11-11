# Impeller app timing review

Measured 11 November 2026 using the real Dash callback path, a temporary loopback HTTP server, and an isolated headless Edge 157.0.4341.46 browser with SwiftShader software WebGL. No user browser profile, computer control, or production code changes were used. Both runs finished without JavaScript page errors. The browser was closed and the owned server was shut down and joined after each run.

The start is entry to the actual synchronous clientside edit callback for a committed numerical input (blur/Tab after typing). Typing time is excluded. The end requires all four Plotly `plotly_afterplot` events, the native wall-editor remount completing, a Three.js render with the newly accepted configuration fingerprint, then two animation frames. These frames are a presentation proxy, not a measurement of physical display scanout. The iframe uses the existing event-driven renderer; the profiler does not force extra rendering or call `gl.finish()`.

| Measurement | Repeats | Median | Observed range |
| --- | ---: | ---: | ---: |
| Hub inlet-angle edit, initial top viewport | 7 | 4.688 s | 4.632–4.730 s |
| Rake edit, same session | 7 | 4.642 s | 4.525–4.829 s |
| Hub maximum-thickness edit, later in session | 7 | 7.068 s | 6.435–7.298 s |
| Hub wall-bow edit, later in session | 7 | 7.310 s | 7.068–7.584 s |
| Hub inlet-angle edit, fresh session with 3D visible | 3 | 7.308 s | 7.143–7.382 s |

Each case had one excluded warm-up and alternated two nearby valid values. These are same-case latency repetitions, **not evidence that thickness or wall inputs intrinsically cost more**. The fresh browser inlet-angle result was also slower, while Python request times increased as well. Power management, thermals, other desktop workload, or other execution-environment variation were not controlled sufficiently to attribute the difference to an app resource leak or input type.

The dominant observed delay precedes the network request:

| Stage | Primary inlet median, n=7 | 3D-visible inlet median, n=3 |
| --- | ---: | ---: |
| Edit callback entry to request dispatch | 3599 ms | 5507 ms |
| Synchronous edit function itself | Not separately collected | 0.9 ms |
| Edit function return to request dispatch | Not separately collected | 5507 ms |
| Evaluation request, server including serialization/framework | 852 ms | 1282 ms |
| Response headers to body completion and JSON decode | 25 ms | 34 ms |
| Last response JSON completion to all-view completion | 177 ms | 445 ms |

The supplemental run captured browser long tasks: a typical individual task following the edit lasted about **5.4 seconds**. The user-defined synchronous edit function finished in less than 1 ms, so this delay is in subsequent browser/Dash processing before fetch. The initial viewport left the iframe below the visible area; the separate visible-3D run confirms that hidden-iframe rendering is not a sufficient explanation for the large pre-request delay. These runs do not isolate a causal effect of viewport position.

For the primary inlet case, server `model.evaluate` took a median 750 ms: `build_impeller` 321 ms, both disk builds together 316 ms, figure construction 40 ms, viewer payload construction 71 ms, and metric cards 0.11 ms. These are inclusive timings collected in the real callback; `validate_config` 408 ms includes the blade build and the smaller validation disk and must not be added again. Serialization/framework added approximately 102 ms beyond `evaluate`. The independent wall-scene request took 71 ms and ran in parallel. The main callback sent approximately **5.80 MB of uncompressed JSON** per edit, plus about 73 kB for the wall scene. Last-response-to-render completion was much smaller than the pre-request delay.

Potential follow-up, explicitly a hypothesis: the edit callback publishes 13 outputs, including every numerical input and slider through `ALL`, and calls `set_props` on several status controls. Dash propagates these updates while the previous large geometry packet remains in client stores. This output fanout and client-state processing deserve a browser CPU trace. The current timestamps and long-task entries establish where the delay occurs, but do not identify a particular Dash/React function as its cause.

Useful source locations:

- [Edit callback and ALL output fanout](../../../turbodash/apps/app_impeller/app.py:52); [actual client edit transaction](../../../turbodash/apps/app_impeller/assets/impeller_state.js:28).
- [Server evaluation callback](../../../turbodash/apps/app_impeller/app.py:89); [pipeline and repeated disk construction](../../../turbodash/apps/app_impeller/model.py:33).
- [Four engineering figures](../../../turbodash/apps/app_impeller/plots.py:37); [full mesh payload](../../../turbodash/apps/app_impeller/viewer.py:24).
- [Parallel wall refresh](../../../turbodash/apps/shared/wall_editor.py:348); [native mount completion and Apply enable](../../../turbodash/apps/shared/assets/wall_editor.mjs:60).
- [3D geometry replacement](../../../turbodash/visualization/assets/impeller_viewer.js:148); [event-driven render](../../../turbodash/visualization/assets/impeller_viewer.js:173).

Reproduce from the repository root in an otherwise idle session:

```powershell
.venv/Scripts/python.exe development/impeller/review/profile_app.py --repeats 7
.venv/Scripts/python.exe development/impeller/review/profile_app.py --repeats 3 --in-view --only inlet_angle --output development/impeller/review/app_timing_in_view.json --screenshot development/impeller/review/app_profile_in_view.png
```

Raw samples, stage distributions, software versions and exact timing definitions are in [app_timing.json](app_timing.json) and [app_timing_in_view.json](app_timing_in_view.json). The current script additionally collects synchronous-edit and long-task data during the default run; those fields were added for the supplemental measurement. The JSON response-body timing includes body transfer plus decode and does not claim to isolate JSON parsing alone. Measurements apply to this machine, loopback HTTP, tested sampling of 161 streamwise × 17 spanwise points with 2001 integration points, and software graphics; remote deployment, real hardware graphics, slider drag previews, native wall drag/apply operations, YAML import validation, invalid drafts and STL export were not benchmarked here.
