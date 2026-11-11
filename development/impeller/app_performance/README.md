# Impeller app refresh benchmark

Open [app_timing.html](app_timing.html) for the before/after report. Raw samples are in [before.json](before.json) and [after.json](after.json). The baseline is API commit `8b805ae`, before the app changes.

On this workstation, case medians for all four graphs fell from 4.37–6.99 s to 0.30–0.46 s (9.4–23.6× faster). Including the matching 3D draw took 0.66–0.83 s. All 12 measured accepted-design fingerprints match the baseline; see [comparison_checks.json](comparison_checks.json). Unrelated angle/rake/thickness edits issue no wall-scene requests. The selected regression runs passed 442 unique tests, with browser editing, wall and full STL checks also passing.

The app now returns the four engineering plots and metrics independently of the 3D preview. The preview waits for a 100 ms quiet interval, uses a bounded display mesh and rejects obsolete results. Sidebar updates synchronize only affected controls. Wall geometry changes, Reset, Load and Clear refresh the native editor; blade edits retain unapplied wall drags.

Plot lines evaluate the maintained angle/thickness laws directly, starting from 601 display stations and adding local samples where straight segments would miss concentrated turning or edge rounding. Stacking uses at least 65 span stations. This refinement is confined to chart display; geometry integration and authoritative sampling are unchanged. The default preview has 11,088 triangles: blade 3,312, disk 6,240 and shroud 1,536. YAML and full STL export retain the accepted design's original numerical settings.

Timing starts at the committed numeric edit callback, excluding typing and blur time. The primary endpoint requires all four Plotly `afterplot` events followed by two animation frames. The secondary endpoint also requires a 3D draw with the accepted fingerprint. Animation frames are a presentation proxy, not physical display scanout. Three measured alternating edits follow one warm-up for each case. Server stages are inclusive and overlapping; do not sum them.

The measurements use loopback HTTP and isolated headless Edge with software WebGL, viewport 1440 × 1000, with no network throttling. They describe this workstation and are not a production latency guarantee. No user browser or profile is used. The actual app may remain running independently.

From the repository root, reproduce the baseline with a detached worktree:

```powershell
git worktree add --detach ../turbodash-app-baseline-8b805ae 8b805ae
.venv/Scripts/python.exe development/impeller/app_performance/profile_refresh.py --repo ../turbodash-app-baseline-8b805ae --repeats 3 --output development/impeller/app_performance/before.json --screenshot development/impeller/app_performance/before.png
git worktree remove ../turbodash-app-baseline-8b805ae
```

Measure the current app, run browser checks and regenerate the report:

```powershell
.venv/Scripts/python.exe development/impeller/app_performance/profile_refresh.py --repeats 3 --output development/impeller/app_performance/after.json --screenshot development/impeller/app_performance/after.png
.venv/Scripts/python.exe development/impeller/app_performance/check_refresh.py
.venv/Scripts/python.exe development/impeller/app_performance/report.py
```

Both runners start and stop a temporary server on an available local port. Playwright and an installed Edge browser are required. On restricted Windows environments, launching the browser or export subprocesses may require running outside the restricted sandbox.

Verification records:

- [Editing and delayed-preview checks](validation_editing.json): rapid independent edits under latency, full precision, all four graphs ahead of a deliberately delayed preview, YAML, reset, invalid inputs and persistent camera/settings.
- [Native wall-editor checks](validation_walls.json): actual drags, Apply/Clear/Reset, locked stations and unapplied drags preserved during an unrelated blade edit.
- [Full STL checks](validation_stl.json): actual download, saved dimensions, a connected closed solid, stale export cancellation and mobile layout.
- [Regression log](regression.txt): impeller/API, frozen references, app, disk/export and shared geometry tests. Client transaction tests additionally check coalesced events and stale preview rejection.

The API-only benchmark and immutable reference data remain in [../benchmark](../benchmark/README.md). This report measures app refresh latency separately.
