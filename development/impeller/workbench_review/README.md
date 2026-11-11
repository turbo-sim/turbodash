# Physical-coordinate impeller workbench

## Grid and display follow-up

Current display defaults: all three distribution/profile plots start at $m'/m'_{\mathrm{tot}}$, and shroud curves are solid orange. All other coordinate options remain available.

The four engineering figures now use a desktop **2×2 grid**: meridional channel and full blade profiles above angle and thickness. The left control pane is 25% wider (397.5 px at the normal desktop breakpoint). Smaller screens use one figure column. Nose/disk settings expand beneath the channel editor to leave room for its plot.

The meridional view includes a translucent **disk material section**, derived from the generated disk's complete boundary, including nose, back face and bore. Its fill is behind the walls and control points; the outline and LE/TE overlays remain visible. Disk changes do not remount the wall editor.

The full-profile plot now selects **Hub or Shroud**, displaying only three blades of the chosen section. All three plots offer $m'$, $m$ [mm], $m'/m'_{\mathrm{tot}}$ and $m/m_{\mathrm{tot}}$. Each total is that section's LE-to-TE distance. Side offsets outside the reference footprint are preserved rather than clipped. Profile-span and axis selection stay client-side and persist across geometry updates.

Camera choices are perspective 3D plus **±XY, ±YZ and ±ZX**. Their labels specify the viewing side: ±XY from ±Z, ±YZ from ±X, ±ZX from ±Y. The up axis is retained when switching to the opposite side.

Validation: [15 integrated browser checks](grid_validation.json), updated [signed-camera checks](viewer_controls.json), 57 targeted wall/shared checks and a separate 29-test client/plot/viewer run all passed. Browser checks cover actual grid positions, both sidebar widths, all 12 axis selections with no geometry API requests, single-section profile persistence, rounded/flat/bored disk changes, automatic wall edits and mobile widths. Screenshots: [grid](engineering_grid.png), [disk section](channel_disk.png), [mobile](mobile_grid.png).

Latest case medians from three numeric edits after a warm-up:

| Edit | Four engineering views | Including matching 3D |
|---|---:|---:|
| Hub inlet angle | 264 ms | 479 ms |
| Rake | 276 ms | 476 ms |
| Hub thickness | 278 ms | 479 ms |
| Hub wall bow | 346 ms | 546 ms |

Protocol and limitations are unchanged from the timing section below. Raw samples and source hashes: [refresh_grid.json](refresh_grid.json). All 12 accepted-design fingerprints match the preceding workbench; see [grid_comparison_checks.json](grid_comparison_checks.json).

## Original physical-coordinate update

The app presents one editable meridional channel first, followed by three adjacent blade profiles, metal-angle distributions, thickness distributions and the 3D preview. Hub and shroud remain together in each engineering plot. The sidebar starts with channel inputs; the blade-section selector shows either hub or shroud controls without recreating inputs or losing precision.

Each distribution/profile plot independently selects actual conformal distance $m'=\int_0^m dm/r$ or physical meridional distance $m$ [mm]. Both start at the selected section's reference leading edge; neither is normalized. Complete pressure/suction outlines retain offsets extending beyond the reference LE/TE. The profile plot uses $\theta$ [rad] and repeats each section at $-2\pi/N$, $0$ and $+2\pi/N$. Switching coordinates is client-side and makes no design API request.

Engineering parameter tooltips appear after 750 ms without changing label styling. The measured browser delay was **750.6 ms**. Tooltips distinguish conformal-law locations from the full-wall meridional fractions used for blade footprint stations and bow.

The native meridional editor includes read-only nose, LE/TE and station overlays aligned with its actual camera. Nose/disk controls sit beside the viewport. Completed drag, coordinate, Undo and Redo operations apply automatically. Camera/display changes do not commit geometry. Acknowledging a native edit updates its configuration baseline without remounting the editor or losing history. Invalid full-blade candidates block exports and retain their local wall edit; compatible input corrections retry it automatically. Reset/Clear or true wall-input changes still refresh the editor.

The 3D viewer adds perspective and XY/YZ/ZX orthographic modes, colors, visibility, opacity and sampled point/grid controls. The blade already ended at its final span profile with a closure patch, without a tip fillet. Separate cap/body display normals now keep that boundary visually sharp. The sampled mesh and STL remain welded; the geometry parametrization and export sampling are unchanged.

## Verification

- [Regression log](regression.txt): **455 tests passed**, including frozen geometry references, geometry/export tests, app plotting, shared wall behavior and client transactions. A final focused rerun of the automatic-wall/client guards passed **12 tests** after the native-validation export guard was completed.
- [Workbench browser checks](workbench_validation.json): **12 passed**, covering plot order, coordinates, three-blade pitch, zero-API axis switching, full precision, 750 ms tooltips, overlay updates, automatic drag/Undo/Redo/Clear, invalid-input recovery and actual mobile plot widths.
- [Rapid-edit/YAML checks](validation_editing.json): **12 passed**, including delayed responses, invalid drafts, persistent camera/settings, YAML round trips and a pending last-valid preview completing during an invalid draft.
- [3D checks](viewer_controls.json): **8 passed**, including real orthographic cameras, colors, overlays, sharp cap normals and persistent display settings.
- [Full STL checks](validation_stl.json): **7 passed**, including an actual connected, closed, full-size download, stale export rejection and mobile controls.
- [Design comparison](comparison_checks.json): all **12 measured accepted-design fingerprints** match the previous app.

No user browser was controlled. All browser checks used isolated headless Edge sessions and temporary local servers. No sibling nurbspy source changes were needed.

## Refresh timing

Case medians from three measured edits after a warm-up, on this workstation:

| Edit | All four engineering views | Including matching 3D |
|---|---:|---:|
| Hub inlet angle | 262 ms | 463 ms |
| Rake | 262 ms | 462 ms |
| Hub thickness | 247 ms | 446 ms |
| Hub wall bow | 311 ms | 511 ms |

The four-view endpoint requires three Plotly updates plus the meridional SVG with the accepted fingerprint, then two animation frames. The 3D endpoint additionally requires a matching renderer draw. These are warm loopback measurements in headless Edge/SwiftShader, excluding typing time; animation frames are a presentation proxy, not physical display scanout. This numeric-edit benchmark does not time an entire pointer drag. Raw samples, inclusive server stages and source hashes are in [refresh.json](refresh.json). The earlier app optimization benchmark remains in [../app_performance](../app_performance/README.md).

Screenshots: [channel](channel.png), [mobile profiles](mobile_profile_probe.png), [tooltip](tooltip.png), [3D controls](viewer_controls.png).

## Reproduce

From the repository root:

```powershell
.venv/Scripts/python.exe development/impeller/check_workbench.py
.venv/Scripts/python.exe development/impeller/check_viewer_controls.py
.venv/Scripts/python.exe development/impeller/app_performance/check_refresh.py --only editing --output-dir development/impeller/workbench_review
.venv/Scripts/python.exe development/impeller/app_performance/check_refresh.py --only stl --output-dir development/impeller/workbench_review
.venv/Scripts/python.exe development/impeller/app_performance/profile_refresh.py --repeats 3 --output development/impeller/workbench_review/refresh.json --screenshot development/impeller/workbench_review/workbench.png
```

The scripts start and stop their own temporary servers; they do not require the user's app to be stopped. Playwright and Edge are required. In restricted Windows environments, browser/export subprocesses may need to run outside the restricted sandbox.
