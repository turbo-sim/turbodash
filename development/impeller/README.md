# Centrifugal impeller geometry

The implementation is in [turbodash.geometry.impeller](../../turbodash/geometry/impeller/). It builds curved hub/shroud channels, independent blade-section laws and a closed blade surface with the selected edge treatment from the [approved brief](impeller-geometry-answers.json), now with explicit exit-rake control. Examples, copied meanline output and studies live here; MastersThesis can import the same package.

Start with the [zero-rake interactive geometry](output/reversible_impeller/geometry.html), [overview figure](output/reversible_impeller/overview.png) and [rake comparison](output/rake_study/rake_comparison.png). The [independent-section study](output/section_study/comparison.png) retains the original unconstrained example. Outputs are generated locally and ignored by Git; the commands below reproduce them.

## Run

From the Turbodash repository root in the existing environment:

```powershell
.venv/Scripts/python.exe development/impeller/generate_impeller.py
.venv/Scripts/python.exe development/impeller/compare_rake.py --export
.venv/Scripts/python.exe development/impeller/compare_sections.py --export
```

Edit [examples/reversible_impeller_zero_rake.yaml](examples/reversible_impeller_zero_rake.yaml), then rerun. This default retains gradual turning and allows leading-edge lean while imposing zero exit rake. The original [free-rake input](examples/reversible_impeller.yaml) remains supported. The earlier [preserved-LE input](examples/reversible_impeller_zero_rake_preserve_le.yaml) is an unsupported historical snapshot; loading it now raises an explicit error. To keep several cases:

```powershell
.venv/Scripts/python.exe development/impeller/generate_impeller.py --config path/to/case.yaml --output development/impeller/output/my_case
```

The generator writes an offline Three.js HTML report with Turbodash's orientation view cube, a simple disk, row/single-blade selection and shroud visibility controls. The report also includes meridional, metal-angle, thickness and edge-stacking plots. Other outputs include PNG/SVG overview, closed blade, full-row and separate disk STL, float64 NPZ arrays, section CSV, resolved YAML, diagnostics and a units/fingerprint manifest. STL coordinates are **metres**; confirm this when importing into a viewer that assumes millimetres. Matplotlib is imported only for visualization. The geometry kernel does not import nurbspy or a meshing runtime.

HTML generation reuses the pinned Three.js browser assets from the companion nurbspy checkout and the original orientation cube from TurboMoC, together with Turbodash's shared cube styling. It reads these files without importing either geometry/solver package. The existing sibling checkouts are discovered automatically; elsewhere, set `NURBSPY_WEB_ASSETS` to `nurbspy/src/nurbspy/web_assets` and `TURBOMOC_SOURCE` to the `method_of_characteristics` checkout. The generated HTML embeds all dependencies and needs neither these repositories nor internet access when opened. Use `--no-html` for geometry exports without the browser assets.

## Python API

```python
from turbodash.geometry.impeller import build_impeller, export_geometry, load_config

config = load_config("development/impeller/examples/reversible_impeller_zero_rake.yaml")
config["rake"]["angle_deg"] = 10.0
config["sections"][-1]["camberline"]["outlet_metal_angle_deg"] = -35.0
config["sections"][-1]["thickness"]["maximum_thickness_m"] = 0.005
geometry = build_impeller(config)
middle = geometry.section(0.5)
manifest = export_geometry(geometry, "development/impeller/output/edited")
```

`geometry.plus`, `.minus` and `.camber` have shape `(span, streamwise, 3)` in XYZ metres. `geometry.u` is normalized conformal distance; `.v` runs from hub to shroud. Each section records its corresponding meridional coordinate, angles, target/measured thickness and conformal charts. `geometry.mapping.point(u,v)` uses the **footprint** streamwise coordinate; see the [3D construction note](docs/blade_construction.md) for the conversion.

Treat evaluated results as snapshots. Edit a configuration and call `build_impeller` again before evaluating sections or exporting; those entry points reject a changed configuration paired with an older result.

Blade self-intersection and adjacent-blade collision checks have been removed from the impeller API, including the `check_intersections` keyword and the associated diagnostic fields. Use `build_impeller(config, use_cache=True)` and `geometry.section(v)` without that keyword. Channel orientation, finite coordinates and scalar-law input checks remain active. Disk-profile and exported-mesh validation are unchanged.

Meridional preparation is cached for up to four channel/footprint/integration-grid/span-grid combinations. Angle, thickness, rake, blade-count and metadata edits reuse compatible preparation while producing independent result snapshots. Integration and sampling are unchanged. Use `build_impeller(config, use_cache=False)` to bypass reuse, `clear_geometry_cache()` to release it, and `geometry_cache_info()` to inspect hit/miss counts; the latter two functions are exported by `turbodash.geometry.impeller`.

Scalar-law domains are validated once per input control section, without constructing the generic editable-source/provenance state for every output section. Public wall/channel methods validate coordinates; internal evaluators reuse already checked arrays. The custom NumPy Bernstein wall evaluator (`_bezier`) remains unchanged and does not call nurbspy. Coupled thickness checks and finite-coordinate guards remain active.

The [API benchmark and immutable reference workflow](benchmark/README.md) compares the archived original code with uncached and cached evaluations. Reference arrays cover nine retained-mode designs, including signed rake and modified walls. It measures the Python geometry API separately from disk exports and the web app.

The [14 November performance audit](performance_20261114/README.md) compares the current parametrization with the preceding version, with and without splitters. It includes API profiles, actual 2D/3D app update timings, the focused regression fixes, and reproducible raw measurements.

For use from MastersThesis, install the local Turbodash checkout into the selected thesis environment with `python -m pip install -e ../turbodash` from the MastersThesis root, then use the same imports and an explicit configuration path. No thesis source code was changed for this implementation.

## Implemented controls

| Input | Meaning |
| --- | --- |
| `dimensions` | Inlet radii, outlet radius/width, axial outlet-centre position and station inclinations |
| `hub`, `shroud` | Independent inlet/outlet wall slopes, tangent reaches and bow |
| `control_point_displacements` | Existing sparse, baseline-relative interior wall refinements |
| `blade_edges` | Independent hub/shroud LE/TE positions and edge bow |
| `sections` | Ordered controls at `v=0`, `v=1`, and optional interior spans |
| `camberline` per section | Inlet/outlet metal angles, turning location/concentration, angle or slope interpolation |
| `thickness` per section | Modified NACA or Modified Denton, with family-specific thickness controls and a rounded/cut-off finish for NACA |
| `stacking_offset_deg` per section | Circumferential LE position in `free`; TE stacking replaces the resulting LE position |
| `rake` | Explicit signed exit angle with the original angle laws retained, or free-rake LE stacking |
| `inlet_interpolation` | Default `tangent_radius` preserves the baseline meanline inlet law; `angle_span` is explicit linear angle interpolation |
| `numerics` | Output stream/span sampling and integration-table resolution |

Thickness uses an explicit local-metric offset and reports the finite paired 3D distance afterwards. It performs no iterative correction. The existing maintained turning/thickness functions are imported; the meridional prototype has been promoted with backward-compatible development imports. The core has been exercised with all nurbspy imports blocked.

## Explicit exit-rake control

The default example uses:

```yaml
rake:
  mode: trailing_edge
  angle_deg: 0.0
  reference_azimuth_deg: null
```

Positive rake points toward increasing azimuth while following the meridional trailing edge from hub to shroud. At the usual radial outlet, zero rake means an axial trailing edge. For a swept or bowed meridional edge, it means a constant-azimuth curve in one meridional plane. Rake is separate from outlet metal angle/backsweep.

| Mode | Preserved quantities | Dependent quantities |
| --- | --- | --- |
| `trailing_edge` | Entire original angle and thickness laws | Each section rotates; LE alignment changes |
| `free` | Original LE stacking and turning law; default when the group is absent | Rake remains an outcome, as in the first implementation |

`reference_azimuth_deg` specifies the hub trailing-edge azimuth. With `null`, `trailing_edge` retains the original hub trailing-edge azimuth. A target is evaluated at every span, including `geometry.section(v)` between output stations. The same construction supports zero, positive and negative rake within the configured angle domain.

The `preserve_le` mode and its 257-span feasibility preparation have been removed. Existing configurations requesting it are rejected with a migration explanation; they are not silently converted. Both supported modes retain the original scalar turning law, including active turning-location, concentration and angle/slope interpolation controls. Rake control performs no interior angle adjustment.

The default keeps the original gradual angle distributions and selects the original hub TE azimuth, approximately **-54.902593 degrees**, for every section. The sampled rake error is below **3e-12 degrees**. The resulting shroud LE azimuth is approximately **-21.253940 degrees** relative to the hub LE. This is an azimuth displacement, not a single prescribed lean angle; the local lean follows the curved edge and may vary along the span. Both the turning-location and interpolation controls remain active. No nonmonotonic angle law is introduced.

The unsupported archived `preserve_le` example selected a common TE azimuth of approximately **-50.628061 degrees** in the interval **[-52.029825, -49.226298] degrees**. Its historical results and the [theory](impeller_geometry_theory.md#8-explicit-exit-rake-and-circumferential-stacking) explain the tradeoff. The maintained comparison script now compares free rake with zero and signed nonzero TE stacking while preserving the angle laws.

## Illustrative disk and report controls

The disk follows the full hub contour, including the rounded blade-root extent. The current example extends it upstream with a **35 mm rounded nose** and has a **solid centre with no shaft bore**. The nose matches the hub tangent and curvature and closes smoothly on the axis; it does not change the blade or the existing channel walls. The back face is flat. The meanline did not supply these mechanical dimensions.

The optional `disk` configuration group stores `nose_length_m`, `nose_tip_radius_m`, `bore_radius_m` and `back_thickness_m`, all in metres. A zero bore radius means a solid centre; a zero nose length gives a flat front. Positive nose length requires a solid centre. Legacy files without this group retain the earlier automatic bore and back thickness. `build_disk` in [disk.py](../../turbodash/geometry/impeller/disk.py) also accepts explicit keyword overrides.

The standard geometry export keeps the disk and blades as separate closed surfaces. The optional printable export below fuses them into one solid for slicing; mechanical cover thickness and structural fillets remain undefined. The Three.js view supports disk visibility/transparency, shroud visibility and an orientation cube for inspecting the complete shape and the leaned leading edge.

For example, pass `disk_options={"nose_length_m": 0.04, "bore_radius_m": 0.0, "back_thickness_m": 0.03}` to `export_geometry` to override dimensions for that export. Prefer storing settings in the configuration for reproducibility across the app, HTML and printable STL. The configuration fingerprint includes the disk group when present; the manifest also records the resolved disk dimensions and topology.

## Single-file STL for 3D printing

The combined export is [impeller_printable_mm.stl](output/reversible_impeller/impeller_printable_mm.stl), with a neighbouring [validation record](output/reversible_impeller/impeller_printable_mm.json). It contains the rounded nose, solid disk and all 20 blades as **one connected, watertight solid**, with no shaft bore and the shroud side open. The original `blade.stl`, `row.stl` and `disk.stl` remain separate engineering exports in metres.

The printable file uses **millimetre coordinates at full scale**: approximately **637.10 × 637.10 × 188.36 mm**, including the nose. Select millimetres in the slicer; STL does not standardize units. Choose any reduction for your printer explicitly, and inspect thin leading/trailing edges and supports at that scale. This export prepares a geometric model for slicing; it does not qualify a printed part as an operating rotor.

Install the optional dependency once, then regenerate from the repository root:

```powershell
.venv/Scripts/python.exe -m pip install "manifold3d>=3.5.4,<4"
.venv/Scripts/python.exe development/impeller/generate_impeller.py --printable --no-html
```

The package installation extra is `turbodash-core[print]`. The reusable API also accepts an edited configuration from the app:

```python
from turbodash.geometry.impeller import build_impeller, load_config, export_printable_stl

geometry = build_impeller(load_config("my_design.yaml"))
record = export_printable_stl(geometry, "impeller_printable_mm.stl")
```

The implementation reuses the existing blade and disk tessellators and uses [Manifold](https://github.com/elalish/manifold) for the solid union. Each root extends 0.5 mm inward into the disk to give finite overlap across independently triangulated hub surfaces. Original blade vertices above the hub are retained before union. The printable disk uses 320 angular samples. Intersection slivers are simplified at 0.001 mm tolerance, snapped to a 0.0001 mm coordinate grid, and simplified again; these settings are recorded in the JSON file. No voxel reconstruction is used.

The written float32 STL is read back and exactly welded before validating one connected component, edge closure, consistent winding, no degenerate triangles, positive volume and the topology matching the requested solid or bored centre. The default export has **519,542 triangles** and passes these checks. Configurations that fail validation raise an error without replacing a previous successful STL. Override `root_overlap_m` or `disk_options` in the API when needed; insufficient overlap relative to disk faceting and excessive overlap relative to disk thickness are rejected.

## What the baseline represents

The copied inputs come from an actual single evaluation of `MastersThesis/meanline/examples/example_reversible.yaml` at its starting design variables. No matching saved result existed, so [export_meanline_example.py](export_meanline_example.py) generated [source_meanline_result.json](examples/source_meanline_result.json). The [source record](examples/README.md) includes commit, file hashes, evaluation status and regeneration instructions.

This is a starting example, **not an optimized or adopted thesis design**. In particular, its meanline constraint targets are not all satisfied. The original design is open and has nonzero clearance. The approved geometry overrides this to a shrouded, zero-gap impeller; its performance has not been recomputed for that change. The maximum thickness, wall shaping and chordwise turning controls are recorded geometric assumptions. The meanline edge thicknesses seed unrounded shoulders; the requested rounded physical tips close to zero thickness.

The source convention places the outlet hub at `L_z`; the channel stores its outlet centre, so the adapter uses `axial_length = L_z - b_2/2`. The baseline preserves the inlet angle of -47.28 degrees at the actual RMS radius, which is not geometric midspan.

## Verification and limits

The default zero-rake example has 20 blades and 17 sampled span sections. Maximum measured paired-thickness error is approximately **0.00843%** (maximum absolute error **0.483 micrometres**), unchanged by the section rotations. The blade export has **16,704 triangles**, shared rounded seams, consistent orientation and positive enclosed volume. The earlier free-rake example's integration/output refinement changed common-point coordinates by at most about **1.46e-10 m**. That historical result does not bound interpolation or triangulation error between points. The archived preserved-LE variant gave **0.00918%** thickness error.

The geometry package checks channel orientation, scalar-law domains and finite coordinates. It performs no blade self-intersection or adjacent-blade collision assessment. Export checks cover topology, degeneracy, orientation, periodic correspondence and round-trip data. The [next-steps document](next_steps.md) records stronger continuous/3D validation and adaptive sampling as historical future-work proposals.

The disk/viewer update passed **199 tests**: 123 impeller, disk and browser-asset tests plus 76 maintained blade-law regression tests. The tests include independent quadrature, Cartesian derivative measurements, signed rake, arbitrary spans, monotonicity, infeasibility, disk topology and known solid volume. The default-example regression verifies that the complete angle and thickness laws are retained and that zero rake holds between sampled spans while LE lean results from section wrap. To run the checks:

```powershell
.venv/Scripts/python.exe -m pytest tests/test_impeller_geometry.py tests/test_impeller_mapping.py tests/test_impeller_meanline.py tests/test_impeller_convergence.py tests/test_impeller_output.py tests/test_impeller_turning.py tests/test_impeller_rake.py tests/test_impeller_disk.py tests/test_impeller_assets.py tests/test_blade_parametrization_kernel.py tests/test_blade_parametrization_review.py -q
```

The generated report was also opened directly from disk in an isolated headless Edge browser. Checks covered offline loading, row/single selection, visibility and opacity, cube alignment, mouse rotation, reset, fullscreen and mobile resizing, with no JavaScript errors or external requests. Reproduce this optional check with `.venv/Scripts/python.exe development/impeller/check_report.py` (requires Playwright and a Chromium-family browser). Screenshots and its validation record are written under `output/reversible_impeller/viewer_checks/`.

The exported passage includes named inlet, outlet, periodic and endwall patches, but endwalls remain **untrimmed at the blade**. It is not yet a watertight fluid volume. The blade itself and the illustrative disk are individually closed. Mechanical disk/cover design, fillets, splitters, vaned diffuser, STEP/CAD solids, central turbine-workbench integration and CFD meshing remain outside this delivery. The standalone impeller app is implemented below.

## Documentation

- [Geometry documentation: walls, angles, thickness and 3D construction](docs/README.md)
- [Implementation record and original repository assessment](impeller_implementation_plan.md)
- [Prioritized next steps](next_steps.md)
- [Approved questionnaire answers](impeller-geometry-answers.json)
- [Meanline snapshot and provenance](examples/README.md)
- [Previous meridional explorer](../mixed_flow/README.md)

## Interactive app

The reusable Dash app is in [turbodash.apps.app_impeller](../../turbodash/apps/app_impeller/). Launch it from the repository root:

```powershell
.venv/Scripts/python.exe development/impeller/app.py --open-browser
```

The equivalent package command is `.venv/Scripts/python.exe -m turbodash.apps.app_impeller`. The default address is [http://127.0.0.1:8052](http://127.0.0.1:8052). Use `--port` for another port and `--config path/to/case.yaml` for another starting configuration; omit `--open-browser` to start only the local server.

The sidebar uses four single-column menus. **Main blade count** and **Include splitter blades** stay above the menus because they control the complete blade row. Enabling splitters reveals **Splitter length fraction**, initially 0.7. One splitter sits halfway between each pair of main blades; the main-blade count remains unchanged, while the displayed-blade slider includes both families.

Splitter length is measured along each section's physical meridional curve. A fraction of 0.7 places its leading edge 30% along the main blade and retains the same trailing-edge station. The splitter follows the main blade's downstream camber, shifted by half a main-blade pitch. Its inherited thickness law is rebuilt over its own shorter length to form a new rounded leading edge. Millimetre inputs retain their physical values; normalized thickness ratios use the splitter's own meridional length. The section projections, 3D view and full-row geometry exports include both families. Splitter settings round-trip through YAML and disabling splitters retains the chosen fraction. The meshing workflow continues to describe the main-blade passage; splitter meshing is not included.

| Menu | Parameters |
| --- | --- |
| **Meridional channel shape** | Inlet radii, outlet radius and width, hub outlet axial position, wall family, separate hub/shroud shape sections, nose, and blade extent |
| **Angle distribution** | Shared angle family and independent Hub/Shroud inputs; spanwise placement contains rake and stacking |
| **Thickness distribution** | Shared thickness family and trailing-edge finish; independent Hub/Shroud inputs with millimetre/normalized specification |
| **Disk backface** | Rim thickness, central backface depth, transition radius and shaft bore |

Angle and thickness parametrization families are shared across every span control. Hub and shroud retain independent numerical values, so their distributions can differ within the same family. Turning interpolation and NACA trailing-edge finish are also shared. Existing files with mixed families adopt the hub's family and finish when opened in the app. Switching sections changes the inspector presentation without changing any geometry. Both distributions remain visible, and clicking a handle selects its section, opens the corresponding menu and highlights the descriptive numerical input throughout the gesture. Numerical input focus highlights the corresponding point. Sliders remain optional.

All geometry views use persistent Three.js plots with consistent navigation and selection. Their appearance follows `set_plot_options`: boxed axes, larger black sans-serif labels matching the app, white control markers with colored outlines, and compact directional arrows. View selectors and Fit share a compact toolbar; descriptive hover titles explain each mouse gesture. The meridional plot shades the actual disk and hub metal in grey. The two upper plots omit hub/shroud legends. The upper blade view displays one actual blade section at the **Spanwise location** slider value, from zero at the hub to one at the shroud. This display selection is independent of the sidebar section being edited. Python evaluates intermediate sections from the completed design cache without rebuilding the blade or disk. The projection selector offers conformal distance versus angular position, meridional distance versus local circumferential position, or X-Y, Y-Z and Z-X orthographic projections. **Displayed blades** repeats the selected section, with a slider from one to the row's total blade count. The local circumferential coordinate uses the local radius times angular displacement from the section's leading edge. View and camera controls do not rebuild geometry.

**Fit** frames the two unwrapped blade charts from minus 10% to 110% of the selected section's coordinate length. Cartesian projections and the meridional view retain equal physical scale. Dragging keeps the current camera; Fit recomputes the limits for the current geometry.

The meridional plot retains both walls, every derived control point, dotted control polygons and the editable nose. Left-drag a wall tangent point to change its Cartesian length; right-drag or Alt-left-drag changes angle at fixed length. The nose tip controls axial length and its adjacent handle controls roundness. New app sessions start with a 90 mm nose and 280 mm tip radius. The [wall and nose note](docs/hub_shroud_parametrization.md) derives all four wall families and the curvature-continuous nose. **Disk backface** contains the mechanical back thickness and bore settings.

The [angle distribution note](docs/angle_distributions.md) gives the equations and control-point definitions. The angle selector has two options: **Turning location and concentration** (the default) and **Free Bezier (five control points)**. The two Bezier endpoint points remain at horizontal coordinates zero and one and move vertically to change inlet/outlet angle. The three interior points show up/down and left/right arrows: left-drag changes the angle ordinate, while right-drag or Alt-left-drag changes the horizontal location independently. Interior coordinates are unrestricted finite values. If a folded control curve has several angle values at one horizontal coordinate, Python evaluates its first forward branch consistently in the plot and geometry. The turning handle retains left-drag for location and right-drag for concentration.

The thickness selector has two options: **Modified NACA** (the default) and **Modified Denton**. NACA exposes four basic inputs: leading-edge radius, maximum thickness, maximum thickness location, and trailing-edge thickness. **Shared trailing edge shape** selects **Cut-off** (the default) or **Rounded** throughout the blade. Its original trailing-edge wedge angle is in **Advanced parametrization**. For a cut-off end, the thickness input describes normal body thickness at the nominal trailing station; the actual cut-face width also depends on the local metal angle. For a rounded end, it describes full normal thickness at the body/cap connection, where its draggable handle is located. The original TurboDash circular cap is appended beyond the body endpoint; at zero wedge it is exactly a semicircle in the conformal plane. The app starts with shroud maximum thickness equal to 80 percent of the hub maximum; both values remain independently editable. Denton retains its shoulder, fullness and rounding controls, with its body thickness exponent grouped directly beside the other inputs. Relevant Denton handles remain visible; the body exponent remains a numerical input. Old Simple impeller inputs are converted directly to NACA with the same four numerical values.

Each section can specify physical dimensions in millimetres or dimensionless ratios to its own meridional blade length. Switching specification preserves the current blade. Later channel edits retain physical dimensions in millimetre mode or retain the ratios in normalized mode. Left-drag the peak handle to change maximum thickness; right-drag or Alt-left-drag changes maximum location. Other handles edit leading radius, trailing thickness, wedge, or the relevant Denton shaping input. The [thickness note](docs/thickness_parametrizations.md) gives the equations, units and code-generated comparison figures.

All parametrization, coordinate sampling and handle-to-parameter calculations run in Python. Continuous dragging updates only the edited plot and sidebar values, without a pause-based debounce. The remaining blade and disk geometry rebuilds when editing finishes. Curves remain editable even when folded, intersecting or physically poor; no shape-feasibility screen gates preview or release.

The current default preserves gradual turning, sets zero trailing-edge rake and allows the leading-edge lean to result from the section wraps. Controls that do not affect the selected rake mode are disabled. Invalid draft inputs retain the last accepted plots and 3D geometry with a visible error; saving YAML is disabled while the draft is invalid or awaiting evaluation. **Load YAML**, **Save YAML** and **Reset example** use the same configuration schema as the script workflow. The 3D camera and display settings remain in place as accepted geometry changes.

Engineering plots update before the independent 3D preview. The preview uses a bounded display mesh and may briefly show the previous accepted design while its update finishes; YAML and STL use the accepted configuration at full export resolution. Chart sampling follows the actual angle/thickness laws. Automatic wall edits preserve the native canvas/history, and unrelated blade edits do not remount the wall editor. See the [workbench verification record](workbench_review/README.md), and the earlier [app speedup report](app_performance/app_timing.html).

The **Hub nose** controls set nose length and tip radius beside the wall settings. **Disk backface** exposes rim thickness, central backface depth, transition radius and the optional bore. The first three inputs have compact meridional plot handles; a derived quintic transition connects the centre to a flat outer annulus. The [disk backface note](docs/disk_backface_parametrization.md) gives the equations and explains the Casey and Robinson reference. New app designs start with rim thickness 1.5% of outlet diameter, central depth 5.5% of outlet diameter and transition radius half the outlet radius; these become independent physical inputs. The bore input is disabled while a rounded nose is present. The Three.js viewer provides perspective 3D and six signed orthographic views: ±XY from ±Z, ±YZ from ±X, and ±ZX from ±Y. Object colors, visibility, opacity, and sampled blade points/grid overlays are available. The tip ends at the final section with a closure patch, without a tip fillet. Separate display normals keep the cap boundary sharp; STL vertices remain welded. Camera and display changes are client-side.

Click **Download full STL** to build, fuse, validate and download the current complete impeller in millimetres. The filename includes its configuration fingerprint. If the design changes during export, the old result is discarded. YAML/STL are blocked during invalid drafts or pending/rejected automatic wall updates. Correcting a compatible draft retries its pending wall geometry automatically.

The rounded-nose/download update passed **205 impeller tests** and seven browser checks, including an actual downloaded STL, saved disk settings, export cancellation after design edits, invalid-input recovery and mobile layout. The browser check and screenshots are in `output/app_stl_checks/`; reproduce with `.venv/Scripts/python.exe development/impeller/check_stl_download.py` while the app is running.

The physical-coordinate workbench regression run passed **455 tests**. Browser checks cover plot coordinates and spacing, client-only axis switching, exact section values, tooltip timing, automatic wall edits, rapid independent edits under delayed responses, YAML round trips, full STL downloads and persistent camera/display state. Records are in [workbench_review](workbench_review/README.md).

With the app running, reproduce the optional browser checks using Playwright and an installed Edge browser:

```powershell
.venv/Scripts/python.exe development/impeller/check_app.py
.venv/Scripts/python.exe development/impeller/check_viewer_controls.py
.venv/Scripts/python.exe development/impeller/check_threejs_workbench.py http://127.0.0.1:8052/
.venv/Scripts/python.exe development/impeller/check_shared_families.py http://127.0.0.1:8052/
```
