# Centrifugal impeller geometry

This directory contains the app launcher, example inputs, geometry notes, figure generators and export tools. The reusable implementation lives in [turbodash.apps.app_impeller](../../turbodash/apps/app_impeller/) and [turbodash.geometry.impeller](../../turbodash/geometry/impeller/). The launcher imports that implementation directly.

## Launch the app

From the repository root in the existing environment:

```powershell
.venv/Scripts/python.exe development/impeller/app.py --open-browser
```

The default address is `http://127.0.0.1:8052`. Use `--port` for another port or `--config path/to/design.yaml` to load saved inputs. Omit `--open-browser` to run only the server. The equivalent package command is `python -m turbodash.apps.app_impeller`.

Restart an already running server after updating the Python or browser assets. Save an edited design as YAML before reloading its browser tab.

## Edit the geometry

Main blade count and optional splitter controls sit above four design menus:

- **Meridional channel shape:** inlet and outlet dimensions, hub and shroud curves, and the hub nose. Wall options are elliptic arcs, four-point Bezier, quintic Bezier, and the custom Bezier with bow.
- **Angle distribution:** turning location/concentration or five-point Bezier. Hub and shroud share the family and retain independent numerical inputs.
- **Thickness distribution:** Modified NACA or Modified Denton. NACA offers cut-off or circular rounded trailing edges. Thickness can use millimetres or ratios to local meridional blade length.
- **Disk backface:** rim thickness, central backface depth and transition radius define the smooth derived profile.

Plot handles highlight their corresponding sidebar inputs. Each mouse button controls one degree of freedom; right-drag or Alt-left-drag selects the alternate direction or angular adjustment. During a drag, Python previews the edited plot and updates its inputs. The other plots and 3D geometry rebuild after release. Bulging, folded and intersecting shapes remain editable; only mathematical-domain and numerical handling is retained.

The engineering plots use Three.js with boxed axes, compact directional handles and grey hub/disk fill. The blade view shows one continuously selected span and supports conformal charts, local circumferential coordinates, Cartesian projections and a displayed-blade slider. The independent 3D update preserves camera and display choices while the engineering curves appear first.

One splitter sits halfway between each pair of main blades. Its length fraction refers to local physical meridional blade length. Splitters inherit downstream camber and section laws; splitter meshing remains outside the current feature scope.

## Mesh the passage

The Meshing tab uses the [shared mesh-control resolver](../../turbodash/meshing/controls.py): target core element size, first blade-inflation height and maximum growth. Automatic defaults use the actual midspan chord and blade pitch. Blade spacing, curvature resolution and inflation extent are derived together. Separate physical hub/shroud first heights, maximum spanwise growth and a minimum cell-layer count control the volume sweep. Linked endwall settings are the default; advanced controls specify layer count or stack length instead of automatic core matching. The saved result reports the actual layer count, measured endwall spacing and achieved growth.

The blade-to-blade and meridional mesh views use the same Three.js engineering renderer as the geometry plots. They display actual saved cell edges and projected mesh stations, with no Plotly figures. Changing view coordinates or camera does not regenerate the mesh. Three-dimensional inspection retains the existing VTK renderer. See [passage mesh controls](docs/meshing.md) for units, default equations and transition behavior.

## Parametrization notes and figures

The [documentation index](docs/README.md) links the standalone mathematical descriptions:

- [Hub, shroud and nose](docs/hub_shroud_parametrization.md)
- [Metal-angle distributions](docs/angle_distributions.md)
- [Thickness parametrizations](docs/thickness_parametrizations.md)
- [Construction of the 3D blades](docs/blade_construction.md)
- [Disk backface](docs/disk_backface_parametrization.md)

Engineering SVGs and their numerical inputs are in [parametrization_figures](parametrization_figures/). Regenerate them from the actual Python implementation:

```powershell
.venv/Scripts/python.exe development/impeller/generate_parametrization_figures.py
.venv/Scripts/python.exe development/impeller/generate_nose_figure.py
.venv/Scripts/python.exe development/impeller/generate_metal_angle_figure.py
.venv/Scripts/python.exe development/impeller/generate_thickness_figures.py
.venv/Scripts/python.exe development/impeller/generate_blade_construction_figure.py
.venv/Scripts/python.exe development/impeller/generate_disk_backface_figure.py
```

The [example provenance](examples/README.md), [approved geometry brief](impeller-geometry-answers.json), and [historical derivations](impeller_geometry_theory.md) retain the origin of the seed design. Use the standalone notes above for the current parameter definitions.

## Python API and exports

Use YAML saved from the app to reproduce an edited design:

```python
from turbodash.geometry.impeller import build_impeller, export_geometry, load_config

config = load_config('saved_design.yaml')
geometry = build_impeller(config)
section = geometry.section(0.5)
manifest = export_geometry(geometry, 'development/impeller/output/my_design')
```

The default example and rake/section comparisons can also be generated directly:

```powershell
.venv/Scripts/python.exe development/impeller/generate_impeller.py
.venv/Scripts/python.exe development/impeller/generate_impeller.py --config saved_design.yaml --output development/impeller/output/my_design
.venv/Scripts/python.exe development/impeller/compare_rake.py --export
.venv/Scripts/python.exe development/impeller/compare_sections.py --export
```

Exports include an offline Three.js report, geometry arrays, section CSV, resolved YAML, engineering figures and separate blade/row/disk STL surfaces. Engineering STL coordinates are metres. The optional fused printable STL uses millimetres:

```powershell
.venv/Scripts/python.exe development/impeller/generate_impeller.py --config saved_design.yaml --printable --no-html
```

Printable export requires the optional `print` dependency group. HTML generation reads pinned Three.js assets from the companion nurbspy checkout and the orientation cube from the meshing renderer; the resulting report embeds its assets. Use `--no-html` for exports without those browser assets. The geometry kernel itself uses NumPy/SciPy and does not depend on a browser renderer.

Treat evaluated geometry as a snapshot: edit the configuration and rebuild before sampling or exporting it. The app exports the current accepted configuration. Display sampling is bounded independently of full export resolution.

## Verification and timing

Run the maintained browser regression; it starts and closes an isolated temporary server and browser:

```powershell
.venv/Scripts/python.exe -B tests/browser_impeller_workbench.py --software-rendering
```

It checks Python-backed left/right drags, release-only rebuilding, section families, span/projection/blade-count/camera persistence, nose controls, undo/redo, splitters, idle mesh updates and shader reuse. JSON evidence and screenshots go to the ignored `output/workbench_checks/` folder. Run `tests/browser_impeller_mesh.py --software-rendering` for the native mesh workflow, coordinate views, camera persistence and stale/partial-result behavior. Focused offline-report, display and backface checks remain available in the corresponding `check_*.py` tools.

Time real current API updates, with and without splitters:

```powershell
.venv/Scripts/python.exe -B development/impeller/benchmark_current.py --repeats 21
```

The benchmark records unique edits, raw samples, effective inputs, sampling grids, environment and source hashes under ignored `output/performance/`. It excludes imports, plotting, disk construction and exports from the geometry timer. [Current responsiveness results](performance.md) distinguish API, engineering-view and complete 3D refresh timings.

The [immutable reference workflow](benchmark/README.md) retains the archived original implementation and nine frozen designs. Its source-hash guard deliberately detects changes to pinned scalar dependencies; ordinary verification never regenerates those fixtures.

A focused automated regression selection is:

```powershell
.venv/Scripts/python.exe -B -m pytest tests/test_impeller_app.py tests/test_impeller_client_transactions.py tests/test_impeller_cache_transport.py tests/test_impeller_prepared_section_laws.py tests/test_impeller_geometry_renderer.py tests/test_impeller_meshing_jobs.py tests/test_impeller_meshing_view.py -q
```

Generated outputs and profiling captures belong under `output/`; application and kernel regression tests belong under `tests/`.
