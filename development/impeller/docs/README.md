# Impeller geometry documentation

The impeller geometry is defined in four stages: the hub and shroud form the meridional channel, the metal-angle law determines each section's camber, the thickness law creates its two sides, and the stream-surface mapping places those sides in three dimensions.

| Note | Contents |
| --- | --- |
| [Hub, shroud and nose parametrization](hub_shroud_parametrization.md) | Common station dimensions; elliptic, cubic, quintic and bow wall curves; nose length, roundness and curvature continuity |
| [Metal-angle distributions](angle_distributions.md) | Turning location/concentration and five-point Bezier laws; control-point equations, parameters and gestures |
| [Blade thickness parametrizations](thickness_parametrizations.md) | Modified NACA and Modified Denton; physical and normalized dimensions; cut-off and rounded NACA trailing edges |
| [Construction of the 3D blades](blade_construction.md) | Meridional and conformal coordinates; camber integration, thickness offsets, spanwise interpolation, rake, periodic copies and splitter blades |
| [Disk backface parametrization](disk_backface_parametrization.md) | Rim thickness, central backface depth and transition radius; derived smooth profile and plot handles |
| [Passage mesh controls](meshing.md) | Main/splitter meshing, selectable meridional deformation, blade and physical endwall inflation, cap treatment, automatic layer counts, units and saved-mesh diagnostics |
| [Controlled generation and potential-assisted meshing](potential_assisted_meshing.md) | Default 2D generation recipe, shared ScaMesh API, periodic potential guide, protected inflation and quality optimization |
| [Physical endwall inflation](endwall_inflation.md) | Hub/shroud first-height equations, geometric stacks, core matching, local span coordinates and measured physical spacing |
| [Cut-off trailing-edge meshing](cutoff_trailing_edge_meshing.md) | Actual mesh comparisons and area-ratio maps; cap sizing, corner fans, harmonic transition, cost and limitations |

Read the notes in this order for the complete construction. Each note defines its own coordinates, inputs and equations and can also be read independently. The [workflow README](../README.md) gives launch, editing and export commands.

The technical SVG figures are generated from the Python geometry implementation. Run these commands from the repository root; the generators remain in the parent directory:

```powershell
.venv/Scripts/python.exe development/impeller/generate_parametrization_figures.py
.venv/Scripts/python.exe development/impeller/generate_nose_figure.py
.venv/Scripts/python.exe development/impeller/generate_metal_angle_figure.py
.venv/Scripts/python.exe development/impeller/generate_thickness_figures.py
.venv/Scripts/python.exe development/impeller/generate_blade_construction_figure.py
.venv/Scripts/python.exe -B development/impeller/generate_cutoff_mesh_figures.py --regenerate
```

SVGs and numerical reference inputs are stored in [parametrization_figures](../parametrization_figures/). PNG previews are written to the ignored output directory.
