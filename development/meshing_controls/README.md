# TurboDash mesh controls and spanwise deformation

[Open the current spanwise deformation benchmark](spanwise_deformation_benchmark.html).
Generate this standalone report locally using the commands in
[the benchmark instructions](spanwise_benchmark/README.md#reproduce).
Its embedded meshes exceed GitHub's regular per-file upload limit. Source,
frozen reference inputs and numerical findings are versioned here.
Meridional correspondence is the baseline. Two hard geometries compare six
residual deformation algorithms on frozen good 2D meshes, with time, validity,
skewness, orthogonality, aspect ratios and actual neighboring-volume ratios.

## Technical notes

- [Meridional correspondence and the deformation problem it addresses](docs/meridional_mesh_deformation.md).
- [Deformation algorithms, implementation details and benchmark findings](docs/mesh_deformation_algorithms.md).
- [Impeller app integration, verification and remaining phases](docs/impeller_app_integration.md).

## Current content

| Topic | Kept implementation and evidence |
|---|---|
| Fewer dimensional mesh inputs | [Compact controls](../../turbodash/meshing/controls.py): target core size, first blade-layer height and maximum growth; blade spacing and inflation extent are derived together. [Three-geometry reference report](turbomachinery_mesh_explorer.html), `data/` and `tools/` are retained. |
| Physical endwall controls | [Spanwise controls](../../turbodash/meshing/spanwise.py) and [documentation](../impeller/docs/endwall_inflation.md): physical hub/shroud first heights, growth and minimum layer count. Existing app functionality is preserved. |
| Splitter 2D and 3D functionality | [2D prototype](splitter_2d/README.md), [3D prototype](splitter_3d/README.md), native multi-wall meshing, named patches and exports remain. The public impeller app pipeline now includes enabled splitters. |
| Meridional deformation baseline | [Native mapping](../../turbodash/meshing/meridional.py), [method library](../../turbodash/meshing/deformation.py) and [elastic operator](../../turbodash/meshing/residual_elasticity.py). Core, wall material positions and cuts use consistent normalized meridional correspondence. The app exposes the six residual methods with a recommended default. |
| Current algorithm comparison | [One benchmark](spanwise_benchmark/README.md): twisted impulse-like/reaction-like turbine and centrifugal impeller with splitter; harmonic, two elastic variants, graph biharmonic and two RBF variants. |
| Potential alignment and 2D optimization | The [thin ScaMesh adapter](../../turbodash/meshing/kernel/meshing/assisted.py) remains part of the current 2D mesher. Research is owned by ScaMesh separately; the old TurboDash optimization-comparison studies were removed. |

## Cleanup

The superseded `span_deformation_study/`, `global_deformation_study/` and
`potential_reference_study/` directories were removed, including old correction
and optimization experiments, screens, reports and their local trial checks.
The accepted impeller reference and reusable winning correspondence were
retained in the new benchmark/native source before deletion. No ScaMesh files
or unrelated application edits were changed.

The compact-control and splitter reports are retained as earlier capability
evidence. They predate the accepted meridional baseline. Use the new benchmark
for current deformation conclusions; the splitter 3D driver now regenerates
with the accepted mapping.

Production geometry/mesh regression tests remain. The current benchmark keeps
only focused numerical contracts for its algorithms and field ordering.
