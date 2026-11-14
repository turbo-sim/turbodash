# Impeller passage mesh controls

The impeller app uses the [shared Python mesh-control resolver](../../../turbodash/meshing/controls.py), developed in the 2D meshing study. Three primary inputs control reference-mesh resolution: target core element size, first inflation-layer height and maximum inflation growth. Blade spacing, curvature resolution and inflation extent are derived together from the actual midspan blade and passage.

## Coordinates and units

The reference mesh is generated in the dimensional conformal chart

$$
\mathbf q=(-R_{\mathrm{ref}}\theta,-R_{\mathrm{ref}}m'),
$$

where $R_{\mathrm{ref}}$ is the midspan radius at half the conformal blade length. Reference-chart coordinates and mesh inputs use millimetres. A normal height in this chart is not a prescribed physical wall-normal height everywhere on the three-dimensional blade: the stream-surface mapping changes local lengths.

The same reference connectivity is deformed through the spanwise sections. Physical hub/shroud inflation and a minimum spanwise cell-layer count control the sweep independently of the reference mesh along the blade.

## Primary controls and defaults

| App control | Meaning | Automatic default |
| --- | --- | --- |
| Target core element size | Desired spacing away from the blade inflation stack | The smaller of midspan conformal chord divided by eight and blade pitch divided by four |
| First inflation layer height | First blade-normal height in the reference chart | Target core size divided by 125 |
| Maximum inflation growth ratio | Upper limit on successive nominal layer-height ratios | 1.2 |

With conformal chord $C=R_{\mathrm{ref}}m'_{\mathrm{blade}}$ and blade pitch $P=2\pi R_{\mathrm{ref}}/N$, the default size and first height are

$$
h_c=\min(C/8,P/4),\qquad h_1=h_c/125.
$$

Blank size and height fields retain these automatic defaults. Their values are resolved for the geometry submitted for meshing. An explicit first height remains fixed when target core size changes.

For the current default design, these rules give a target core size of approximately **15.67 mm** and a first height of **0.1253 mm** in the reference chart. These are starter settings, not a mesh-convergence result or a physical boundary-layer prescription. For a refinement study, reduce target size and first height together while keeping the geometry and other policies fixed.

## Derived blade spacing and inflation extent

The initial blade tangential size is one quarter of target core size. Automatic curvature resolution increases as target size decreases. For the impeller's sampled profile, the resolver uses $C_q$, the larger of the two coordinate extents of the transferred blade in the reference chart:

$$
h_{s,\mathrm{requested}}=0.25h_c,\qquad
N_\kappa=\left\lceil\frac{50C_q}{8h_c}\right\rceil.
$$

At a sampled blade curvature $\kappa$, the tangential estimate is

$$
h_t=\min\left(h_{s,\mathrm{requested}},\frac{2\pi}{N_\kappa|\kappa|}\right).
$$

The second term is unrestricted at zero curvature. The resolver targets the arc-length-weighted median tangential estimate when choosing the last inflation height. A sampled passage allowance limits the total stack extent; this adjusts mesh settings without changing or rejecting the editable geometry.

For nominal growth $g$ and $n$ complete layers, the geometric-series heights are

$$
h_j=h_1g^{j-1},\qquad
H_n=h_1\frac{g^n-1}{g-1}.
$$

The actual growth can be lower than the requested maximum in finely resolved rounded fans. After resolving the normal stack, blade spacing is also capped at twice its nominal last-layer height:

$$
h_s=\min(h_{s,\mathrm{requested}},2h_n).
$$

This coupling avoids handing very long, thin outer inflation cells directly to the core when the stack cannot reach its initial target. It retains the requested first height and resolved normal extent. The core-size transition starts at the inflation front.

These rules improve the transition but do not guarantee equal cell areas, a fixed number of elements along the blade, or a bound on every neighboring-cell area ratio. Gmsh may truncate local columns, and curvature changes offset-edge lengths. Saved diagnostics record the achieved boundary-element count, effective growth, derived stack, and measured area-ratio distributions.

The advanced controls expose blade/core spacing ratio, passage allowance, outer-normal aspect target, curvature sampling, smoothing and recombination. Automatic algorithm selection can compare measured reference-mesh quality; a specific Gmsh algorithm can also be selected. The app no longer presents independent legacy blade/core sizes or a fixed inflation-stack thickness as the normal workflow.

## Physical hub and shroud inflation

The app and impeller Python API use physical first-layer heights at the hub and shroud, maximum growth ratios and a minimum total spanwise cell-layer count. Endwall settings are linked by default. Advanced modes prescribe layer count or stack length instead of automatic matching to the core.

The span coordinates vary along the channel, retaining conforming connectivity and the original endwalls. The backend can add layers and reduce numerical growth to satisfy the requested spacing. Reports include achieved vertex-normal and face-normal heights, actual layer counts, stack extents and edge-size ratios.

The standalone [physical endwall inflation note](endwall_inflation.md) derives the normal-height solve, geometric stacks, core-envelope equations, periodic treatment and measured diagnostics, and documents the Python API.

## Native mesh views

Both 2D views use the app's shared Three.js engineering renderer, including boxed axes, black sans-serif labels, pan, zoom and Fit. Edges are batched into GPU line segments. Triangles and quadrilaterals show their actual saved perimeter edges; no artificial quadrilateral diagonals are drawn.

- **Blade-to-blade mesh:** the saved reference nodes and cells at midspan. The horizontal coordinate can be conformal or physical meridional distance, with either dimensional or normalized limits. The vertical coordinate is angular position. Blade metal is filled grey.
- **Meridional channel mesh:** the actual periodic-boundary nodes of the saved physical spanwise grid, projected into axial position/radius. Before volume mapping finishes, only the endwall outlines are shown. The view includes flow-domain extensions and interfaces and the actual hub/disk metal. It is a projection of the mesh station structure, not every three-dimensional volume-cell edge.

Changing coordinates, camera, or inspection options reads the saved mesh and does not run Gmsh. Results are cached for the current artifacts. A geometry or mesh-input edit clears stale results. A usable reference mesh remains inspectable if the later volume stage fails. The existing three-dimensional VTK inspection view is retained.

## Verification

Run the native mesh browser regression from the repository root:

```powershell
.venv/Scripts/python.exe -B tests/browser_impeller_mesh.py --software-rendering
```

The numerical regressions in `tests/test_impeller_mesh_controls.py` generate actual coarse and refined reference meshes and check periodic correspondence, first-height preservation, boundary counts and measured transition statistics. Scene and client regressions check exact cell edges, saved-artifact loading, stale-result handling and native rendering without Plotly figures.
