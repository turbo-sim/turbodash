# Impeller passage mesh controls

The impeller app uses the [shared Python mesh-control resolver](../../../turbodash/meshing/controls.py), developed in the 2D meshing study. Three primary inputs control reference-mesh resolution: target core element size, first inflation-layer height and maximum inflation growth. Blade spacing, curvature resolution and inflation extent are derived together from the actual midspan blade and passage.

Select **Meshing** beside **Geometry** to show the mesh controls in the left inspector. The two categories are **2D options** (core resolution and blade/splitter inflation) and **3D options** (spanwise resolution and hub/shroud layers). Each has a **Show advanced options** button. Advanced 2D controls cover boundary resolution, inflation-to-core transition, reference algorithms and flow-domain extensions. Advanced 3D controls cover the deformation method and explicit endwall inflation extent. Hiding advanced options keeps their values, following the optimization pane's expert-settings pattern. Generate, Cancel, Download and progress stay below the scrolling controls. Mesh statistics are expandable above the mesh views; display and camera controls stay beside their plots.

Switching workspaces or control sections preserves input values, the selected section and the mounted mesh viewers. These navigation actions do not start a mesh job.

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

The default recombined mesh uses [controlled generation and potential-assisted improvement](potential_assisted_meshing.md), through the isolated ScaMesh development-package API. It caps the core target at four nominal last-layer heights, uses gradual background sizing and improves core orthogonality, neighbor grading and taper after the final topology is built. All boundary and reconstructed inflation coordinates remain fixed. Diagnostics distinguish requested core size from the effective cap and report measured quality before and after optimization.

The advanced controls expose blade/core spacing ratio, passage allowance, outer-normal aspect target, curvature sampling, smoothing and recombination. Auto selects the controlled generation recipe; explicit Gmsh algorithm, recombination and smoothing choices remain overrides. The app no longer presents independent legacy blade/core sizes or a fixed inflation-stack thickness as the normal workflow.

## Splitters and spanwise deformation

Meshing uses the splitter enable and length settings from the geometry editor.
One passage retains the full main-blade pitch, with distinct `blade` and
`splitter` walls when enabled; single-blade jobs retain their `blade` patch.
Both walls receive inflation and their own rounded or cut-off trailing-edge
treatment. Local cut-off size fields are combined, and coordinate transitions
preserve all wall boundaries and their first cell rings.

The reference 2D mesh remains in the conformal chart. Spanwise correspondence
uses normalized physical meridional distance, $\sigma=m/L(\eta)$, for the core
background and wall-body material points. This avoids relative streamwise
rearrangement caused by the changing integral $m'=\int dm/r$ in an impeller.
Each saved section keeps the same topology. A cached residual operator spreads
the remaining displacement through the free core, followed by physical 3D
embedding and hub/shroud redistribution.

The **Spanwise mesh deformation** selector exposes the maintained methods:

| Method | Role |
|---|---|
| Linear elasticity with collar stiffening | Fast alternative; balanced quality/cost in the original benchmark, but failed the additional rounded-edge integration case |
| Mean-value harmonic | Inexpensive reference; larger impeller distortion and volume jumps in the benchmark |
| Linear elasticity with uniform stiffness | Comparison without the smooth stiff region around the collars |
| Graph biharmonic | Good turbine result, but an inverted impeller cell in the benchmark |
| Global thin-plate radial basis functions | Recommended default after the additional rounded-edge integration check; globally supported, with higher dense setup and memory costs |
| Compact Wendland C2 radial basis functions | Three-pitch kernel radius; currently implemented with dense algebra |

Hover over the control label or menu options for the recommendation and
tradeoffs. All choices share the same meridional correspondence and prescribed
collars/cuts. The selected method is included in job identity and saved
diagnostics. There is no automatic substitution or hidden inversion repair if
the selected method fails. The usable reference mesh remains available.

Blade-layer heights remain reference-chart heights, while endwall first
heights are physical normal distances. Final volume validation is performed
after endwall redistribution. The 3D inspector can show saved span layers,
orthogonality, skewness, edge aspect ratio and the maximum adjacent-cell volume
ratio, including periodic and spanwise neighbors. Earlier saved jobs without
the new volume-ratio field remain usable for their original diagnostics.

## Cut-off trailing-edge refinement

**Elements across cut-off trailing edge**, in the advanced reference-mesh controls, sets a minimum cap count: eight by default, or zero to disable the local treatment. The Python API option is `cutoff_resolution`. Rounded trailing edges retain their curvature-based treatment.

The native mesher combines a prescribed cap count, local distance sizing, corner fans and an optional harmonic transition of outer cap rows. CAD boundaries, the complete first cell ring and mesh connectivity stay fixed during that transition; outer inflation spacing can change.

The standalone [cut-off trailing-edge meshing note](cutoff_trailing_edge_meshing.md) contains actual mesh images, area-ratio maps, sizing and displacement equations, measured quality and runtime tradeoffs, verification results and figure-regeneration commands.

## Physical hub and shroud inflation

The app and impeller Python API use physical first-layer heights at the hub and shroud, maximum growth ratios and a minimum total spanwise cell-layer count. Endwall settings are linked by default. Advanced modes prescribe layer count or stack length instead of automatic matching to the core.

The span coordinates vary along the channel, retaining conforming connectivity and the original endwalls. The backend can add layers and reduce numerical growth to satisfy the requested spacing. Reports include achieved vertex-normal and face-normal heights, actual layer counts, stack extents and edge-size ratios.

The standalone [physical endwall inflation note](endwall_inflation.md) derives the normal-height solve, geometric stacks, core-envelope equations, periodic treatment and measured diagnostics, and documents the Python API.

## Native mesh views

Completed 2D references are shared between isolated mesh jobs through an immutable, hash-verified cache. Changing only spanwise deformation, span counts or endwall settings reuses the reference while generating a new 3D volume. Geometry, splitter settings, 2D sizing/algorithm inputs, numerical-library versions and TurboDash/ScaMesh source-policy hashes invalidate reuse. Each job receives independent copies, and the saved manifest reports the cache hit and timings. Invalid or incomplete cache records are ignored; entries expire after 24 hours.

Both 2D views use the app's shared Three.js engineering renderer, including boxed axes, black sans-serif labels, pan, zoom and Fit. Edges are batched into GPU line segments. Triangles and quadrilaterals show their actual saved perimeter edges; no artificial quadrilateral diagonals are drawn.

- **Blade-to-blade mesh:** the saved reference nodes and cells at midspan. The horizontal coordinate can be conformal or physical meridional distance, with either dimensional or normalized limits. The vertical coordinate is angular position. Blade metal is filled grey.
- **Meridional channel mesh:** the actual periodic-boundary nodes of the saved physical spanwise grid, projected into axial position/radius. Before volume mapping finishes, only the endwall outlines are shown. The view includes flow-domain extensions and interfaces and the actual hub/disk metal. It is a projection of the mesh station structure, not every three-dimensional volume-cell edge.

Changing coordinates, camera, or inspection options reads the saved mesh and does not run Gmsh. Results are cached for the current artifacts. A geometry or mesh-input edit clears stale results. A usable reference mesh remains inspectable if the later volume stage fails. The existing three-dimensional VTK inspection view is retained.

## CGNS download

After the volume finishes, **Download CGNS mesh ZIP** includes `impeller.cgns`, native mesh artifacts and `cgns_export.json`. The shared TurboDash exporter writes CGNS 3.4 in ADF format and converts physical coordinates from native millimetres to metres. The saved manifest records the filename, export audit and elapsed export time.

The file contains one `fluid_domain` zone with hexahedra and any residual prisms. Boundary patches retain `blade`, optional `splitter`, `hub`, `shroud`, `inlet`, `outlet`, `periodic_left` and `periodic_right`. Wall patches have the viscous-wall BC type. Reciprocal periodic node maps and rotational transforms about Z are included. Export audits check external-face coverage, connectivity, boundary ranges and periodic correspondence before completing the job.

Import `impeller.cgns` through Fluent's **File → Import → CGNS → Mesh**, or the CGNS mesh importer in CFX-Pre. Set the operating conditions, rotating frame and periodic interface in the solver. CGNS coordinates already use metres. These import routes are documented by Ansys. [Fluent documentation](https://ansyshelp.ansys.com/public/Views/Secured/corp/v261/en/flu_ug/flu_ug_FileImport.html), [CFX-Pre documentation](https://ansyshelp.ansys.com/public/views/secured/corp/v261/en/cfx_pre/BABCCFBE.html)

The completed file is checked through the CGNS reader. Target-solver import remains a subsequent validation step. A reference-only download contains the construction chart and diagnostics when volume generation or export has failed; it is not a physical 2D CFD domain. Generate a fresh mesh after updating the app, since previous native-only job handles are invalidated.

Run the real main-only and main-plus-splitter app-worker/download regressions with `.venv/Scripts/python.exe -m pytest -q tests/test_impeller_cgns.py`. On Windows, use a short temporary root such as `--basetemp=build/cgns_tests` to keep cache staging paths within native path-length limits.

## Verification

The [CFD-readiness validation](../../meshing_controls/industrial_validation/README.md) covers three rounded-edge refinement levels for main-only and main-plus-splitter rows, full-volume quality, physical spacing, native/CGNS reload and controlled reference-cache timing. Its [standalone report](../../meshing_controls/impeller_cfd_readiness_validation.html) contains actual interactive meshes. The results support supervised CFD trials, while local inflation expansion, physical blade-normal spacing and target-solver convergence remain to be qualified.

Run the native mesh browser regression from the repository root:

```powershell
.venv/Scripts/python.exe -B tests/browser_impeller_mesh.py --software-rendering
```

The numerical regressions in `tests/test_impeller_mesh_controls.py` generate actual coarse and refined reference meshes and check periodic correspondence, first-height preservation, boundary counts and measured transition statistics. Scene and client regressions check exact cell edges, saved-artifact loading, stale-result handling and native rendering without Plotly figures.

`tests/test_cutoff_meshing.py` covers four-, eight- and twelve-element caps, thin and thick caps, different outlet angles, rounded and disabled-treatment cases, use without inflation, unchanged first-ring coordinates/connectivity, periodic matching and a full physical-endwall-inflated volume mesh.
