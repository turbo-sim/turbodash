# Meshing cut-off trailing edges

A cut-off trailing edge closes the two blade sides with a straight cap in the conformal plane. Curvature-based sizing resolves a rounded edge naturally, but a straight cap has zero curvature. In the default impeller, this previously left only two elements across the trailing-edge thickness and a coarse corner transition.

The mesher now prescribes a minimum cap resolution, refines the surrounding region, uses corner fans and can spread the outer cap-inflation rows into a smoother transition. The cap remains straight. The mesh-coordinate transition preserves the CAD boundaries, every vertex of the first cell ring and the original connectivity. The same reference mesh then passes through the normal three-dimensional deformation and [physical endwall-inflation](endwall_inflation.md) stages.

## App and Python controls

In the Meshing tab, open the advanced reference-mesh controls and set **Elements across cut-off trailing edge**.

| Setting | Meaning |
| --- | --- |
| 8, the default | Request at least eight elements across the straight cap |
| Another positive integer, up to 64 | Change the minimum cap resolution; finer global blade spacing can require more |
| 0 | Disable the cap-specific refinement and transition |

The Python API option is `cutoff_resolution`. It applies to the straight cap of a Modified NACA cut-off section. Rounded trailing edges keep their existing curvature treatment. It does not change the geometry-editing preview or its parameters; these calculations run when generating a mesh.

```python
from turbodash.geometry.impeller.meshing import generate_mesh

manifest = generate_mesh(config, output_directory, options={"cutoff_resolution": 8})
```

Target core size, first blade-inflation height and maximum growth retain their meanings. The cap count is an additional local resolution control. See [passage mesh controls](meshing.md) for their defaults and coupling.

## Actual reference meshes

![Actual cell edges for previous sizing, local cap refinement, and refinement with the transition](../parametrization_figures/cutoff_mesh_comparison.svg)

*Figure 1. Three Gmsh reference meshes of the same blade and passage. Blue marks the unchanged straight cap; grey fill is blade metal. All panels use the same scale. Distances are measured from the cap centre along its tangent and downstream normal, divided by its width. Only genuine triangle and quadrilateral perimeter edges are drawn.*

The left panel uses the previous sizing policy. The middle adds eight cap elements, nearby refinement and corner fans, but skips coordinate spreading. Its narrow cap stack ends abruptly. The right applies the local transition, spreading outer rows while leaving the first ring fixed. This is a mesh-coordinate adjustment within the existing fluid surface; a separate partitioned CAD wake block is not constructed.

## Reference coordinates and dimensions

The two-dimensional reference mesh uses the dimensional conformal chart

$$
\mathbf q=(-R_{\mathrm{ref}}\theta,-R_{\mathrm{ref}}m'),
$$

where $m'$ is conformal meridional distance, $\theta$ is angular position and $R_{\mathrm{ref}}$ is the reference radius. Chart coordinates and sizing inputs use millimetres. A normal distance in this chart does not prescribe the same physical blade-normal distance everywhere after mapping to three dimensions.

For cap endpoints $\mathbf q_0,\mathbf q_1$, define its width, centre, tangent and outward normal:

$$
t=\|\mathbf q_1-\mathbf q_0\|,\qquad
\mathbf c=\frac{\mathbf q_0+\mathbf q_1}{2},\qquad
\mathbf e_t=\frac{\mathbf q_1-\mathbf q_0}{t},\qquad
\mathbf e_n=s\begin{bmatrix}e_{t,2}\\-e_{t,1}\end{bmatrix}.
$$

Here $s$ is the sign of the closed blade contour's signed area. Local coordinates are $x=(\mathbf q-\mathbf c)\cdot\mathbf e_n$ downstream and $y=(\mathbf q-\mathbf c)\cdot\mathbf e_t$ tangentially. The figures plot $y/t$ horizontally and $x/t$ vertically, with downstream pointing downwards.

## Cap sizing and corner fans

Let $N$ be the requested cap count, $h_s$ the resolved blade spacing and $h_c$ the core size. The prescribed count and nearby size are

$$
N_{\mathrm{cap}}=\max\left(N,\left\lceil t/h_s\right\rceil\right),\qquad
h_{\mathrm{cap}}=\min(h_s,t/N).
$$

Gmsh receives $N_{\mathrm{cap}}+1$ transfinite nodes on the existing cap. A Distance/Threshold field, with distance $d$ to the cap, supplies

$$
h(d)=\begin{cases}
h_{\mathrm{cap}}, & d\le t,\\
h_{\mathrm{cap}}+(h_c-h_{\mathrm{cap}})\dfrac{d-t}{5t}, & t<d<6t,\\
h_c, & d\ge 6t.
\end{cases}
$$

This field combines with the existing blade, curvature and inflation-front restrictions. It refines the cap and nearby blade sides without changing their geometry.

The initial number of fan sectors at each corner is

$$
F=\max\left(2,\min\left(4,\left\lceil N/2\right\rceil\right)\right).
$$

The default therefore uses four sectors per corner. If a surface-meshing attempt fails, the kernel tries the unique sequence $F,3,5,6,8,0$; zero removes the explicit fan specification. The selected Gmsh surface algorithm and fan attempts are recorded. In the tested thicker-cap case, three sectors recovered a mesh after four sectors produced inconsistent topology.

## Local transition equations

Let $h_1$ be the first nominal blade-inflation height and $H$ the total nominal stack thickness. Within the cap strip, the trial displacement is tangential:

$$
\mathbf u(x,y)=a\,y\frac{x-h_1}{t}\mathbf e_t,
\qquad h_1<x\le H,\quad |y|\le t/2.
$$

In the implementation, cap-strip driver nodes start beyond $1.01h_1$, with small numerical tolerances at the strip boundary. Protected nodes override this prescription. Every boundary node and every vertex of a cell touching any boundary stays exactly fixed, as do nodes farther than $\max(8t,2H)$ from the cap centre. Thus the first ring does not move, even at the corners. Outer inflation spacing can change.

The remaining free nodes follow a harmonic displacement using positive mean-value adjacency weights $W$. With $L=\operatorname{diag}(W\mathbf1)-W$, free-node indices $f$ and prescribed-node indices $c$,

$$
L_{ff}\mathbf u_f=-L_{fc}\mathbf u_c.
$$

The kernel tries $a=0.2,0.4,0.6,0.8,1.0$, retaining the original coordinates if no trial improves the measured score. Connectivity is unchanged. Without blade inflation, only cap sizing and local refinement apply.

## Measured quality and candidate selection

For adjacent cell areas $A_i,A_j$, define the symmetric jump

$$
J_{ij}=\max\left(\frac{A_i}{A_j},\frac{A_j}{A_i}\right).
$$

![Actual cells coloured by their largest area ratio with a neighboring cell](../parametrization_figures/cutoff_mesh_area_ratios.svg)

*Figure 2. Each cell is coloured by its largest area ratio with an edge-sharing neighbor. The logarithmic colour scale is identical in all panels; brighter cells indicate larger changes. The map covers the full rectangular zoom. Numerical local statistics below use a circular neighborhood of radius three cap widths, including adjacent pairs touching that neighborhood.*

Equiangle skewness for a cell with $n$ vertices is

$$
S=\max\left(
\frac{\phi_{\max}-\phi_0}{\pi-\phi_0},
\frac{\phi_0-\phi_{\min}}{\phi_0}
\right),\qquad \phi_0=\frac{(n-2)\pi}{n}.
$$

Zero is ideal. The transition measurements use cells within radius $\max(3t,3h_1)$ of the cap centre and adjacent pairs touching that set. A candidate improves the score

$$
C=\log J_{\max}+2S_{\max}.
$$

It must also retain positive cell corner determinants, avoid increasing the initial maximum area jump and meet these skewness limits:

$$
S_{\max}\le\max(0.75,S_{\max,0}+0.03),\qquad
S_{\mathrm{global},\max}\le\max(0.85,S_{\mathrm{global},\max,0}+0.02).
$$

The subscript zero denotes the mesh before coordinate movement. These are mesh-displacement selection rules. They do not restrict editable blade or channel geometry.

## Results and cost

The recorded default example uses a cap width of approximately **2.2474 mm**, a target core size of **15.67 mm**, a first reference-chart height of **0.1253 mm** and a nominal inflation stack of **6.73 mm**. The complete geometry, resolved controls, Gmsh version and numerical measurements are saved in the [reference JSON](../parametrization_figures/cutoff_mesh_reference.json).

| Measurement | Previous sizing | Local refinement | Refinement and transition |
| --- | ---: | ---: | ---: |
| Cap elements | 2 | 8 | 8 |
| Reference cells | 9,752 | 17,283 | 17,277 |
| Local 95th-percentile skewness | 0.591 | 0.163 | 0.295 |
| Local maximum skewness | 0.656 | 0.675 | 0.675 |
| Largest local neighboring-area ratio | 4.35 | 11.57 | 8.34 |
| Reference generation [s] | 7.76 | 20.40 | 19.09 |

The coordinate transition itself took approximately **1.20 s** in this measurement with Gmsh **4.15.2**. End-to-end single-run timings include Gmsh algorithm selection and vary between runs; the table does not imply that adding the transition is faster than omitting it. Added cap resolution increased the reference cell count by approximately **77%**. The full volume also gains cells because it reuses this topology across the span. Independent Gmsh runs can also produce slightly different core cell counts.

Refinement improves typical local skewness and resolves the cap, but its worst area jump is larger than in the coarse two-element mesh. The transition reduces that refined-mesh jump by approximately **28%**, at the cost of a higher skewness percentile than refinement alone. It does not improve every quality measure.

The table recomputes the spatial neighborhood for each final mesh. The production candidate selector instead keeps the cells identified before displacement, so moving a cell across the circle does not change its comparison sample. In this example, that fixed-cell report records an area-jump reduction from **11.57 to 9.31**, approximately **20%**. Both measurements are retained in the reference JSON.

## Verification and limits

The implementation was checked with four, eight and twelve cap elements, thinner and thicker caps, outlet metal angles of minus 15 and minus 50 degrees, rounded caps, disabled treatment and disabled blade inflation. Tests compare first-ring coordinates and connectivity exactly before and after movement and verify periodic matching.

A coarser full-volume smoke case produced 410,208 hexahedra and 4,032 prisms over 48 spanwise cell layers, with positive minimum Jacobian and periodic mismatch below $10^{-11}$ mm. Independent physical hub/shroud first heights of 0.12/0.18 mm were preserved to approximately $10^{-10}$ mm. These are smoke-test settings, separate from the default reference comparison above. The recorded validation comprised 67 numerical/app tests and 28 browser checks, including repeated mesh generation, stale results, saved-grid display and geometry dragging.

At the sharper minus-50-degree outlet, the largest local area ratio remained approximately 40. The fixed first ring also retains its original corner-angle defects. This method is a useful local transition, not a guarantee of uniform cells or a flow-converged mesh.

The next assessment should compare flow-solution convergence at four, eight and twelve cap elements while refining core size and first height consistently. If the remaining corner defects materially affect the solution, a dedicated structured wake block would offer greater control, with a more involved topology and spanwise-deformation integration.

## Reproducing the figures

From the repository root:

```powershell
.venv/Scripts/python.exe -B development/impeller/generate_cutoff_mesh_figures.py --regenerate
```

The script rebuilds the three reference meshes with the frozen geometry inputs in the reference JSON, updates its numerical results and writes the SVGs beside that JSON. Actual mesh arrays and PNG previews go into the ignored `development/impeller/output/cutoff_mesh_note/` directory. Running without `--regenerate` reuses those saved arrays when present. The middle comparison temporarily skips coordinate movement in the script's own process; it does not change production source files or the normal app policy.

The implementation is in [the native cut-off treatment](../../../turbodash/meshing/kernel/meshing/cutoff.py) and [the impeller mesh adapter](../../../turbodash/geometry/impeller/meshing.py). It uses [Gmsh mesh-size fields and boundary-layer controls](https://gmsh.info/doc/texinfo/gmsh.html#Gmsh-mesh-size-fields).
