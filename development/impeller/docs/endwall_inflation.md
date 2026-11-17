# Physical endwall inflation

The impeller app and impeller Python API default to physical endwall inflation. The controls are separate from the blade-normal inflation in the reference chart:

| Control | Meaning | Default |
| --- | --- | --- |
| Minimum total spanwise cell layers | Lower bound on the total count, including both endwalls and the core | 25 |
| Hub first-layer height [mm] | Full layer height projected onto the physical hub normal | Automatic |
| Shroud first-layer height [mm] | Independent full layer height at the shroud | Linked to hub |
| Hub/shroud maximum growth ratio | Bounds adjacent column-height changes through the endwalls and core | 1.2 |
| Use the same settings at hub and shroud | Links both complete endwall definitions while retaining the independent stored inputs | Enabled |

An automatic first height is one two-hundredth of the shortest sampled physical mesh-column length. It is a geometric starter setting, not a prescribed turbulence-model wall resolution. An explicit first height stays fixed when the minimum layer count increases. The total number of bounding stations is the actual cell-layer count plus one.

Each endwall also offers an advanced extent definition:

- **Automatic core matching:** derive the endwall extent and the core plateau together.
- **Specify layer count:** keep that many endwall cells, growing from the first height. The stack length follows from the effective growth.
- **Specify stack thickness:** keep a physical length along the mesh column; derive a complete layer count and a growth ratio no greater than the maximum.

The stack length follows the physical column; only its first height is a projection onto the wall normal. These are distinct distances on sheared or curved columns. Incompatible numerical requests, such as a stack shorter than its first layer, are reported as mesh-setting errors. They do not reject or modify the editable geometry.

### Local physical construction

The backend evaluates the geometry-owned, harmonically deformed sections on 65 span samples, also including configured section stations. Piecewise-linear interpolation represents each physical node column $\mathbf X_a(\eta)$. It avoids cubic overshoot between otherwise valid sampled sections and commutes with the rigid periodic rotation. Both original endwalls remain unchanged. Intermediate points are a continuous, sampled approximation of the original sweep; their derivatives may change at source stations. They are not exact intermediate CAD evaluations. Physical first heights and growth are resolved on this same representation, and the final volume still requires validation.

For hub normal $\mathbf n_a$, the first station is found from

$$
\left|\bigl[\mathbf X_a(\eta_1)-\mathbf X_a(0)\bigr]\cdot\mathbf n_a\right|=h_{\mathrm{hub}}.
$$

The shroud uses the corresponding equation from $\eta=1$. Normals are area-weighted normals of the actual endwall mesh faces, joined across the periodic cuts. The requested height is the full first-layer height; it is not a wall-to-cell-centre distance.

The remaining spacing is resolved along the arc length of each column. Let $L$ be the unallocated column length, $a$ and $b$ the heights of its two bordering layers, and $m$ the number of free cells. With $g$ the smaller of the two maximum growth ratios, define

$$
\ell_i=\max\left(a g^{-i},\;b g^{-(m+1-i)}\right),\qquad
u_i=\min\left(a g^i,\;b g^{m+1-i}\right).
$$

The core plateau $c$ is found by bisection so that

$$
h_i=\operatorname{clip}(c,\ell_i,u_i),\qquad \sum_{i=1}^{m}h_i=L.
$$

This bounds size changes at both joins and inside the free region. More cells are added when the requested minimum cannot span a column at the allowed growth. All columns share the same layer topology, but have local station coordinates; a uniform global list of span fractions would not preserve physical first heights along a varying-width channel.

Arc-length intervals and straight mesh-edge lengths differ on curved columns. The resolver measures the resulting edge ratios and can reduce numerical growth further. The report records the achieved edge ratio and whether the requested limit was reached. This is a column-spacing policy, not a guarantee on every volume-cell aspect ratio or neighbouring-cell volume ratio.

### Prescribed stack equations

The normal first height $h_{\mathrm{wall}}$ is converted into a first distance $d_1$ along each physical column by the root solve above. With effective growth $r$, a prescribed stack of $n$ complete cells has

$$
d_j=d_1r^{j-1},\qquad
H_n=d_1\sum_{j=0}^{n-1}r^j
=d_1\frac{r^n-1}{r-1}.
$$

For $r=1$, the limiting expression is $H_n=nd_1$. In layer-count mode, $n$ is specified and the stack length follows. In thickness mode, $H$ is specified. The initial complete-layer count is

$$
n=\max\left(2,\left\lceil
\frac{\log\left[1+H(r_{\max}-1)/d_1\right]}{\log r_{\max}}
\right\rceil\right).
$$

The largest required count is shared across the columns of that endwall. The backend then solves $H_n(r)=H$ on $1\leq r\leq r_{\max}$ for each column. Thus the first height and the prescribed stack length are retained while the effective growth can vary. A request without a complete growing-layer solution is a mesh-setting error, rather than a change to the geometry.

The pinned endwall stacks are removed from the available column length before applying the core-envelope equations. If the stacks contain $n_h$ and $n_s$ cells, the free-core count starts at

$$
m=\max(1,N_{\min}-n_h-n_s),
$$

and increases until the upper envelopes can cover every column. The result therefore uses $N=n_h+m+n_s$ cells and $N+1$ bounding stations. Increasing $N_{\min}$ preserves the specified first heights.

### Normals, periodicity and measured results

Each endwall face contributes its area vector to the adjacent vertices. For vertex $a$, the normal used by the first-height solve is

$$
\mathbf n_a=
\frac{\sum_{f\ni a}\mathbf A_f}{\left\|\sum_{f\ni a}\mathbf A_f\right\|}.
$$

Quadrilateral area vectors use the sum from their two triangles. Normals at paired periodic cuts are joined in a common rotated frame. Slave and master nodes use the same local span coordinates; the original periodic transform is preserved.

The vertex-based target and the full-cell measurement are distinct. For a wall face with unit area normal $\widehat{\mathbf A}_f$, the reported first-cell height is

$$
h_f=\left|\left(\overline{\mathbf X}_{\mathrm{first},f}
-\overline{\mathbf X}_{\mathrm{wall},f}\right)
\cdot\widehat{\mathbf A}_f\right|.
$$

Here each overbar denotes the mean of the corresponding face vertices. This measures full layer thickness, not the distance from the wall to the volume-cell centre. Curved discrete faces can produce a small range around the vertex target, so both measurements are retained.

For an actual default-design regression with reference core size 30 mm, hub first height 0.12 mm, shroud first height 0.18 mm, maximum growth 1.2 and minimum count 25, the resolver used 48 spanwise cell layers. It retained the two first-height targets and reduced numerical growth slightly to keep the measured straight-edge ratio below 1.2. These settings demonstrate the construction; they are not a CFD convergence result.

### Saved diagnostics and API

`endwall_report.json` records the requested settings, total layers, local endwall counts and stack lengths, effective numerical growth, vertex-normal first heights and actual face-normal first-cell heights. Face-based values can differ slightly from vertex-based targets on curved discrete faces. `spanwise_grid.npz` stores the actual XYZ nodes and the local span coordinate of each node. The 3D layer inspector uses logical layer indices, explicitly distinguishing them from physical span fractions.

For the impeller API:

```python
options = {
    "span_layers": 40,  # minimum total cell-layer count
    "endwall_linked": False,
    "endwall_hub_first_height_mm": 0.12,
    "endwall_shroud_first_height_mm": 0.18,
    "endwall_hub_growth": 1.2,
    "endwall_shroud_growth": 1.2,
}
```

The shared native kernel accepts the same capability through `mesh.numerics.endwall_inflation`, using `first_height_hub_mm`, `first_height_shroud_mm`, `growth_hub`, `growth_shroud` and `minimum_layers`. The turbine-row API accepts this mapping as its `endwall_inflation` option. Existing turbine defaults retain their previous span distribution. For explicit comparison, the impeller API also accepts `spanwise_distribution="legacy"`, which uses the former `span_layers` and `span_stretch` law; the app does not expose that older control.

## Verification and implementation

The implementation is `turbodash/meshing/spanwise.py`, called by the shared native volume sweep. It runs only during mesh generation. Geometry editing and drag previews retain their existing behavior. Python owns the grid calculations; the browser draws saved coordinates.

The maintained regressions are `tests/test_endwall_inflation.py`, `tests/test_impeller_endwall_controls.py` and the endwall case in `tests/test_mesh_kernel_port.py`. They cover analytic sheared/curved columns, independent first heights, manual extents, periodic correspondence, real impeller volumes, actual growth and native CGNS export. `tests/browser_impeller_mesh.py` checks the controls and completed grid display.

See [passage mesh controls](meshing.md) for blade-normal reference meshing and [the documentation index](README.md) for the geometry definitions.
