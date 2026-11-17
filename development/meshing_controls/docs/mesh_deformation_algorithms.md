# Mesh deformation algorithms on the meridional baseline

The benchmark compares six ways to propagate a prescribed displacement through
the free core of a passage mesh. Every method starts with the same
[meridional correspondence](meridional_mesh_deformation.md), reference mesh and
target boundaries. The strongest general candidate in the two tested cases is
**linear elasticity with a smooth stiff region around the inflation collars**.
Graph biharmonic performs better on the turbine but inverts an impeller cell.

App-integration update: the additional rounded-edge Denton example inverted
free-core cells with the elastic candidates, while global thin-plate RBF passed
the section and final 3D checks without repair. The app therefore recommends
thin-plate RBF by default, with elasticity available as the cheaper option.
The two-case tables below retain their original measured settings and findings.

The [standalone HTML report](../spanwise_deformation_benchmark.html) contains
the actual meshes, quality fields and complete records. This note explains the
operators, their costs and how to interpret that comparison.

## 1. The common problem

At a target span $\eta$, the meridional transport supplies a background
$\mathbf q^{\mathrm{bg}}$ and exact prescribed targets
$\mathbf q^{\mathrm{target}}$ for both blade families and the passage cuts.
The residual boundary displacement is

$$
\mathbf d_B=\mathbf q_B^{\mathrm{target}}-\mathbf q_B^{\mathrm{bg}}.
$$

$B$ includes all protected inflation-collar nodes, both periodic cuts, the inlet
and the outlet. $F$ contains the remaining free core. Each method computes
$\mathbf d_F$ and returns

$$
\mathbf q_F^\eta=\mathbf q_F^{\mathrm{bg}}+\mathbf d_F,
\qquad
\mathbf q_B^\eta=\mathbf q_B^{\mathrm{target}}.
$$

All operators are built in the reference 2D chart and cached across span. The
resulting sections are embedded in physical 3D and assembled into volumes for
quality analysis. This is a comparison of section-based transport methods; the
elasticity operator is a 2D plane-strain operator, not a full-volume 3D solve.

The comparison holds the following choices fixed:

- Frozen 2D topology, source coordinates and inflation inputs.
- Main-blade/splitter ownership, complete collar targets and passage boundaries.
- Seventeen identical span fractions for both cases, with tanh stretch 1.5.
- Direct transport from the reference section to each span station.
- No iterative mesh-quality optimization, remeshing or inversion repair.

Virtual diagonals are used to construct some operators on quads. They do not
change the saved quadrilateral connectivity or introduce extra volume cells.

## 2. Mean-value harmonic extension

**Benchmark key:** `harmonic`.

Positive mean-value weights are constructed from a virtual triangulation of
the reference mixed-cell mesh. With adjacency $W$ and row-sum matrix $D$, form
$K=D-W$. The free displacement satisfies

$$
K_{FF}\mathbf d_F=-K_{FB}\mathbf d_B.
$$

The same scalar operator is applied separately to the two displacement
components. At an interior node the resulting displacement is a weighted
average of its neighbors. The implementation uses mean-value weights for their
affine precision on irregular meshes; they should not be confused with a
uniform or inverse-edge-length stencil. The operator is solved with sparse LU.

This is the cheapest tested option. Although its stencil is local, solving
the coupled system transmits boundary motion through the whole connected core.
It has no user-selected support radius. Its averaging behavior does not
explicitly penalize cell compression, shear or neighboring-volume jumps, and a
smooth displacement field alone does not guarantee good cells.

## 3. Linear elasticity: uniform and collar-stiffened

**Benchmark keys:** `elastic_uniform` and `elastic`.

The residual displacement is treated as the deformation of a fictitious
elastic sheet. The equilibrium equations use

$$
\nabla\cdot\boldsymbol\tau=0,\qquad
\boldsymbol\tau=2\mu\boldsymbol\varepsilon
+\lambda\operatorname{tr}(\boldsymbol\varepsilon)I,
\qquad
\boldsymbol\varepsilon=\tfrac12
\left(\nabla\mathbf d+\nabla\mathbf d^T\right),
$$

with plane-strain Lamé coefficients

$$
\mu=\frac{E}{2(1+\nu)},\qquad
\lambda=\frac{E\nu}{(1+\nu)(1-2\nu)}.
$$

The two displacement components are coupled. The finite-element system uses
linear triangular elements, obtained by splitting reference quads along
diagonal $(0,2)$. It is assembled once and solved using a cached sparse LU
factorization. Both variants use $\nu=0.45$, which penalizes area compression
more strongly than a smaller Poisson ratio. These are numerical stiffness
parameters, not physical blade-material properties.

### Uniform elasticity

`elastic_uniform` sets $E=1$ throughout. It provides a simple comparison that
isolates the effect of spatial stiffening. A common constant scale applied to
all moduli does not change the displacement solution under these prescribed
boundary conditions.

### Smooth collar stiffening

`elastic` increases stiffness in a band around the protected collar. At each
reference triangle centroid, let $d_c$ be the distance to the nearest protected
collar node. With reference-chart pitch $P$, the current settings are

$$
s=\operatorname{clip}\left(1-\frac{d_c}{0.5P},0,1\right),
\qquad E=1+3s^2(3-2s).
$$

Thus $E$ varies smoothly from 4 near the collar to 1 outside a band of radius
$0.5P$. The stiffer adjacent core resists absorbing all the local shape change,
encouraging deformation to spread farther into the softer core.

The radius controls the extent of the stiff band, not the total support of the
solve: the elastic response is global. Increasing radius or contrast also does
not release the prescribed inflation collars. Their nodes remain exact targets
in both elastic variants. The source assembler additionally supports an
area-weighted stiffness mode, but that mode is not one of the six retained
benchmark candidates.

## 4. Graph biharmonic extension

**Benchmark key:** `biharmonic`.

Starting from the harmonic graph operator, define the row-normalized Laplacian
$L=D^{-1}(D-W)$. Minimize the squared residual over the full reference graph,
subject to the prescribed displacement:

$$
\min_{\mathbf d_F}\frac12\lVert L\mathbf d\rVert_2^2,
\qquad \mathbf d_B\text{ prescribed}.
$$

The resulting operator is $K=L^TL$, and the free/fixed block solve has the same
form as above. The implementation squares the full operator before applying
the constraints. This is a **graph biharmonic analogue**, not a continuum
finite-element discretization of a biharmonic PDE with independently chosen
derivative boundary conditions.

It spreads the change of displacement more smoothly and has a wider effective
stencil than the harmonic operator. Its matrix also has more fill and a greater
setup cost. The smoother field can overshoot and has no cell-validity
guarantee: in this benchmark it improves the turbine but inverts one impeller
volume. That failure takes precedence over its favorable turbine statistics.

## 5. Radial basis function interpolation

**Benchmark keys:** `rbf_tps` and `rbf_wendland`.

RBF interpolation represents each displacement component as

$$
d(\widehat{\mathbf q})=
\sum_{j=1}^{M}a_j\phi\left(
\lVert\widehat{\mathbf q}-\widehat{\mathbf c}_j\rVert\right)
+b_0+b_x\widehat q_x+b_y\widehat q_y,
\qquad
\widehat{\mathbf q}=\frac{\mathbf q-\overline{\mathbf q}}{P}.
$$

The affine tail supports rigid translations and general affine displacement
fields. Coefficients are found from the augmented system

$$
\begin{bmatrix}\Phi+\epsilon I&A\\A^T&0\end{bmatrix}
\begin{bmatrix}a\\b\end{bmatrix}
=\begin{bmatrix}d_C\\0\end{bmatrix},
\qquad A_j=(1,\widehat c_{jx},\widehat c_{jy}),
\qquad\epsilon=10^{-12}.
$$

Controls $C$ contain every outer-boundary node and every prescribed node on an
edge between the fixed region and free core. Interior collar nodes are omitted
from the dense interpolation system, but all prescribed nodes are assigned
their exact targets in the final mesh. The small diagonal term regularizes the
interpolation system; exact final boundary placement comes from that explicit
assignment.

### Global thin-plate spline

`rbf_tps` uses

$$
\phi(\rho)=\rho^2\log\rho,\qquad\phi(0)=0.
$$

Every control influences the interpolated free-core field, giving global
kernel support without selecting a cutoff radius. It is a useful alternative
for large smooth shape changes, but it does not explicitly optimize cell
angles or volume ratios and can also produce invalid meshes in other cases.

### Compact Wendland C2

`rbf_wendland` uses

$$
\phi(\rho)=(1-t)_+^4(4t+1),\qquad t=\rho/3.
$$

The kernel radius is three reference-chart pitches in both geometries. Its
direct kernel contribution vanishes outside that distance. The fitted
coefficients couple the controls, and the affine tail remains global, so the
complete displacement field is not simply zero outside a control's radius.

### Cost of the current RBF implementations

Both variants use **dense LU** and a cached **dense evaluation matrix**, even
for the compact kernel. For $M$ controls and $N_F$ free nodes, setup includes
an $M$-by-$M$ dense system and an $N_F$-by-$M$ evaluation map. Dense
factorization scales roughly as $M^3$ and that evaluation map requires storage
proportional to $N_FM$. Subsequent fields can be evaluated cheaply from the cache.

The timings therefore describe these implementations. They do not establish
the cost of an optimized sparse compact-RBF method, a greedy control-selection
method or a hierarchical RBF implementation.

## 6. Measured comparison

The synthetic turbine has chord 60–120 mm, radius 250–550 mm and 15 mm axial
sweep, with impulse-like hub and reaction-like tip metal angles. Those labels
describe geometry, not a solved aerodynamic reaction coefficient. Its frozen
mesh has 21,109 cells and produces 337,744 volume cells. The impeller has one
70%-length splitter per pitch, 21,157 reference cells and 338,512 volume cells.

Times below are medians of five serial repetitions, each with fresh operator
setup and all 17 residual solves. They exclude shared geometry loading,
meridional-target preparation, physical embedding, Gmsh quality analysis and
file I/O. Runs used a shared Windows workstation with two numerical-library
threads; these are measured implementation costs, not hardware-independent
performance claims.

### Twisted turbine

| Method | Setup + solves [s] | Max skewness | Min orthogonality | Max neighbor volume ratio | Inverted cells |
|---|---:|---:|---:|---:|---:|
| Harmonic | 0.0978 | 0.9056 | 0.3025 | 6.724 | 0 |
| Collar-stiffened elasticity | 0.3289 | 0.9398 | 0.1815 | 6.352 | 0 |
| Uniform elasticity | 0.3275 | 0.9664 | 0.1390 | 6.360 | 0 |
| Graph biharmonic | 0.2857 | 0.8647 | 0.3192 | 6.275 | 0 |
| Thin-plate RBF | 0.4343 | 0.8883 | 0.2875 | 6.273 | 0 |
| Wendland C2 RBF | 0.5781 | 0.9279 | 0.1938 | 6.213 | 0 |

### Impeller with splitter

| Method | Setup + solves [s] | Max skewness | Min orthogonality | Max neighbor volume ratio | Inverted cells |
|---|---:|---:|---:|---:|---:|
| Harmonic | 0.0936 | 0.9889 | 0.1297 | 11.791 | 0 |
| Collar-stiffened elasticity | 0.2964 | 0.9171 | 0.2811 | 3.338 | 0 |
| Uniform elasticity | 0.2990 | 0.9192 | 0.2851 | 3.338 | 0 |
| Graph biharmonic | 0.2304 | 0.9967 | 0.1861 | 3.338 | **1** |
| Thin-plate RBF | 0.8940 | 0.9310 | 0.2287 | 3.338 | 0 |
| Wendland C2 RBF | 1.1099 | 0.9263 | 0.1995 | 3.338 | 0 |

### What the statistics mean

- **Validity:** Gmsh minimum determinant and signed inverse condition must be
  positive. An inverted cell invalidates the result even if other statistics
  look favorable.
- **Skewness:** maximum equiangular face skewness per physical volume cell;
  zero is ideal. The report also retains distributions and poor-cell counts.
- **Orthogonality:** minimum absolute cosine between a face normal and its
  neighboring-cell connector; one is ideal. Cell/face centers are arithmetic
  vertex means. Boundary faces use the cell-to-face connector, and periodic
  neighbors are transformed into the same physical frame. This is the native
  diagnostic definition, which can differ from a CFD solver's definition.
- **Expansion:** $\max(|V_i|/|V_j|,|V_j|/|V_i|)$ across actual shared faces,
  including periodic and spanwise neighbors. One is ideal. Absolute volumes
  permit diagnostic display for an invalid mesh; the validity result remains
  decisive. A volume ratio is not a linear growth ratio: its cube root is only
  an equivalent isotropic linear ratio.
- **Aspect ratio:** longest divided by shortest cell edge. Large intended
  wall-layer anisotropy makes this a different question from skewness. Full
  aspect-ratio distributions and signed-condition values are saved alongside
  the table metrics.

No single scalar fully describes the mesh. Inspect tails, their spatial
locations and the neighboring-cell transition as well as global extrema.

## 7. Original benchmark recommendation and remaining constraints

Retain meridional correspondence with **collar-stiffened elasticity** as the
general candidate. It keeps both meshes valid and improves the difficult
impeller tail at a small measured cost. Thin-plate RBF is a useful turbine
alternative. Graph biharmonic's better turbine result does not justify using
it as an unconditional default. Harmonic is a cheap reference option; the
tested compact RBF provides no compelling advantage here.

The fully prescribed regions impose neighboring-volume ratio floors of 5.256
and 3.338 for the turbine and impeller respectively. Their fixed maximum edge
aspect ratios are approximately 36,849 and 494. Changing the free-core solver
cannot improve those particular cells. The turbine's remaining free-core
deformation raises its maximum ratio further, to roughly 6.2–6.7.

These results apply to two geometries at one frozen in-plane resolution and
one span distribution. Additional refinement levels and geometry variations
are needed before claiming broad robustness. Current collar stiffness is a
boundary-policy limitation shared by all six algorithms, rather than an
elastic-modulus setting alone.

### Direct versus incremental transport, and quality optimization

All retained candidates transport each station directly from midspan using
one reference operator. Advancing from the preceding station would be a
different scheduling/reference-update experiment: it could reduce individual
increments, but would change cost, accumulate errors and potentially require
new factorizations. It is not a seventh candidate in these tables.

Earlier correction/optimization studies have been removed. The retained
comparison contains no quality-minimization stage or hidden repair, so an
algorithm's failure remains visible. The 2D potential-assisted generation and
optimization work continues separately in ScaMesh; the benchmark simply loads
its frozen reference meshes.

## Source and evidence

| Topic | Reference |
|---|---|
| Six operators, method descriptions and cached transport | [deformation.py](../../../turbodash/meshing/deformation.py): `Extension`, `METHODS`, `MeridionalDeformation`; the benchmark imports this library |
| Native elastic assembler | [residual_elasticity.py](../../../turbodash/meshing/residual_elasticity.py): `assemble_stiffness` |
| Native accepted entry point | [meridional.py](../../../turbodash/meshing/meridional.py): `ElasticMeridionalDeformation` |
| Mean-value stencil | [mesh_3d.py](../../../turbodash/meshing/kernel/meshing/mesh_3d.py): `_mean_value_adjacency` |
| Native physical volume diagnostics | [quality.py](../../../turbodash/meshing/kernel/meshing/quality.py), [metrics.py](../spanwise_benchmark/metrics.py) |
| Timing protocol and environment | [retime.py](../spanwise_benchmark/retime.py), [runtime.json](../spanwise_benchmark/runtime.json) |
| Numerical records used in these tables | [Turbine results](../spanwise_benchmark/results/steam_twist), [impeller results](../spanwise_benchmark/results/impeller_splitter), [input limits](../spanwise_benchmark/input_limits.json) |
| Reproduction commands and verification | [Benchmark README](../spanwise_benchmark/README.md) |

The source paths and recorded settings above define the actual implementations;
general method names alone do not specify their discretization or cost.
