# Meridional correspondence for spanwise mesh deformation

The accepted approach follows **normalized physical meridional distance** when
deciding which mesh locations correspond between midspan, hub and shroud. This
removes an artificial streamwise rearrangement that was especially harmful for
the impeller with a splitter. A residual deformation algorithm then accommodates
the remaining changes in blade shape and passage boundaries.

The initial 2D mesh still uses the conformal $m'$–$\theta$ plane. The change is in
spanwise correspondence, rather than the initial meshing plane or the physical
geometry. The [companion algorithm note](mesh_deformation_algorithms.md)
describes the six residual algorithms tested on this common correspondence.

## 1. Coordinates and the problem with conformal correspondence

Let $\eta$ denote the design's span fraction: zero at the hub, one at the shroud,
and $\eta_0=0.5$ at the reference section. Along a meridional section, define

$$
m(u,\eta)=\int_0^u
\left\lVert\frac{\partial(z,r)}{\partial v}(v,\eta)\right\rVert\,dv,
\qquad
m'(u,\eta)=\int_0^u\frac{1}{r(v,\eta)}
\left\lVert\frac{\partial(z,r)}{\partial v}(v,\eta)\right\rVert\,dv.
$$

The origin is the main-blade leading-edge meridional station. Here $m$ is a
physical length and $m'$ is dimensionless. Write

$$
L(\eta)=m(1,\eta),\qquad
\sigma(u,\eta)=\frac{m(u,\eta)}{L(\eta)},\qquad
\chi(u,\eta)=\frac{m'(u,\eta)}{m'(1,\eta)}.
$$

$L$ is the meridional length between the section's leading- and trailing-edge
stations. It is not the curved blade-surface length.

Holding $\chi$ fixed follows a fraction of the integral of $dm/r$. Holding
$\sigma$ fixed follows a fraction of physical meridional distance. These can
identify different locations when the radius distribution along the passage
changes with span. In particular, the conformal position of a splitter leading
edge can change even when its physical meridional length fraction is unchanged.

An illustrative example makes the difference concrete. Suppose the reference
section has $r(\sigma)=a(1+2\sigma)$, while the target section has constant radius.
At the reference physical midpoint,

$$
\sigma_0=0.5,
\qquad
\chi_0=\frac{\log 2}{\log 3}\simeq0.631.
$$

On the constant-radius target section, $\chi=\sigma$. Keeping the conformal
fraction would therefore move that point to physical fraction 0.631; keeping
the meridional fraction puts it at 0.5. This example illustrates the coordinate
effect and is not a measurement from the benchmark.

A radius change alone does not always cause this mismatch. On a cylindrical
section $\chi=\sigma$, and a proportional rescaling of the radius distribution
also preserves the relation between them. The issue is the change in the
**shape of the radius distribution** along normalized meridional distance.
Twist, taper and blade-shape changes still require residual deformation even
when the two correspondences coincide.

## 2. Why this matters for the main blade, splitter and core

The impeller splitter is defined by its local physical meridional length
fraction. A 70%-length splitter starts at 30% of the main section's meridional
length and inherits the downstream geometry, with a new leading edge.

If the core follows a conformal fraction while the splitter follows physical
meridional placement, the background grid and the blade targets disagree about
where corresponding streamwise stations belong. The residual solver must then
make a large relative adjustment near the splitter. This can compress the core
between the two prescribed inflation collars and produce skewed or nearly
collapsed cells toward the endwalls.

The meridional approach makes the core background, wall-body material points
and passage cuts follow compatible physical progress. This reduces the
coordinate-induced part of the displacement before the residual solve. It does
not remove real changes in blade shape or guarantee a valid volume for every
geometry.

## 3. Constructing the background transport

The implementation retains the existing reference chart convention,

$$
q_x=-R_{\mathrm{ref}}\theta,\qquad
q_y=-R_{\mathrm{ref}}m',\qquad
P=R_{\mathrm{ref}}\frac{2\pi}{N},
$$

where $R_{\mathrm{ref}}$ is a fixed reference radius, $N$ is the main-blade count
and $P$ is the constant pitch in chart-length units. The downstream chart
direction is negative $q_y$.

For each reference node, store its physical meridional distance and its
pitchwise fraction relative to the left periodic boundary:

$$
\xi_i=\frac{q_{x,i}^{0}-q_{x,\mathrm{left}}^{0}(q_{y,i}^{0})}{P}.
$$

At another span station, the background transport has three steps:

1. **Transport physical distance.** Within the main-blade body interval,
   preserve $\sigma$: $m_i^\eta=m_i^0L(\eta)/L(\eta_0)$.
2. **Evaluate the target chart station.** Invert the target physical-distance
   map to obtain $u_i^\eta$, evaluate its actual $m'$, and set
   $q_{y,i}^{\mathrm{bg}}=-R_{\mathrm{ref}}m'(u_i^\eta,\eta)$.
3. **Follow the passage guide.** Preserve $\xi_i$ relative to the target left
   periodic curve:
   $q_{x,i}^{\mathrm{bg}}=q_{x,\mathrm{left}}^\eta(q_{y,i}^{\mathrm{bg}})+\xi_iP$.

The physical-distance inverse uses a monotone tabulated interpolant followed
by Newton correction against the actual section map. The implementation checks
the round-trip error, including the physical inlet and outlet extensions.

### Inlet and outlet extensions

Uniform body scaling would generally miss the actual inlet and outlet caps.
Instead, four landmarks are used: inlet, leading edge, trailing edge and outlet.
The body interval is scaled linearly in physical distance. Each extension uses
a cubic Hermite map that reaches its exact target cap and joins the body with
the same first derivative. At the far cap, its derivative equals the mean
extension scale. The code samples the extension derivative to detect a
reversal of the proposed transport.

The outer flow-domain boundaries therefore move with the target geometry.
Their prescribed positions enter the same residual solve as the blade collars;
they are not left at their midspan locations.

## 4. Moving the blade walls and inflation collars

Reference preparation assigns each protected node a wall family, CAD segment
and source location. That ownership is retained across span, so a node does not
switch between the main blade and splitter through a new nearest-wall query.

For wall-body splines carrying material-coordinate metadata, the source body
coordinate is converted to normalized physical meridional distance on that
wall's own section map. The target body point uses the same fraction of its
local meridional length. The splitter's local origin is placed back into the
shared main-blade chart. Rounded-cap progress retains the existing cap
parametrization; splines without body-material metadata retain their CAD
parameter correspondence.

For a protected node, resolve its source offset into the local chart tangent
and normal. Transport those two scalar offsets to the target wall frame:

$$
\mathbf q_i^{\mathrm{target}}
=\mathbf c_\eta(t_\eta)
+a_i\mathbf t_\eta(t_\eta)+b_i\mathbf n_\eta(t_\eta),
$$

where $a_i$ and $b_i$ are measured once from the reference node and wall curve.
The complete collars are prescribed in the current benchmark, including their
outer fronts. The residual solver moves the remaining free core.

## 5. Residual deformation and physical 3D embedding

Let $B$ contain the prescribed collar and outer-boundary nodes. At each span,
form the remaining displacement

$$
\mathbf d_B=\mathbf q_B^{\mathrm{target}}-\mathbf q_B^{\mathrm{bg}}.
$$

The chosen algorithm extends this displacement to the free nodes $F$, then
forms $\mathbf q_F^\eta=\mathbf q_F^{\mathrm{bg}}+\mathbf d_F$. The accepted
candidate in the original benchmark is collar-stiffened linear elasticity.
The app now defaults to global thin-plate RBF after an additional rounded-edge
integration case failed with elasticity and passed with RBF. The reference operator
is factored once and reused at all stations. Each section is transported
directly from midspan; there is no accumulation of previous-section errors.

Finally, the exact target section map converts the resulting $m'$ and $\theta$
to physical coordinates $(r\cos\theta,r\sin\theta,z)$. Corresponding nodes keep
their IDs and reference connectivity, allowing quads to form hexahedra and
triangles to form prisms between successive sections.

This physical embedding still stretches the grid according to the geometry.
At a fixed span, the local surface metric is

$$
ds^2=dm^2+r^2d\theta^2
=r^2\left[(dm')^2+d\theta^2\right].
$$

Consequently, chart offsets are locally scaled by $r/R_{\mathrm{ref}}$ in the
physical surface. The improvement comes from choosing consistent material
locations before this embedding. No new initial mesh in $m$–$\theta$ or
$m$–$r\theta$ is required.

## 6. Scope, evidence and remaining limits

The [standalone benchmark](../spanwise_deformation_benchmark.html) compares six
residual algorithms on a twisted turbine and an impeller with a splitter. Every
method uses this same correspondence and the same prescribed targets. It
therefore compares residual algorithms, rather than providing a new controlled
comparison of conformal versus meridional correspondence.

The current implementation preserves chart-frame inflation offsets. It does
not prescribe a constant physical 3D wall-normal first height: the section
normal can differ from the full blade-surface normal. Existing physical
endwall-spacing controls are a separate part of span-station generation; the
benchmark uses a fixed 17-station tanh distribution instead.

Fully prescribed cells can retain poor expansion or aspect ratios regardless
of the free-core algorithm. The measured fixed-region volume-ratio floors are
5.256 for the turbine and 3.338 for the impeller. These limits require changes to
the reference mesh, prescribed collar transport or span distribution if they
are to be reduced. They cannot be corrected solely by changing the free-core
solver. Positive volume Jacobians alone do not establish CFD mesh quality.

## Implementation references

| Responsibility | Current source |
|---|---|
| Meridional background, physical inverse and wall transport | [meridional.py](../../../turbodash/meshing/meridional.py): `MeridionalCorrespondence` |
| Selectable residual methods and cached transport | [deformation.py](../../../turbodash/meshing/deformation.py): `MeridionalDeformation`; `ElasticMeridionalDeformation` remains a compatibility entry point |
| Source ownership of main-blade and splitter collars | [splitter_meshing.py](../../../turbodash/geometry/impeller/splitter_meshing.py): `SplitterMeshDesign.prepare_reference` |
| Physical/conformal section maps and final embedding | [mapping.py](../../../turbodash/geometry/impeller/mapping.py), [meshing.py](../../../turbodash/geometry/impeller/meshing.py): `ImpellerMapping` |
| Current 3D prototype using the accepted entry point | [run_prototype.py](../splitter_3d/run_prototype.py): `map_volume` |
| Reproducible comparison and saved quality fields | [Benchmark README](../spanwise_benchmark/README.md), [input limits](../spanwise_benchmark/input_limits.json) |

The prototype explicitly calls `ElasticMeridionalDeformation`. The public
impeller design now calls `MeridionalDeformation` with the method selected in
the app, defaulting to global thin-plate RBF. The older
`SplitterMeshDesign.deform_section` harmonic/repair path remains available for
existing research callers; it is not the public app's transport entry point.
