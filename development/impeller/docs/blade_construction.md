# Constructing the three-dimensional impeller blades

The blade construction combines three independent descriptions: the hub/shroud channel supplies the supporting stream surfaces, the metal-angle distribution supplies the camber direction, and the thickness distribution supplies the two sides of each blade. Circumferential stacking and exit rake position those sections, and periodic rotation produces the complete row. Optional splitter blades reuse the downstream main-blade camber with a shorter meridional extent and a newly formed leading edge.

The [hub/shroud and nose note](hub_shroud_parametrization.md), [angle-distribution note](angle_distributions.md), and [thickness-parametrization note](thickness_parametrizations.md) derive the individual inputs. This document explains how they are combined by the current Python implementation. The same evaluated geometry supplies the interactive section plots, three-dimensional viewer, and exported surfaces.

![Four stages of the implemented blade construction: meridional channel, developed sections, one blade pair, and the repeated row](../parametrization_figures/blade_construction.svg)

The figure is generated from the actual Python geometry, using eight main blades, one splitter per main-blade pitch, a splitter length fraction of 0.65, and rounded Modified NACA thickness. Dashed curves in the developed section are camber lines. The blue and orange three-dimensional surfaces are the main and splitter families. The disk and nose are omitted from this figure so the blade construction remains visible.

## Inputs and coordinates

| Description | Main inputs | Result supplied to the next stage |
| --- | --- | --- |
| Meridional channel | Station radii, outlet width and position, wall family and wall shape inputs | Axial position and radius at each streamwise/spanwise location |
| Blade footprint | Hub/shroud leading and trailing stations and optional spanwise edge bow | Leading-to-trailing meridional section paths |
| Metal angle | Location/concentration or five-point Bezier, with independent section values | Metal angle against normalized conformal distance |
| Thickness | Modified NACA or Modified Denton, dimensions or ratios, edge treatment | Full normal thickness against the same conformal coordinate |
| Stacking and rake | Section azimuths or prescribed trailing-edge rake | Circumferential placement of every section |
| Blade row | Main blade count and optional splitter length fraction | Repeated main and splitter blades |

Let $v\in[0,1]$ denote span, with zero at the hub and one at the shroud. The meridional plane uses axial position $z$ and radius $r$. The positive azimuth $\theta$ follows rotation about the positive axial direction. The three-dimensional Cartesian convention is

$$
\mathbf X=(r\cos\theta,\ r\sin\theta,\ z).
$$

The Python geometry uses metres and radians. The app displays dimensions in millimetres and named angle inputs in degrees. The scalar angle and thickness distributions both use normalized conformal distance $\xi$, which differs from normalized meridional distance and normalized camber arclength.

## 1. Pair the walls and place the blade footprint

Each wall is first represented by its own normalized physical arclength. Write $H(s)$ for the hub curve and $S(s)$ for the shroud curve, where $s\in[0,1]$ measures the same fraction of each wall's own length. The channel interpolation is

$$
C(s,v)=(1-v)H(s)+vS(s).
$$

A fixed value of $v$ defines an intermediate meridional curve. These curves are geometric supporting paths; their construction does not require a flow solution.

The main blade need not occupy the complete channel. Its leading and trailing stations are

$$
\begin{aligned}
e_L(v)&=(1-v)e_{L,h}+ve_{L,s}+4b_Lv(1-v),\\
e_T(v)&=(1-v)e_{T,h}+ve_{T,s}+4b_Tv(1-v).
\end{aligned}
$$

The four endpoint stations are fractions of the full wall arclength. The edge-bow values $b_L,b_T$ add meridional displacement at midspan without moving the hub/shroud edge stations. With footprint coordinate $u\in[0,1]$, the supporting blade map is

$$
P(u,v)=C\bigl(e_L(v)+u[e_T(v)-e_L(v)],v\bigr).
$$

Consequently, $P(0,v)$ and $P(1,v)$ are the main leading and trailing reference edges. The channel coordinate $s$, footprint coordinate $u$, and law coordinate $\xi$ have distinct meanings.

## 2. Build physical and conformal distances at each span

At fixed span, write $P(u,v)=(z(u,v),r(u,v))$. The physical meridional distance from the leading edge is

$$
m(u,v)=\int_0^u\left\|P_{\eta}(\eta,v)\right\|\,d\eta,
\qquad L(v)=m(1,v).
$$

The conformal distance is dimensionless:

$$
q(u,v)=\int_0^u\frac{\left\|P_{\eta}(\eta,v)\right\|}{r(\eta,v)}\,d\eta,
\qquad Q(v)=q(1,v),\qquad \xi=\frac{q}{Q(v)}.
$$

Here $q$ is the quantity called $m'$ in the app. Its prime is part of the coordinate name, rather than a derivative. The implementation samples the meridional path, integrates physical and conformal distances using cumulative Simpson quadrature, and prepares monotone cubic interpolation tables for the forward and inverse maps.

Given a law station $\xi$, Python obtains $q=Q(v)\xi$, inverts the conformal table to obtain the footprint station $u$, and evaluates $(z,r)$. It does this on each span's own path. A common $\xi$ therefore does not imply a common physical distance across the span.

Thickness offsets can place a side point before the blade's leading station or beyond its trailing station. The mapping continues along the actual channel while the full channel is available; beyond a channel endpoint it uses that endpoint's tangent extension. There is no clipping of such side points back to the nominal blade footprint.

## 3. Evaluate the spanwise angle and thickness controls

Each explicit span control stores its own angle and thickness parameters. Hub and shroud are the usual controls; saved configurations can include intermediate controls. Between neighboring controls at $v_i,v_{i+1}$, define

$$
w=\frac{v-v_i}{v_{i+1}-v_i}.
$$

The app uses a single angle family, a single thickness family and a shared NACA trailing-edge finish across all span controls. Numerical values remain independent. The numerical parameters are interpolated as $p(v)=(1-w)p_i+wp_{i+1}$ before evaluating the selected law. Thickness ratios are first converted to physical dimensions using each explicit control's own meridional length. This is why switching between millimetres and ratios preserves the whole current blade, including intermediate spans.

The optional tangent/radius inlet rule interpolates $\tan\beta_L$ against the actual leading-edge radius instead of interpolating the inlet angle directly against span. The [angle note](angle_distributions.md) explains both inlet interpolation choices and the two available law families.

Each intermediate section is constructed on its own supporting stream surface using these interpolated inputs. Interpolating already evaluated Cartesian blade sections would be a different construction. Older mixed-family files opened in the app adopt the hub's family and NACA finish throughout.

## 4. Integrate metal angle into camber and apply rake

Metal angle $\beta$ is measured from the positive meridional direction toward increasing azimuth. A camber differential satisfies

$$
\tan\beta=\frac{r\,d\theta}{dm}=\frac{d\theta}{dq}.
$$

Therefore the unshifted camber azimuth is

$$
\theta_f(\xi,v)=\theta_{\mathrm{stack}}(v)
+Q(v)\int_0^\xi\tan\beta(\lambda,v)\,d\lambda.
$$

The integration uses the actual selected angle law, including its span interpolation. The five-point Bezier is evaluated as a graph in the horizontal conformal coordinate, rather than treating its Bezier parameter as conformal distance. Folded control curves use the first-forward-branch convention described in the angle note.

In free-rake mode, the prescribed section stacking azimuths position the camber directly. The resulting spanwise leading/trailing-edge shifts follow from those inputs and the angle integrals.

In prescribed trailing-edge mode, let $E(v)$ be the meridional position of the actual trailing tip and define its spanwise conformal distance. For Denton and cut-off NACA, this is the nominal body endpoint $P(1,v)$. For rounded NACA, it is the appended circular cap tip mapped back from the conformal plane.

$$
q_E(v)=\int_0^v\frac{\|E_{\eta}(\eta)\|}{r_E(\eta)}\,d\eta.
$$

A requested rake angle $\gamma$ gives the target

$$
\theta_T^*(v)=\theta_{\mathrm{ref}}+\tan\gamma\,q_E(v).
$$

The implementation rotates each complete camber section by a constant:

$$
\theta(\xi,v)=\theta_f(\xi,v)
+\theta_T^*(v)-\theta_{T,f}(v).
$$

Here $\theta_{T,f}$ is the unshifted azimuth of the actual trailing tip. For rounded NACA it includes the circular extension, rather than stopping at the body connection. This changes circumferential placement without changing the prescribed metal-angle law, since the added value has no streamwise derivative. Zero rake aligns actual trailing-tip azimuths; leading-edge lean remains an outcome. If an explicit reference azimuth is omitted, the hub's unshifted actual trailing-tip azimuth defines it.

## 5. Offset the camber by physical thickness

Revolving one meridional path defines an axisymmetric supporting surface. Its exact fixed-span metric is

$$
d\ell^2=dm^2+r^2d\theta^2
=r^2(dq^2+d\theta^2).
$$

The $(q,\theta)$ chart is locally conformal, with scale factor $r$. At a camber point, the chart normal used by the implementation is $(-\sin\beta,\cos\beta)$. For full physical thickness $T$, the two source sides are

$$
\begin{bmatrix}q_\pm\\\theta_\pm\end{bmatrix}
=
\begin{bmatrix}q\\\theta\end{bmatrix}
\pm\frac{T}{2r}
\begin{bmatrix}-\sin\beta\\\cos\beta\end{bmatrix}.
$$

Both sides are evaluated on the same span surface, but generally at different meridional coordinates $q_\pm$. Python inverts those shifted coordinates to obtain $(z_\pm,r_\pm)$ and then forms

$$
\mathbf X_\pm=
\bigl(r_\pm\cos\theta_\pm,\ r_\pm\sin\theta_\pm,\ z_\pm\bigr).
$$

The reference camber is $\mathbf X_c=(r\cos\theta,r\sin\theta,z)$. Its local arclength per normalized conformal coordinate is

$$
\left|\frac{ds_c}{d\xi}\right|
=\frac{Q(v)r}{|\cos\beta|}.
$$

The endpoint values of this metric convert NACA leading radius and reference trailing wedge into coefficient constraints. The absolute cosine supplies a positive speed magnitude even for exploratory reversed angle directions.

The physical thickness construction is an explicit local-metric offset. It gives the requested separation to first order. Finite Euclidean distance $\|\mathbf X_+-\mathbf X_-\|$ can differ from $|T|$ because radius and surface curvature vary over the offset. The code records that discrepancy; it does not iteratively adjust the surfaces until their paired Euclidean distance is exactly the input thickness.

## 6. Construct the selected trailing edge

Modified Denton closes to the final camber point. Rounded Modified NACA retains the original finite-thickness body through $\xi=1$ and then appends an explicit circular arc in the $m'$-$\theta$ plane. Its thickness input describes the full normal width at that body/cap connection; the two cap halves meet at a common downstream tip. The default zero wedge makes this cap a semicircle. The [thickness note](thickness_parametrizations.md) derives the circle and explains the original NACA wedge-angle input.

For cut-off NACA, the two offset source sides do not generally end at the same $q$. The code intersects each side, or its endpoint tangent continuation, with

$$
q_+=q_-=Q(v).
$$

It resamples the aft parts to those intersections and joins them with a separate face at constant conformal distance. This construction retains the source side geometry instead of moving only its final point horizontally.

The source normal-body thickness and the finished cut-face width are distinct. The latter's local circumferential width is

$$
W_{\mathrm{cut}}=r_T\left|\theta_+(Q)-\theta_-(Q)\right|.
$$

Its paired Cartesian chord is

$$
W_{\mathrm{chord}}=2r_T\left|\sin\frac{\theta_+(Q)-\theta_-(Q)}2\right|.
$$

For locally straight camber, nearly constant radius, and thin profiles, the developed cut width is approximately $|T_T/\cos\beta_T|$. Curved source sides and finite offsets use the actual intersections rather than this approximation.

When spanwise blending leaves a finite edge at some spans and a closed edge at others, the surface closure uses the finite-edge topology with coincident endpoint vertices at the closed sections. The scalar laws remain the same.

## 7. Evaluate the surface and repeat the blade row

Repeating the preceding operations for each requested $v$ constructs $\mathbf X_+(\xi,v)$ and $\mathbf X_-(\xi,v)$. The actual geometry at an arbitrary span is evaluated from the interpolated laws and that span's mapping. A straight Cartesian loft between the hub and shroud sides is not used.

For $N$ main blades, the repeated row is

$$
\mathbf X_{\pm,k}=R_z\left(\frac{2\pi k}{N}\right)\mathbf X_\pm,
\qquad k=0,\ldots,N-1,
$$

where $R_z$ is a rigid rotation about the axial direction. Each blade shares the same geometry and differs only by this angular phase. Blade count changes this repetition, not the supporting channel or section laws.

The sampled sides are triangulated for the viewer and geometric surface exports. Hub and shroud-end caps close each blade; a finite cut-off trailing edge has its own face. Rounded NACA sections append circle samples after the body interval. Their common mesh sampling parameter uses zero to one for the body and one to two for cap progress; it is not a physical conformal coordinate on the cap. `section.prime` and `section.u` retain the actual centreline conformal coordinates, while `section.sample_u` records the mesh sampling parameter. Exports store these separately. This surface representation is separate from the computational flow-passage mesh.

The section CSV distinguishes `sample_u` (the shared surface grid) from `u` (the actual section conformal coordinate normalized by its nominal conformal length). The NPZ archive stores the same quantities as `u` and `section_u`, together with `section_prime`, both side charts, and target and measured thickness arrays. For generic Python designs containing both cut-off and rounded sections, CSV source-side coordinates are blank where no cut is applied. The NPZ `side_source_u_available` mask identifies those sections, whose `side_source_u` entries are `NaN`; rounded coordinates remain fully represented by their side charts. The app itself uses a shared family and trailing-edge finish.

## 8. Add the optional splitter family

With splitters enabled, one derived blade lies halfway between each pair of main blades. The input fraction $f$ defines physical meridional length, independently at every span:

$$
L_s(v)=fL(v),\qquad
m(u_s,v)=(1-f)L(v).
$$

Let $q_s(v)=q(u_s,v)$ be the main conformal coordinate of the new leading edge. With splitter conformal coordinate $\xi_s$, define

$$
\xi_{\mathrm{main}}=
\frac{q_s(v)+[Q(v)-q_s(v)]\xi_s}{Q(v)}.
$$

The inherited camber is

$$
\begin{aligned}
\beta_s(\xi_s,v)&=\beta(\xi_{\mathrm{main}},v),\\
\theta_s(\xi_s,v)&=\theta(\xi_{\mathrm{main}},v)+\frac{\pi}{N}.
\end{aligned}
$$

Thus the downstream main camber is retained, with a constant half-pitch rotation. Both families finish at the same meridional station, and their trailing-edge rake is identical. The complete angle law is not restarted over the shorter interval.

The thickness law is evaluated anew over the splitter's own normalized conformal interval. This supplies a new rounded leading edge instead of exposing a blunt cut through the thick main blade. Millimetre values retain their physical dimensions; normalized ratios use the splitter's own meridional length. Its inlet metric uses the inherited metal angle at the new leading station. The main and splitter families are then each repeated by $2\pi/N$, producing $2N$ blades in total. The splitter's half-pitch shift is already part of its evaluated coordinates.

## Disk, nose, calculation and output

The disk and nose form a separate axisymmetric metal body around the same meridional channel. They do not determine the angle or thickness distributions. The [hub/shroud note](hub_shroud_parametrization.md) covers the curvature-continuous nose, and the [disk backface note](disk_backface_parametrization.md) derives the rim thickness, central depth and radial transition. A printable rotor export joins blade roots to that body using a separate solid-union step.

Python evaluates the geometry, scalar laws, parameter-handle inverses and drag previews. Three.js displays the resulting coordinates and supplies camera/view interaction. During a control-point drag, the edited plot and its linked inputs update; the remaining geometry rebuilds after release. Viewing another span samples the accepted Python result without rebuilding the blade or disk.

Folded, overlapping or intersecting exploratory shapes remain editable. Finite-coordinate and mathematical-domain handling keeps evaluation defined; the interactive construction performs no blade collision or passage-feasibility screening. Geometry export and print-solid construction retain their own numerical/topological requirements. Splitter flow-passage meshing is outside the current implementation.

## Reproduction and implementation

Run the code-generated figure with

```powershell
.venv/Scripts/python.exe development/impeller/generate_blade_construction_figure.py
```

The generator records its complete resolved configuration, geometry fingerprint, and numerical checks in [the reference-input record](../parametrization_figures/blade_construction_reference_inputs_and_verification.json). Those checks include independently integrated splitter length and the exact trailing-edge half-pitch offset. Three-dimensional panels use a coarse subset of evaluated surface vertices for a compact vector figure; they do not introduce another shape model.

| Operation | Authoritative implementation |
| --- | --- |
| Channel and wall correspondence | [meridional/channel.py](../../../turbodash/geometry/impeller/meridional/channel.py) |
| Blade footprint and edge bow | [meridional/blades.py](../../../turbodash/geometry/impeller/meridional/blades.py) |
| Physical/conformal mapping and extensions | [mapping.py](../../../turbodash/geometry/impeller/mapping.py) |
| Span interpolation and normal-offset sides | [geometry.py](../../../turbodash/geometry/impeller/geometry.py) |
| Camber integration and trailing-edge stacking | [rake.py](../../../turbodash/geometry/impeller/rake.py) |
| Scalar angle laws | [angles.py](../../../turbodash/geometry/impeller/angles.py) |
| Scalar thickness laws | [thickness_models.py](../../../turbodash/geometry/blade_parametrization/thickness_models.py) |
| Constant-conformal-distance trailing cut | [edges.py](../../../turbodash/geometry/blade_parametrization/edges.py) |
| Splitter truncation and inherited camber | [splitters.py](../../../turbodash/geometry/impeller/splitters.py) |
| Closed surfaces and repeated-row exports | [output.py](../../../turbodash/geometry/impeller/output.py) |
