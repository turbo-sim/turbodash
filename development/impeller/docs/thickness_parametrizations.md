# Blade thickness parametrizations

The impeller and vane thickness model provides two selectable laws: **Modified NACA** and **Modified Denton**. Modified NACA has four basic thickness inputs and a choice of cut-off or rounded trailing edge; its trailing wedge angle is an advanced input. Modified Denton retains independent shoulder, fullness, and edge-rounding controls.

| Law | Thickness inputs per section | Trailing edge |
| --- | --- | --- |
| Modified NACA | **4 basic:** leading-edge radius, maximum thickness, maximum location, trailing-edge thickness; **1 advanced:** wedge angle | Cut-off or rounded |
| Modified Denton | **11:** three thickness scales, maximum location, body exponent, two fullness values, two rounding fractions, and two rounding exponents | Independently rounded leading and trailing shoulders; zero thickness at each tip |

The app uses a shared thickness family by default, with independent numerical values at hub and shroud. NACA therefore needs eight basic numerical values for those two sections, with two optional wedge values; Denton needs 22. The family and NACA trailing-edge shape are discrete choices, outside these numerical counts. Advanced parametrization permits different families. Adjacent controls with matching law and edge treatment interpolate physical parameters; different laws or NACA edge treatments blend their evaluated thickness distributions across span. The selected metal-angle law, hub/shroud walls, main blade count and rake remain independent of thickness selection.

The [channel-wall note](hub_shroud_parametrization.md) defines the supporting hub and shroud curves. The [angle-distribution note](angle_distributions.md) defines the camber direction, and [blade construction](blade_construction.md) explains how the channel, angle and thickness become a three-dimensional blade.

![The two thickness laws and NACA trailing-edge choices, evaluated by the Python code](../parametrization_figures/thickness_families.svg)

## Coordinates and dimensions

The independent coordinate is normalized conformal distance,

$$
\xi=\frac{m'}{M},\qquad 0\le\xi\le1,\qquad
m'=\int\frac{dm}{r},
$$

where $m$ is physical meridional distance, $r$ is the stream-surface radius, and $M$ is the section's total conformal distance. A maximum location of 0.3 means 30% of conformal distance. It generally differs from 30% of physical meridional distance or camber arclength.

Write $T(\xi)$ for full normal thickness in metres and $h(\xi)=T(\xi)/2$ for half-thickness. The app displays physical inputs in millimetres. Let $L$ denote the section's physical meridional blade length. The local camber metrics at the endpoints are

$$
a_0=\left.\frac{ds_c}{d\xi}\right|_0
=\frac{M r_0}{|\cos\beta_0|},\qquad
a_1=\left.\frac{ds_c}{d\xi}\right|_1
=\frac{M r_1}{|\cos\beta_1|},
$$

where $s_c$ is camber arclength and $\beta$ is metal angle measured from the meridional direction. The absolute value makes these metrics positive speeds even when an exploratory angle reverses its meridional component. For a straight reference profile, $a_0=a_1=L$.

The leading-edge radius is defined in the local developed profile. If $\ell\simeq a_0\xi$ is distance along the leading camber tangent and

$$
h(\xi)\simeq\sqrt{2R_0a_0\xi},
$$

then $\ell\simeq h^2/(2R_0)$ and the tip has osculating radius $R_0$. Supporting stream-surface curvature contributes separately to the spatial profile curvature.

## Modified NACA

The NACA body uses Turbodash's shared five-coefficient construction in [naca.py](../../../turbodash/geometry/blade_parametrization/naca.py). The archived chordwise generator and the impeller use the same scalar kernel.

| Input | Symbol | What it controls |
| --- | --- | --- |
| Leading-edge radius | $R_0$ | Local developed curvature at the leading tip; zero gives a sharp leading edge |
| Maximum thickness | $T_M$ | Full body thickness at the prescribed stationary maximum |
| Maximum thickness location | $\mu$ | Position of that maximum in normalized conformal distance |
| Trailing-edge thickness | $T_T$ | Full normal body thickness for a cut-off end, or full normal thickness at the rounded-cap connection |
| Trailing-edge wedge angle, advanced | $\omega$ | Body-side slope at the cut-off end or rounded-cap connection |

The body half-thickness polynomial is

$$
h_b(\xi)=A\sqrt{\xi}+B\xi+C\xi^2+D\xi^3+E\xi^4.
$$

Let $j$ be the station where the body ends. For a cut-off profile $j=1$; for a rounded profile the derived cap begins at $j<1$. The coefficient $A$ follows from the prescribed leading radius,

$$
A=\sqrt{2R_0a_0}.
$$

The four remaining conditions prescribe a stationary maximum, the body-end thickness, and its slope:

$$
\begin{aligned}
h_b(\mu)&=T_M/2,& h_b'(\mu)&=0,\\
h_b(j)&=T_T/2,& h_b'(j)&=S,\qquad S=-a_1\tan(\omega/2).
\end{aligned}
$$

Together these form one five-by-five linear system for $A,B,C,D,E$. With $j=1$ and $a_0=a_1=L$, this is the original chordwise modified NACA construction. The impeller supplies its actual endpoint camber metrics. The leading radius uses the metric at the leading tip. The wedge parameter sets the reference slope using the metric at the nominal trailing tip; for rounded mode that slope is imposed at the upstream connection $j$. If the metric varies between $j$ and the final tip, the physical wedge at the connection consequently differs from the entered reference wedge. A zero wedge gives a stationary body thickness at the connection in either mode.

The prescribed maximum is a stationary design value. Extreme parameters can produce other extrema, signed thickness or folded profiles; the evaluators retain those shapes without feasibility screening.

### Cut-off trailing edge

The NACA polynomial continues to its finite full normal thickness $T_T$ at $\xi=1$. The two source sides are offset approximately normal to the camber in the conformal chart:

$$
\mathbf p_\pm(\xi)=
\begin{pmatrix}M\xi\\\theta_c(\xi)\end{pmatrix}
\pm\frac{T(\xi)}{2r(\xi)}
\begin{pmatrix}-\sin\beta(\xi)\\\cos\beta(\xi)\end{pmatrix}.
$$

For nonzero exit angle, the source points at $\xi=1$ have different conformal coordinates. Python trims each actual source side, or extends its endpoint tangent, until

$$
p_{\pm,m'}(\xi_\pm^{\mathrm{cut}})=M.
$$

The resulting endpoints are joined by the face

$$
\mathbf e(\eta)=
\begin{pmatrix}M\\ (1-\eta)\theta_-^{\mathrm{cut}}+\eta\theta_+^{\mathrm{cut}}\end{pmatrix},
\qquad 0\le\eta\le1.
$$

Reparameterizing the source curves avoids a kink caused by relocating only their last sampled points. The face is square in the $m'$-$\theta$ chart; its Cartesian image on a curved stream surface need not be planar.

The input $T_T$ is **normal body thickness**, not the finished cut-face width. The developed face width is evaluated from its actual endpoints:

$$
w_{\mathrm{cut}}=r_1\left|\theta_+^{\mathrm{cut}}-\theta_-^{\mathrm{cut}}\right|.
$$

For locally straight camber and nearly constant radius, $w_{\mathrm{cut}}\simeq |T_T|/|\cos\beta_1|$. The spatial chord between the endpoints is $2r_1|\sin[(\theta_+^{\mathrm{cut}}-\theta_-^{\mathrm{cut}})/2]|$. Matched source-side offsets supply the normal-thickness diagnostic; independently trimmed endpoints are not treated as a normal pair.

### Rounded trailing edge

For a rounded NACA edge, $T_T$ is the full normal thickness **at the body-to-cap connection**. The final rounded tip closes to zero thickness. No extra rounding-length input is required.

Let $H=T_T/2$ and $b=1-\mu$. The cap fraction and connection station are derived as

$$
\delta=\frac{b}{2+|a_1|b/|H|},\qquad j=1-\delta.
$$

For $H=0$, use $\delta=0$ and $j=1$. In the ordinary thin-edge limit, $\delta\simeq |H|/|a_1|$. The construction retains a body interval downstream of the specified maximum, including for very large signed thickness inputs.

For $j\le\xi\le1$, define $s=(\xi-j)/\delta$. The cap half-thickness is

$$
h_c(s)=\sqrt{1-s^2}\,[H+\delta S s],\qquad T(\xi)=2h_c(s).
$$

The complete law is the NACA body before $j$ and this cap after $j$. It satisfies

$$
h_c(0)=H=h_b(j),\qquad
\left.\frac{dh_c}{d\xi}\right|_j=S=h_b'(j),\qquad
h_c(1)=0.
$$

The body and cap therefore meet with matching value and first derivative, giving a $C^1$ thickness law at the connection. The final tip remains at the original trailing conformal station. For a nondegenerate rounded end, its local developed tip radius follows from the square-root expansion:

$$
R_1=\frac{(H+\delta S)^2}{a_1\delta}.
$$

Thus roundness is derived from the connection thickness, wedge and endpoint metric rather than supplied as another input. The cap is not generally a semicircle. The same construction is evaluated on splitter sections using their own shorter length and inherited local camber.

![Trailing edges generated by build_impeller on the curved hub](../parametrization_figures/thickness_trailing_edges.svg)

## Modified Denton

Modified Denton retains the established body and rounding equations. Let $T_L$ and $T_R$ be unrounded leading and trailing shoulder scales, $T_M$ the nominal maximum, $\mu$ its nominal station and $n$ the body exponent.

| Inputs | Count | What they control |
| --- | --- | --- |
| Leading and trailing shoulder thicknesses | 2 | Unrounded body endpoint thicknesses; the rounded tips themselves close to zero |
| Nominal maximum thickness | 1 | Body thickness scale at the nominal maximum station |
| Nominal maximum location | 1 | Reference station in normalized conformal distance |
| Body exponent | 1 | Width and flatness of the central body thickness distribution |
| Leading and trailing fullness | 2 | Redistribution around the two body shoulders |
| Leading and trailing rounding fractions | 2 | Fraction of the chord occupied by each rounded region |
| Leading and trailing rounding exponents | 2 | How quickly each rounded region grows from its tip to its body shoulder |

The body equations use

$$
p=\frac{\ln(1/2)}{\ln\mu},\qquad z=2\xi^p-1,\qquad w=|z|^n,
$$

$$
A=T_M-[T_L+\mu(T_R-T_L)].
$$

The two fullness inputs $f_L,f_R$ give

$$
a_L=\frac{2f_L}{1+f_L},\qquad
a_R=\frac{2f_R}{1+f_R},\qquad r_f=2^{-1/n},
$$

$$
a(z)=\frac{a_L+a_R}{2}+\frac{a_R-a_L}{2r_f}z.
$$

The unrounded body is

$$
T_b(\xi)=T_L+\xi(T_R-T_L)+A\frac{1-w}{1-a(z)w}.
$$

Setting fullness values to zero recovers the underlying Denton body. It retains $T_b(0)=T_L$, $T_b(\mu)=T_M$ and $T_b(1)=T_R$. Unequal shoulder scales can shift the actual maximum away from $\mu$.

For each edge, let $d_L=\xi$, $d_R=1-\xi$, and use rounding fraction $F_e$ and exponent $P_e$:

$$
q_e=\min(d_e/F_e,1),\qquad
G_e=\sqrt{1-(1-q_e)^{P_e}},\qquad
T(\xi)=T_b(\xi)G_LG_R.
$$

The zero-fraction limit is $G_e=1$. With the maintained positive rounding fractions, both exact tips close to zero thickness. Thus $T_L,T_R$ are shoulder scales rather than final edge widths. Rounding and fullness can also change the final maximum and its position.

The leading radius is dependent on shoulder scale, rounding fraction, exponent and local metric:

$$
T(\xi)\simeq T_L\sqrt{P_L\xi/F_L},\qquad
R_0=\frac{T_L^2P_L}{8F_La_0}.
$$

The [Denton study](../../blade_parametrization/parametrization_thickness/README.md) provides additional fullness sensitivities. The [blade-construction note](blade_construction.md) derives the curved-surface offset and explains the difference between prescribed local thickness and measured finite-distance thickness.

## Configuration, units and plot controls

Each span-control section stores its law in `thickness.family`. Modified NACA uses `naca`; Modified Denton uses `denton`. NACA additionally stores `trailing_edge_shape: cut_off` or `rounded`. An omitted NACA edge shape means cut-off.

```yaml
thickness:
  family: naca
  trailing_edge_shape: rounded
  specification: dimensional
  leading_edge_radius_m: 0.0002
  maximum_thickness_m: 0.006
  maximum_thickness_location: 0.3
  trailing_edge_thickness_m: 0.001
  trailing_edge_wedge_angle_deg: 6.0
```

Physical inputs are displayed in millimetres and stored in metres. With `specification: normalized`, dimensionless ratios refer to the section's physical meridional blade length $L$:

$$
T_M=L\tau_M,\qquad T_T=L\tau_T,\qquad R_0=L\rho_0.
$$

Denton shoulder dimensions use the same conversion. Maximum location, fullness, exponents, rounding fractions and wedge retain their definitions. Switching units preserves the current blade. Subsequent channel edits retain physical values in millimetre mode or ratios in normalized mode. Splitters use their own meridional length when resolving ratios.

Hub and shroud selectors choose independent numerical inputs. Left-dragging the peak changes maximum thickness; right-dragging or Alt-left-dragging changes its location. NACA exposes a leading-radius handle and a trailing-thickness handle. For a rounded NACA edge the latter sits at the derived cap connection and moves as its thickness changes. Its alternate gesture edits the advanced wedge. Denton exposes its shoulder, rounding and fullness handles. Every handle highlights its corresponding descriptive sidebar field. Python previews only the edited distribution and input values during dragging; the remaining geometry rebuilds after release.

The shared [thickness_models.py](../../../turbodash/geometry/blade_parametrization/thickness_models.py) evaluates full signed thickness in metres through `full_thickness`. Its sampling helper includes the rounded-cap junction and cap-focused stations. The [figure generator](../generate_thickness_figures.py) calls those kernels and `build_impeller` directly; generated figures use a 200 mm reference length, 6 mm maximum thickness, maximum location 0.3, and 1 mm trailing connection/body thickness. The NACA reference leading radius is 0.2 mm; Denton's radius follows from its shoulder and rounding parameters.
