# Hub and shroud parametrization

The meridional channel of an impeller is bounded by a hub curve and a shroud curve in the axial-radial plane. Turbodash provides three ways to construct these walls: elliptic arcs, four-point cubic Bezier curves, and a custom smooth Bezier family with an interior bow parameter. All three use the same inlet and outlet dimensions. They differ in the additional freedom available to shape the walls between those stations.

Elliptic arcs require only the common channel dimensions. Cubic Bezier curves add independently specified tangent angles and lengths. The custom family adds bow and imposes zero curvature at the wall endpoints. The four-point cubic is the default parametrization.

| Parametrization | Additional parameters per wall | Total parameters for both walls |
| --- | --- | --- |
| Elliptic arcs | None | 7 |
| Four-point cubic Bezier | Two tangent angles and two tangent lengths | 15 |
| Custom smooth Bezier with bow | Two tangent angles, two tangent lengths, and one bow scalar | 17 |

These counts include the two nominal station directions. Prescribing those directions as axial inlet and radial outlet removes two independent variables. In either Bezier family, inheriting the wall tangent angles from the nominal station directions removes another four.

## Parameters common to all three families

### Coordinates and station dimensions

A point is written as $\mathbf x=(z,r)$, where $z$ is the axial coordinate and $r$ is the radius. All lengths in an equation use the same unit. The figures use millimetres; the Python geometry interface stores lengths in metres. Angles are measured from the positive axial direction toward the positive radial direction.

| Symbol | Definition |
| --- | --- |
| $R_{1h}$ | Hub radius at the inlet |
| $R_{1s}$ | Shroud radius at the inlet |
| $R_2$ | Radius of the midpoint of the outlet station |
| $b_2$ | Outlet width, measured along the straight station connecting hub and shroud |
| $Z_h$ | Axial position of the hub outlet |
| $\phi_1$ | Nominal inlet direction, normal to the inlet station |
| $\phi_2$ | Nominal outlet direction, normal to the outlet station |

Define the unit direction and its left normal by

$$
\mathbf t(\phi)=(\cos\phi,\sin\phi),\qquad
\mathbf n(\phi)=(-\sin\phi,\cos\phi).
$$

The inlet midpoint lies at $z=0$. Let $\Delta R_1=R_{1s}-R_{1h}$ and write the inlet endpoints as $\mathbf A_h=(a,R_{1h})$ and $\mathbf A_s=(-a,R_{1s})$. The inlet connector is perpendicular to $\mathbf t(\phi_1)$, so

$$
(\mathbf A_s-\mathbf A_h)\cdot\mathbf t(\phi_1)
=-2a\cos\phi_1+\Delta R_1\sin\phi_1=0.
$$

It follows that

$$
a=\frac{\Delta R_1}{2}\tan\phi_1,\qquad
\mathbf A_h=(a,R_{1h}),\qquad
\mathbf A_s=(-a,R_{1s}).
$$

This station definition requires $\cos\phi_1\ne0$. An exactly radial inlet cannot be represented by this construction with two distinct prescribed inlet radii.

At the outlet, let $\mathbf O_2=(Z_c,R_2)$ denote the station midpoint. Its endpoints are

$$
\mathbf B_h=\mathbf O_2-\frac{b_2}{2}\mathbf n(\phi_2),\qquad
\mathbf B_s=\mathbf O_2+\frac{b_2}{2}\mathbf n(\phi_2).
$$

Since the hub outlet axial position is $Z_h$, the midpoint coordinate is $Z_c=Z_h-\tfrac12b_2\sin\phi_2$. Thus,

$$
\mathbf B_h=\left(Z_h,R_2-\frac{b_2}{2}\cos\phi_2\right),\qquad
\mathbf B_s=\left(Z_h-b_2\sin\phi_2,R_2+\frac{b_2}{2}\cos\phi_2\right).
$$

For an axial inlet and radial outlet, $\phi_1=0$ and $\phi_2=90^\circ$. Both inlet points then have $z=0$, both outlet points have radius $R_2$, and the shroud outlet lies $b_2$ upstream of the hub outlet. At an inclined outlet, $R_2$ remains the midpoint radius.

![Common channel parameters and station directions](parametrization_figures/common_parameters.svg)

*Figure 1. Channel dimensions and endpoint construction. The standard and inclined cases are evaluated from the same station-definition code used to construct the walls.*

### Correspondence between the walls

For either wall, let $\mathbf W(u)$ describe its curve for $0\le u\le1$. The hub and shroud generally have different lengths. Their correspondence across the channel is defined by equal fractions of physical wall arclength,

$$
\ell_w(u)=\int_0^u\|\mathbf W_w'(\xi)\|\,d\xi,\qquad
s=\frac{\ell_w(u)}{\ell_w(1)},\qquad w\in\{h,s\}.
$$

Writing the arclength-parametrized walls as $\mathbf H(s)$ and $\mathbf S(s)$, a point within the channel is

$$
\mathbf X(s,v)=(1-v)\mathbf H(s)+v\mathbf S(s),\qquad 0\le s,v\le1.
$$

Here $v=0$ is the hub and $v=1$ is the shroud. Equal values of the curve parameter $u$ need not correspond to equal fractions of arclength.

### Reference geometry used in the figures

The three wall families below use identical endpoints. Their Bezier tangent lengths and angles are also identical, so differences in the interior curves result from the parametrization itself.

| Shared quantity | Value | Wall quantity | Hub | Shroud |
| --- | --- | --- | --- | --- |
| $R_{1h}$ | 50 mm | Inlet tangent length $L_0$ | 35 mm | 25 mm |
| $R_{1s}$ | 100 mm | Outlet tangent length $L_1$ | 40 mm | 30 mm |
| $R_2$ | 200 mm | Inlet tangent angle $\alpha_0$ | $0^\circ$ | $0^\circ$ |
| $Z_h$ | 140 mm | Outlet tangent angle $\alpha_1$ | $90^\circ$ | $90^\circ$ |
| $b_2$ | 20 mm | Bow $b$, custom family only | $+0.02$ | $-0.02$ |
| $(\phi_1,\phi_2)$ | $(0^\circ,90^\circ)$ | | | |

All plotted wall coordinates and control points are generated by the Python geometry classes. The [figure generator](generate_parametrization_figures.py) and its [reference inputs and numerical checks](parametrization_figures/reference_inputs_and_verification.json) accompany the figures.

## Elliptic arcs

The elliptic family introduces no additional wall-shape parameters. The endpoints and nominal station directions determine each arc.

### Axial inlet and radial outlet

For one wall, write its endpoints as $\mathbf A=(z_A,r_A)$ and $\mathbf B=(z_B,r_B)$. With axial inlet and radial outlet tangents, define the signed axial extent $a_z=z_B-z_A$ and radial rise $a_r=r_B-r_A$. The quarter ellipse is

$$
z(u)=z_A+a_z\sin\left(\frac{\pi u}{2}\right),\qquad
r(u)=r_B-a_r\cos\left(\frac{\pi u}{2}\right),\qquad 0\le u\le1.
$$

For nonzero semiaxes, eliminating $u$ gives

$$
\left(\frac{z-z_A}{a_z}\right)^2+
\left(\frac{r-r_B}{a_r}\right)^2=1.
$$

The centre is $(z_A,r_B)$ and the semiaxis lengths are $|a_z|$ and $|a_r|$. Differentiation gives

$$
\mathbf W_e'(0)=\frac{\pi}{2}(a_z,0),\qquad
\mathbf W_e'(1)=\frac{\pi}{2}(0,a_r),
$$

which supplies the axial inlet and radial outlet tangent lines. A circle results when $|a_z|=|a_r|$; imposing a circle therefore links the endpoint dimensions rather than adding a shape parameter.

### Inclined station directions

For nonparallel station directions, resolve the endpoint chord into two vectors,

$$
\mathbf d=\mathbf B-\mathbf A
=\lambda_0\mathbf t(\phi_1)+\lambda_1\mathbf t(\phi_2)
=\mathbf E+\mathbf F.
$$

Using the planar determinant $\det(\mathbf a,\mathbf b)=a_zb_r-a_rb_z$,

$$
\lambda_0=\frac{\det(\mathbf d,\mathbf t(\phi_2))}
{\sin(\phi_2-\phi_1)},\qquad
\lambda_1=\frac{\det(\mathbf t(\phi_1),\mathbf d)}
{\sin(\phi_2-\phi_1)}.
$$

The generalized arc is

$$
\mathbf W_e(u)=\mathbf A
+\mathbf E\sin\left(\frac{\pi u}{2}\right)
+\mathbf F\left[1-\cos\left(\frac{\pi u}{2}\right)\right].
$$

Its centre is $\mathbf C=\mathbf A+\mathbf F$. With $\mathbf M=[\mathbf E\;\mathbf F]$, the regular curve satisfies

$$
\left\|\mathbf M^{-1}(\mathbf W_e-\mathbf C)\right\|^2=1,
$$

showing that it is an affine image of a circle. Its endpoint tangent vectors are $\tfrac\pi2\mathbf E$ and $\tfrac\pi2\mathbf F$, parallel to the nominal station directions. The generalized ellipse is circular when $\mathbf E\cdot\mathbf F=0$ and $\|\mathbf E\|=\|\mathbf F\|$.

Parallel station directions do not determine this construction. When $|\sin(\phi_2-\phi_1)|<10^{-10}$, the implementation uses the axis-aligned quarter ellipse through the same endpoints.

![Elliptic hub and shroud arcs generated from the geometry code](parametrization_figures/elliptic_arcs.svg)

*Figure 2. Elliptic walls for the shared reference geometry. The separate circular example illustrates the equal-semiaxis condition.*

## Four-point cubic Bezier curves

The cubic family adds four parameters to each wall: inlet and outlet tangent angles $\alpha_0,\alpha_1$, and Cartesian tangent lengths $L_0,L_1$. The wall angles may differ from the nominal station directions. The lengths are measured directly from an endpoint to its adjacent control point.

### Control-point construction

Define the unit wall tangents

$$
\mathbf t_0=(\cos\alpha_0,\sin\alpha_0),\qquad
\mathbf t_1=(\cos\alpha_1,\sin\alpha_1).
$$

A cubic Bezier curve interpolates its first and last control points. Its endpoint tangent vectors are three times the adjacent polygon edges. Prescribing the endpoints, tangent directions, and edge lengths therefore gives

$$
\mathbf C_0=\mathbf A,\qquad
\mathbf C_1=\mathbf A+L_0\mathbf t_0,\qquad
\mathbf C_2=\mathbf B-L_1\mathbf t_1,\qquad
\mathbf C_3=\mathbf B.
$$

The wall is

$$
\mathbf W_3(u)=(1-u)^3\mathbf C_0
+3u(1-u)^2\mathbf C_1
+3u^2(1-u)\mathbf C_2
+u^3\mathbf C_3.
$$

Consequently,

$$
\mathbf W_3'(0)=3L_0\mathbf t_0,\qquad
\mathbf W_3'(1)=3L_1\mathbf t_1,
$$

and

$$
\|\mathbf C_1-\mathbf C_0\|=L_0,\qquad
\|\mathbf C_3-\mathbf C_2\|=L_1.
$$

Changing an angle rotates its adjacent control point around the endpoint without changing the entered length. Changing a length moves that point along the specified tangent. The dotted polygon connects the four control points; the wall generally passes through only its two endpoints.

### Geometric properties

The endpoint second derivatives are

$$
\mathbf W_3''(0)=6(\mathbf d-2L_0\mathbf t_0-L_1\mathbf t_1),\qquad
\mathbf W_3''(1)=6(-\mathbf d+L_0\mathbf t_0+2L_1\mathbf t_1).
$$

For a regular planar curve, signed curvature is

$$
\kappa(u)=\frac{\det(\mathbf W'(u),\mathbf W''(u))}
{\|\mathbf W'(u)\|^3}.
$$

Cubic endpoint curvature is therefore generally nonzero and changes with the tangent lengths. The four-point family prescribes endpoint positions and tangent directions without separately constraining endpoint curvature.

![Cubic Bezier walls and independent tangent controls](parametrization_figures/cubic_bezier.svg)

*Figure 3. Actual four-point control polygons and wall curves. The hub variations change the inlet angle from $0^\circ$ to $25^\circ$ at fixed $L_0=35$ mm, or change $L_0$ from 35 to 55 mm at fixed inlet angle.*

## Custom smooth Bezier curves with bow

The custom family retains the two tangent angles and two Cartesian lengths, and adds one dimensionless bow scalar $b$ per wall. It imposes zero full second-derivative vectors at both endpoints. For nonzero tangent lengths, this gives zero endpoint curvature and curvature-continuous joins to straight tangent extensions.

### Quintic baseline

Write the Bernstein basis as $B_i^n(u)=\binom ni u^i(1-u)^{n-i}$. Begin with a quintic curve

$$
\mathbf W_5(u)=\sum_{i=0}^5B_i^5(u)\mathbf Q_i.
$$

The chosen endpoint conditions are

$$
\mathbf W_5(0)=\mathbf A,\qquad \mathbf W_5(1)=\mathbf B,
$$

$$
\mathbf W_5'(0)=6L_0\mathbf t_0,\qquad
\mathbf W_5'(1)=6L_1\mathbf t_1,
$$

$$
\mathbf W_5''(0)=\mathbf0,\qquad \mathbf W_5''(1)=\mathbf0.
$$

The factor six in the first derivatives makes $L_0$ and $L_1$ the adjacent control-point distances in the final degree-six representation. For a quintic Bezier curve, the first derivative at the inlet is $5(\mathbf Q_1-\mathbf Q_0)$ and the second is $20(\mathbf Q_2-2\mathbf Q_1+\mathbf Q_0)$. Applying the corresponding conditions at both ends determines

$$
\begin{aligned}
\mathbf Q_0&=\mathbf A,&
\mathbf Q_1&=\mathbf A+\frac65L_0\mathbf t_0,&
\mathbf Q_2&=\mathbf A+\frac{12}{5}L_0\mathbf t_0,\\
\mathbf Q_3&=\mathbf B-\frac{12}{5}L_1\mathbf t_1,&
\mathbf Q_4&=\mathbf B-\frac65L_1\mathbf t_1,&
\mathbf Q_5&=\mathbf B.
\end{aligned}
$$

There are six scalar boundary conditions per coordinate: two endpoint values, two first derivatives, and two second derivatives. A generic polynomial satisfying all six requires degree five. This is the reason for the quintic baseline. Zero full second derivative is stronger than zero curvature alone; it is a chosen property of this family.

### Bow construction

Let $\mathbf d=(d_z,d_r)=\mathbf B-\mathbf A$ and define the unnormalized chord normal $\mathbf N=(-d_r,d_z)$. Add a displacement with triple zeros at both endpoints,

$$
\mathbf W_6(u)=\mathbf W_5(u)
+64b\,u^3(1-u)^3\mathbf N.
$$

The displacement and its first two derivatives vanish at $u=0$ and $u=1$. Bow therefore preserves endpoint positions, tangent vectors, and zero endpoint second derivatives. Its maximum magnitude at equal parameter $u$ occurs at $u=0.5$,

$$
\mathbf W_6(0.5)-\mathbf W_5(0.5)=b\mathbf N,\qquad
\max_{0\le u\le1}\|\mathbf W_6(u)-\mathbf W_5(u)\|
=|b|\,\|\mathbf B-\mathbf A\|.
$$

Positive bow moves the middle of the curve toward the left normal of the endpoint chord. This is a chord-normal displacement, rather than a displacement along the local curve normal. In the reference hub, $b=0.02$ gives the midpoint displacement $(-3.0,2.8)$ mm, with magnitude approximately 4.10 mm.

### Seven-point representation

Degree elevation expresses the quintic exactly as a degree-six curve. Its coefficients obey

$$
\mathbf P_i=\frac{i}{6}\mathbf Q_{i-1}
+\left(1-\frac{i}{6}\right)\mathbf Q_i,\qquad i=1,\ldots,5,
$$

with $\mathbf P_0=\mathbf Q_0$ and $\mathbf P_6=\mathbf Q_5$. Since $B_3^6(u)=20u^3(1-u)^3$, the bow term changes only the middle coefficient by $\tfrac{16}{5}b\mathbf N$. The complete control polygon is therefore

$$
\begin{aligned}
\mathbf P_0&=\mathbf A,\\
\mathbf P_1&=\mathbf A+L_0\mathbf t_0,\\
\mathbf P_2&=\mathbf A+2L_0\mathbf t_0,\\
\mathbf P_3&=\frac{\mathbf A+\mathbf B}{2}
+\frac65(L_0\mathbf t_0-L_1\mathbf t_1)
+\frac{16}{5}b\mathbf N,\\
\mathbf P_4&=\mathbf B-2L_1\mathbf t_1,\\
\mathbf P_5&=\mathbf B-L_1\mathbf t_1,\\
\mathbf P_6&=\mathbf B.
\end{aligned}
$$

The resulting wall is $\mathbf W_6(u)=\sum_{i=0}^6B_i^6(u)\mathbf P_i$. Points $\mathbf P_2$, $\mathbf P_3$, and $\mathbf P_4$ are derived from the same five wall parameters; they introduce no independently specified coordinates. The bow handle lies on the curve at $\mathbf W_6(0.5)$ and generally differs from the middle control point $\mathbf P_3$.

When $b=0$, the wall is a quintic represented exactly by seven degree-elevated coefficients. Nonzero bow generally raises its degree to six. Compared with the cubic, this family provides the additional endpoint-curvature condition and interior bow while retaining direct control of tangent angles and Cartesian lengths. Equal lengths and angles in the two families do not imply identical interior curves or endpoint derivative magnitudes: the cubic derivatives have magnitude $3L_i$, whereas the custom derivatives have magnitude $6L_i$.

![Custom smooth Bezier walls and the effect of bow](parametrization_figures/smooth_bezier_bow.svg)

*Figure 4. Seven-point control polygons for the reference hub and shroud. The hub comparison uses $b=-0.02$, $0$, and $+0.02$ with fixed endpoints, angles, and lengths. Bow changes the interior while preserving zero endpoint curvature.*

The custom family is a Turbodash construction. Casey's Bernstein-Bezier framework provides the general geometric approach; Casey and Robinson describe cubic and quartic contours as sufficient for typical impeller walls, and Romei et al. use four-point Bezier contours. The quintic boundary conditions and degree-six bow term above are the particular construction used here, rather than an identical reproduction of either published parametrization.

## References

1. Casey, M. V. (1983). *A Computational Geometry for the Blades and Internal Flow Channels of Centrifugal Compressors*. Journal of Engineering for Power, 105(2), 288-295. [DOI](https://doi.org/10.1115/1.3227414).
2. Casey, M., and Robinson, C. (2021). *Radial Flow Turbocompressors: Design, Analysis, and Applications*. Section 14.4.3, pp. 473-474. [DOI](https://doi.org/10.1017/9781108241663).
3. Romei, A., Gaetani, P., and Persico, G. (2023). *Guidelines for the Aerodynamic Design of sCO2 Centrifugal Compressor Stages*. Journal of Engineering for Gas Turbines and Power, 145(11), 111014. Section 2 and Fig. 1. [DOI](https://doi.org/10.1115/1.4063311).

The implemented equations are defined in [station parameters](../../turbodash/geometry/impeller/meridional/parameters.py), [wall curves](../../turbodash/geometry/impeller/meridional/curves.py), and [channel correspondence](../../turbodash/geometry/impeller/meridional/channel.py).
