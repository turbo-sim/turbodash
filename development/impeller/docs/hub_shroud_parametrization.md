# Hub, shroud and nose parametrization

The meridional channel of an impeller is bounded by a hub curve and a shroud curve in the axial-radial plane. Turbodash provides four ways to construct these walls: elliptic arcs, four-point cubic Bezier curves, six-point quintic Bezier curves with zero endpoint curvature, and a custom seven-point Bezier family with an interior bow parameter. All four use the same inlet and outlet dimensions. They differ in the additional freedom available to shape the walls between those stations.

Elliptic arcs require only the common channel dimensions. Cubic Bezier curves add independently specified tangent angles and lengths. Quintic Bezier curves use the same inputs and additionally impose zero endpoint curvature. The custom bow family retains that endpoint condition and adds an interior-shaping scalar. The four-point cubic is the default parametrization. A separate nose construction closes the upstream hub on the axis. It adds two dimensions, axial length and tip radius, independently of the selected wall family.

| Parametrization | Additional parameters per wall | Total parameters for both walls |
| --- | --- | --- |
| Elliptic arcs | None | 7 |
| Four-point cubic Bezier | Two tangent angles and two tangent lengths | 15 |
| Quintic Bezier, zero endpoint curvature | Two tangent angles and two tangent lengths | 15 |
| Custom Bezier with bow | Two tangent angles, two tangent lengths, and one bow scalar | 17 |

The nose adds two parameters to each total; its six control points are derived rather than additional inputs. These counts include the two nominal station directions. Prescribing those directions as axial inlet and radial outlet removes two independent variables. In any Bezier family, inheriting the wall tangent angles from the nominal station directions removes another four.

The [angle distributions](angle_distributions.md) and [thickness parametrizations](thickness_parametrizations.md) define the blade sections inside this channel. The [3D blade construction](blade_construction.md) explains how the wall, angle and thickness definitions are combined.

## Parameters common to all four families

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

![Common channel parameters and station directions](../parametrization_figures/common_parameters.svg)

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

The four wall families below use identical endpoints. Their Bezier tangent lengths and angles are also identical, so differences in the interior curves result from the parametrization itself.

| Shared quantity | Value | Wall quantity | Hub | Shroud |
| --- | --- | --- | --- | --- |
| $R_{1h}$ | 50 mm | Inlet tangent length $L_0$ | 35 mm | 25 mm |
| $R_{1s}$ | 100 mm | Outlet tangent length $L_1$ | 40 mm | 30 mm |
| $R_2$ | 200 mm | Inlet tangent angle $\alpha_0$ | $0^\circ$ | $0^\circ$ |
| $Z_h$ | 140 mm | Outlet tangent angle $\alpha_1$ | $90^\circ$ | $90^\circ$ |
| $b_2$ | 20 mm | Bow $b$, bow family only | $+0.02$ | $-0.02$ |
| $(\phi_1,\phi_2)$ | $(0^\circ,90^\circ)$ | | | |

All plotted wall coordinates and control points are generated by the Python geometry classes. The [figure generator](../generate_parametrization_figures.py) and its [reference inputs and numerical checks](../parametrization_figures/reference_inputs_and_verification.json) accompany the figures.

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

![Elliptic hub and shroud arcs generated from the geometry code](../parametrization_figures/elliptic_arcs.svg)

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

![Cubic Bezier walls and independent tangent controls](../parametrization_figures/cubic_bezier.svg)

*Figure 3. Actual four-point control polygons and wall curves. The hub variations change the inlet angle from $0^\circ$ to $25^\circ$ at fixed $L_0=35$ mm, or change $L_0$ from 35 to 55 mm at fixed inlet angle.*

## Quintic Bezier curves with zero endpoint curvature

The standalone quintic family uses the same four inputs per wall as the cubic: two tangent angles $\alpha_0,\alpha_1$ and two Cartesian tangent lengths $L_0,L_1$. It has no bow parameter. Its six control points are determined by these inputs and the common endpoints; the two interior points are derived rather than freely specified.

### Endpoint conditions and construction

Write the Bernstein basis as $B_i^n(u)=\binom ni u^i(1-u)^{n-i}$ and let

$$
\mathbf W_5(u)=\sum_{i=0}^5B_i^5(u)\mathbf Q_i.
$$

The prescribed conditions are

$$
\mathbf W_5(0)=\mathbf A,\qquad \mathbf W_5(1)=\mathbf B,
$$

$$
\mathbf W_5'(0)=5L_0\mathbf t_0,\qquad
\mathbf W_5'(1)=5L_1\mathbf t_1,
$$

$$
\mathbf W_5''(0)=\mathbf0,\qquad \mathbf W_5''(1)=\mathbf0.
$$

For a quintic Bezier curve, the inlet derivatives are $5(\mathbf Q_1-\mathbf Q_0)$ and $20(\mathbf Q_2-2\mathbf Q_1+\mathbf Q_0)$; the outlet has corresponding expressions. Solving the conditions gives

$$
\begin{aligned}
\mathbf Q_0&=\mathbf A,&
\mathbf Q_1&=\mathbf A+L_0\mathbf t_0,&
\mathbf Q_2&=\mathbf A+2L_0\mathbf t_0,\\
\mathbf Q_3&=\mathbf B-2L_1\mathbf t_1,&
\mathbf Q_4&=\mathbf B-L_1\mathbf t_1,&
\mathbf Q_5&=\mathbf B.
\end{aligned}
$$

Thus $\|\mathbf Q_1-\mathbf Q_0\|=L_0$ and $\|\mathbf Q_5-\mathbf Q_4\|=L_1$: the lengths remain actual adjacent control-point distances. The plot labels these coefficients $P_0$ through $P_5$. Its tangent handles are at $P_1$ and $P_4$; $P_2$ and $P_3$ have no independent inputs.

### Geometric properties

Zero endpoint second derivatives give $\kappa(0)=\kappa(1)=0$ for nonzero tangent lengths. The wall therefore joins a straight tangent extension with geometric curvature continuity, $G^2$. Zero full second derivative is stronger than zero curvature alone; it is the particular boundary condition chosen for this family. It does not force zero curvature in the interior.

There are six scalar boundary conditions per coordinate: two endpoint positions, two first derivatives, and two second derivatives. A generic polynomial satisfying all six requires degree five, explaining the six coefficients. Compared with the four-point cubic, the quintic provides endpoint-curvature conditions without adding user parameters. For identical endpoint positions, angles, and adjacent control-point distances, its interior curve differs from the cubic and its endpoint derivative magnitudes are $5L_i$ rather than $3L_i$.

![Quintic Bezier walls, six-point polygons and zero endpoint curvature](../parametrization_figures/quintic_bezier.svg)

*Figure 4. Actual six-point quintic control polygons and wall curves for the reference hub and shroud. The curvature plot confirms zero curvature at both endpoints; the interior curvature remains free to vary.*

## Custom Bezier curves with bow

The bow family retains the two tangent angles and two Cartesian tangent lengths, and adds one dimensionless bow scalar $b$ per wall. Bow is always an available input in this family. The standalone quintic is the separate choice when no bow input is required.

### Quintic baseline and bow construction

The final bow curve uses seven degree-six coefficients. To keep $L_0,L_1$ equal to its actual adjacent control-point distances, its underlying quintic baseline uses endpoint derivative magnitudes $6L_i$. In terms of the standalone quintic just derived, define

$$
\widetilde{\mathbf W}_5(u;L_0,L_1)
=\mathbf W_5\!\left(u;\frac65L_0,\frac65L_1\right).
$$

Equivalently, its quintic coefficients $\widetilde{\mathbf Q}_i$ are the six equations above with each $L_i$ replaced by $6L_i/5$. Its endpoint second derivatives remain zero.

Let $\mathbf d=(d_z,d_r)=\mathbf B-\mathbf A$ and define the unnormalized chord normal $\mathbf N=(-d_r,d_z)$. Add a displacement with triple zeros at both endpoints,

$$
\mathbf W_6(u)=\widetilde{\mathbf W}_5(u)
+64b\,u^3(1-u)^3\mathbf N.
$$

The displacement and its first two derivatives vanish at $u=0$ and $u=1$. Bow therefore preserves endpoint positions, tangent vectors, and zero endpoint second derivatives. Its maximum magnitude at equal parameter $u$ occurs at $u=0.5$,

$$
\mathbf W_6(0.5)-\widetilde{\mathbf W}_5(0.5)=b\mathbf N,\qquad
\max_{0\le u\le1}\|\mathbf W_6(u)-\widetilde{\mathbf W}_5(u)\|
=|b|\,\|\mathbf B-\mathbf A\|.
$$

Positive bow moves the middle of the curve toward the left normal of the endpoint chord. This is a chord-normal displacement, rather than a displacement along the local curve normal. In the reference hub, $b=0.02$ gives the midpoint displacement $(-3.0,2.8)$ mm, with magnitude approximately 4.10 mm.

### Seven-point representation

Degree elevation expresses the quintic baseline exactly as a degree-six curve. Its coefficients obey

$$
\mathbf P_i=\frac{i}{6}\widetilde{\mathbf Q}_{i-1}
+\left(1-\frac{i}{6}\right)\widetilde{\mathbf Q}_i,\qquad i=1,\ldots,5,
$$

with $\mathbf P_0=\widetilde{\mathbf Q}_0$ and $\mathbf P_6=\widetilde{\mathbf Q}_5$. Since $B_3^6(u)=20u^3(1-u)^3$, the bow term changes only the middle coefficient by $\tfrac{16}{5}b\mathbf N$. The complete control polygon is therefore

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

When $b=0$, the wall is a quintic represented exactly by seven degree-elevated coefficients. Nonzero bow generally raises its degree to six. Equal angles and entered lengths in the standalone quintic and zero-bow family do not give identical curves: the degree-five and degree-six representations use endpoint derivative magnitudes $5L_i$ and $6L_i$, respectively, so that each input remains the actual first-to-second control-point distance in its selected representation. To reproduce a standalone quintic exactly in the zero-bow family, use $L_i^{\mathrm{bow}}=\tfrac56L_i^{\mathrm{quintic}}$ and $b=0$.

![Custom Bezier walls and the effect of bow](../parametrization_figures/smooth_bezier_bow.svg)

*Figure 5. Seven-point control polygons for the reference hub and shroud. The hub comparison uses $b=-0.02$, $0$, and $+0.02$ with fixed endpoints, angles, and lengths. Bow changes the interior while preserving zero endpoint curvature.*

The zero-curvature quintic and bow construction are Turbodash choices within the Bernstein-Bezier framework. Casey and Robinson describe cubic and quartic contours as sufficient for typical impeller walls, and Romei et al. use four-point Bezier contours. The boundary conditions and bow term above are not an identical reproduction of either published parametrization.

## Nose parametrization

The nose is a surface of revolution defined by a meridional curve from the axis to the upstream hub. Its two independent inputs are:

| Symbol | Definition | Geometric effect | App default |
| --- | --- | --- | --- |
| $L$ | Axial nose length | Sets the tip position relative to the hub connection | 90 mm |
| $\rho$ | Physical radius of curvature at the axis tip | Sets local roundness; a larger radius produces a blunter tip | 280 mm |

The stored parameters are `disk.nose_length_m` and `disk.nose_tip_radius_m`. The nose uses a quintic Bezier curve with six derived coefficients. Six coefficients do not mean six independently specified points: position, tangent, and curvature conditions determine them from $L$, $\rho$, and the existing hub geometry. The channel wall and blade definitions remain independent of the nose.

### Endpoint geometry and curvature

Let the connection to the upstream hub be $\mathbf B=(z_B,R)$, with forward unit tangent $\mathbf t_B=(t_z,t_r)$ and signed meridional curvature $\kappa_B$. Define its left normal as $\mathbf n_B=(-t_r,t_z)$. The axis tip, radial tip tangent, and tip normal are

$$
\mathbf A=(z_B-L,0),\qquad
\mathbf t_0=(0,1),\qquad
\mathbf n_0=(-1,0).
$$

For a curve oriented from tip to hub, signed curvature is

$$
\kappa(u)=\frac{z'(u)r''(u)-r'(u)z''(u)}
{\left(z'(u)^2+r'(u)^2\right)^{3/2}}.
$$

The tip condition is $\kappa_0=-1/\rho$. In local radial coordinates it gives

$$
z(r)=z_B-L+\frac{r^2}{2\rho}+O(r^3).
$$

The radial tangent and prescribed finite tip radius therefore produce a smooth pole when the meridional curve is revolved about the axis.

### Quintic construction

For $L>0$, the implementation chooses two positive parameter speeds from the geometry:

$$
v_0=\frac54\sqrt{L\rho},\qquad
v_B=\frac{3/2}{\sqrt{(t_z/L)^2+(t_r/R)^2}}.
$$

These are deterministic scales, not extra inputs. The tip speed grows smoothly with roundness without an upper bound; the connection speed uses both axial and radial dimensions and stays finite for a radial hub tangent. The endpoint derivatives and second derivatives are prescribed as

$$
\begin{aligned}
\mathbf N'(0)&=v_0\mathbf t_0,&
\mathbf N''(0)&=\kappa_0v_0^2\mathbf n_0,\\
\mathbf N'(1)&=v_B\mathbf t_B,&
\mathbf N''(1)&=\kappa_Bv_B^2\mathbf n_B.
\end{aligned}
$$

For a degree-five Bezier curve, $\mathbf N'(0)=5(\mathbf N_1-\mathbf N_0)$ and $\mathbf N''(0)=20(\mathbf N_2-2\mathbf N_1+\mathbf N_0)$, with corresponding expressions at the other end. Solving these endpoint conditions gives

$$
\begin{aligned}
\mathbf N_0&=\mathbf A,\\
\mathbf N_1&=\mathbf A+\frac{v_0}{5}\mathbf t_0,\\
\mathbf N_2&=2\mathbf N_1-\mathbf A+
\frac{\kappa_0v_0^2}{20}\mathbf n_0,\\
\mathbf N_3&=2\mathbf N_4-\mathbf B+
\frac{\kappa_Bv_B^2}{20}\mathbf n_B,\\
\mathbf N_4&=\mathbf B-\frac{v_B}{5}\mathbf t_B,\\
\mathbf N_5&=\mathbf B.
\end{aligned}
$$

The resulting curve is

$$
\mathbf N(u)=\sum_{i=0}^{5}B_i^5(u)\mathbf N_i,\qquad 0\le u\le1.
$$

Its endpoint position, unit tangent, and signed curvature match the hub exactly: this is geometric curvature continuity, $G^2$. Equal parameter speeds across separately parametrized curves are not required, so the join is not described as parametric $C^2$. At a join away from the axis, matching radius and tangent also matches the circumferential principal curvature of the revolved surfaces; matching meridional curvature matches the other principal curvature.

A general pair of endpoint positions, first derivatives, and second derivatives imposes six scalar conditions per coordinate, requiring a polynomial of degree five. A four-point cubic cannot independently satisfy all these conditions. The extra nose coefficients encode the constraints rather than adding user inputs.

### Length and roundness handles

Moving $\mathbf N_0$ axially changes $L$ while preserving $\rho$. The first control point $\mathbf N_1$ is on the radial tip tangent. Its distance from the axis is

$$
s=\frac{v_0}{5}=\frac14\sqrt{L\rho},\qquad s>0.
$$

This gives a monotonic roundness handle. Solving for the physical radius gives

$$
\rho=\frac{16s^2}{L}.
$$

Moving $\mathbf N_1$ radially therefore changes $\rho$ while preserving $L$. Points $\mathbf N_2$ through $\mathbf N_5$ follow from the endpoint conditions. Any positive finite $s$ gives a positive finite $\rho$: there is no limit at half the hub radius, at the hub radius, or at any other prescribed height. Large values may produce bulges, folds, or intersections, but they do not remove the polynomial solution. The workbench displays these shapes without using intersection or mesh-feasibility checks to restrict nose editing. Setting $L=0$ selects a flat front; the rounded-nose construction and radius handle are then inactive.

### Connection through an upstream hub extension

The disk may begin upstream of the nominal channel inlet to cover the rounded blade-root extent. Let $\mathbf H$ be the nominal hub inlet and $\mathbf E=\mathbf H-D\mathbf t_H$ the upstream connection, with $D>0$, tangent $\mathbf t_H$, normal $\mathbf n_H$, and actual hub-inlet curvature $\kappa_H$. A straight extension would have zero curvature and would not match a curved hub at $\mathbf H$.

The implementation replaces that disk continuation with the derived quintic

$$
\mathbf C(u)=\mathbf E+Du\mathbf t_H
+\frac12\kappa_HD^2u^3(1-u)^2\mathbf n_H.
$$

The added term and its first derivative vanish at both ends. Its second derivative is zero at $u=0$ and $\kappa_HD^2\mathbf n_H$ at $u=1$. Consequently,

$$
\begin{aligned}
\mathbf C(0)&=\mathbf E,&\mathbf C(1)&=\mathbf H,\\
\mathbf C'(0)&=D\mathbf t_H,&\mathbf C'(1)&=D\mathbf t_H,\\
\kappa_C(0)&=0,&\kappa_C(1)&=\kappa_H.
\end{aligned}
$$

The nose then joins $\mathbf E$ with $\kappa_B=0$, and the continuation joins the actual hub with $\kappa_H$. Both joins are $G^2$. When $\kappa_H=0$, the continuation is exactly straight. Without an upstream extension, the nose joins $\mathbf H$ directly using its actual tangent and curvature. This construction adds no independent parameter and changes only the upstream disk continuation, leaving the channel and blade curves intact.

![Nose coefficients, curvature continuity, and independent length and roundness variations](../parametrization_figures/nose.svg)

*Figure 6. Nose and continuation generated from the default example's actual cubic hub, using $L=90$ mm and $\rho=280$ mm. The connection radius is approximately 95.565 mm and the upstream blade-root extent is approximately 0.048 mm. The control polygon shows all six derived nose coefficients. The curvature panel includes a close view of the short continuation; the lower panels vary length and roundness independently, including a radius handle beyond the hub radius.*

## References

1. Casey, M. V. (1983). *A Computational Geometry for the Blades and Internal Flow Channels of Centrifugal Compressors*. Journal of Engineering for Power, 105(2), 288-295. [DOI](https://doi.org/10.1115/1.3227414).
2. Casey, M., and Robinson, C. (2021). *Radial Flow Turbocompressors: Design, Analysis, and Applications*. Section 14.4.3, pp. 473-474. [DOI](https://doi.org/10.1017/9781108241663).
3. Romei, A., Gaetani, P., and Persico, G. (2023). *Guidelines for the Aerodynamic Design of sCO2 Centrifugal Compressor Stages*. Journal of Engineering for Gas Turbines and Power, 145(11), 111014. Section 2 and Fig. 1. [DOI](https://doi.org/10.1115/1.4063311).

The implemented equations are defined in [station parameters](../../../turbodash/geometry/impeller/meridional/parameters.py), [wall curves](../../../turbodash/geometry/impeller/meridional/curves.py), [channel correspondence](../../../turbodash/geometry/impeller/meridional/channel.py), [nose construction](../../../turbodash/geometry/impeller/nose.py), and [disk assembly](../../../turbodash/geometry/impeller/disk.py).
