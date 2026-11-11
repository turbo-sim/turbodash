"""Independent geometric regularity probes; does not change the geometry kernel.

Run from the repository root with .venv/Scripts/python.exe. These probes check
limits and derivative jumps; they are not a continuous intersection proof.
"""
from __future__ import annotations

from copy import deepcopy
import json
from math import factorial
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))
from turbodash.geometry.impeller import build_impeller, build_disk, load_config
from turbodash.geometry.impeller.geometry import _build_section, _interpolate_section
from turbodash.geometry.impeller.output import blade_surface
from turbodash.geometry.blade_parametrization.geometry import denton_thickness


def angle(a, b):
    a, b = np.asarray(a), np.asarray(b)
    return float(np.rad2deg(np.arctan2(np.linalg.norm(np.cross(a, b)), np.dot(a, b))))


def evaluate(g, v, u, side="plus", overrides=None):
    # Retain exact endpoints because TE stacking uses the final sample.
    u = np.asarray(u)
    control = _interpolate_section(g.config, g.mapping, v)
    if overrides:
        control["thickness"].update(overrides)
    result = _build_section(g.mapping, control, np.r_[0., u, .5, 1.],
                            g.config["numerics"]["integration_points"],
                            g.blade_count, False, rake=g.rake_control)
    return getattr(result, side)[1:-2]


def weights(offsets, order):
    offsets = np.asarray(offsets, dtype=float)
    matrix = np.vstack([offsets ** i for i in range(len(offsets))])
    rhs = np.zeros(len(offsets))
    rhs[order] = factorial(order)
    return np.linalg.solve(matrix, rhs)


def derivatives(fun, x, h, direction):
    offsets = direction * np.arange(5)
    points = fun(x + h * offsets)
    return (weights(offsets, 1) @ points / h,
            weights(offsets, 2) @ points / h ** 2)


def curvature(first, second):
    return float(np.linalg.norm(np.cross(first, second)) / np.linalg.norm(first) ** 3)


def shoulder_probe(g, exponent):
    values = []
    for h in (1e-3, 1e-4, 1e-5, 1e-6):
        fun = lambda u: evaluate(g, .5, u, overrides={"leading_edge_rounding_exponent": exponent})
        left = derivatives(fun, .08, h, -1)
        right = derivatives(fun, .08, h, 1)
        values.append(dict(h=h, tangent_jump_deg=angle(left[0], right[0]),
                           left_curvature_per_m=curvature(*left),
                           right_curvature_per_m=curvature(*right)))
    return values


def span_probe(g, u=.3, v=.5):
    values = []
    du = 1e-5
    su = (evaluate(g, v, [u + du])[0] - evaluate(g, v, [u - du])[0]) / (2 * du)
    center = evaluate(g, v, [u])[0]
    for h in (1e-3, 1e-4, 1e-5, 1e-6):
        left = (center - evaluate(g, v-h, [u])[0]) / h
        right = (evaluate(g, v+h, [u])[0] - center) / h
        values.append(dict(h=h, span_tangent_jump_deg=angle(left, right),
                           surface_normal_jump_deg=angle(np.cross(su, left), np.cross(su, right))))
    return values


def body_peak_probe(g, exponent):
    values = []
    for h in (1e-3, 1e-4, 1e-5, 1e-6):
        fun = lambda u: evaluate(g, .5, u, overrides={"shape_exponent": exponent})
        left, right = derivatives(fun, .3, h, -1), derivatives(fun, .3, h, 1)
        values.append(dict(h=h, tangent_jump_deg=angle(left[0], right[0]),
                           left_curvature_per_m=curvature(*left),
                           right_curvature_per_m=curvature(*right)))
    return values


def nose_chart_probe(g, location):
    """Regular signed sqrt(u) parameter on joined LE section contour.

    Direct chart evaluation avoids mapping table roundoff overwhelming extremely
    small physical differences. Even when q-coordinate tangential acceleration
    diverges, its geometric curvature can have a finite limit.
    """
    control = _interpolate_section(g.config, g.mapping, .5)
    control["thickness"]["maximum_thickness_location"] = location
    # Chord normalization only fixes units; it does not change regularity.
    from turbodash.geometry.impeller.config import section_parameters
    par = section_parameters(control, g.mapping.section(.5).length_m)["thickness"]
    values = []
    for q in (1e-2, 1e-3, 1e-4, 1e-5, 1e-6):
        h = q * .05
        offsets = np.arange(-2, 3)
        qs = q + offsets*h
        full = denton_thickness(qs**2, par)[1]
        curve = np.c_[qs**2, full/2, np.zeros_like(qs)]
        first = weights(offsets, 1) @ curve / h
        second = weights(offsets, 2) @ curve / h**2
        values.append(dict(sqrt_u=q, developed_nondimensional_curvature=curvature(first, second)))
    limiting_curvature=8*par["leading_edge_fraction"]/(par["leading_edge_rounding_exponent"]*par["leading_edge_thickness_ratio"]**2)
    return dict(p=float(np.log(.5)/np.log(location)),
                limiting_developed_nondimensional_curvature=limiting_curvature,
                samples=values)


def pchip_jumps(pp):
    knots = pp.x[1:-1]
    eps = np.diff(pp.x).min() * 1e-7
    first = np.abs(pp.derivative(1)(knots-eps) - pp.derivative(1)(knots+eps))
    second = np.abs(pp.derivative(2)(knots-eps) - pp.derivative(2)(knots+eps))
    return dict(max_first_derivative_difference=float(first.max()),
                max_second_derivative_jump=float(second.max()))


def rounded_seam_probe(g, edge):
    """Compare surface normals/principal curvatures across regularized seam.

    Use signed q=sqrt(u) at LE, sqrt(1-u) at TE, with minus side at q<0.
    Fundamental forms are independently estimated in actual Cartesian space.
    """
    def point(q, v):
        u = q*q if edge == "leading" else 1-q*q
        return evaluate(g, v, [u], side="plus" if q >= 0 else "minus")[0]

    def form(q, v=.5):
        hq, hv = max(abs(q)*.05, 1e-7), 1e-4
        offsets = np.arange(-2,3)
        sq = np.array([point(q+o*hq,v) for o in offsets])
        sv = np.array([point(q,v+o*hv) for o in offsets])
        dq = weights(offsets,1)@sq/hq
        dv = weights(offsets,1)@sv/hv
        dqq = weights(offsets,2)@sq/hq**2
        dvv = weights(offsets,2)@sv/hv**2
        dqv = (point(q+hq,v+hv)-point(q+hq,v-hv)-point(q-hq,v+hv)+point(q-hq,v-hv))/(4*hq*hv)
        normal = np.cross(dq,dv)
        normal /= np.linalg.norm(normal)
        first = np.array([[dq@dq,dq@dv],[dq@dv,dv@dv]])
        second = np.array([[normal@dqq,normal@dqv],[normal@dqv,normal@dvv]])
        eigenvalues = np.sort(np.linalg.eigvals(np.linalg.solve(first,second)).real)
        return normal, eigenvalues

    values=[]
    for q in (1e-2,3e-3,1e-3,3e-4,1e-4):
        plus,minus=form(q),form(-q)
        values.append(dict(sqrt_distance_to_edge=q,
                           normal_angle_difference_deg=angle(plus[0],minus[0]),
                           plus_principal_curvatures_per_m=plus[1].tolist(),
                           minus_principal_curvatures_per_m=minus[1].tolist()))
    # Evaluate one-sided limiting seam tangent using the actual lookup slopes,
    # separately from ideal channel tangent-extension slopes.
    v=.5
    sm=g.mapping.section(v)
    end=0 if edge=="leading" else 1
    s=float(end)
    zrs=[]
    for wall in (g.channel.hub,g.channel.shroud):
        t=np.clip(wall._u_from_s(s),0.,1.)
        zrs.append(wall.derivative(t)*wall._u_from_s.derivative(1)(s))
    raw=sm._leading_prime+(0 if end==0 else sm.prime_length)
    interior_zrp=((1-v)*zrs[0]+v*zrs[1])*sm._extent*sm._inverse.derivative(1)(raw)
    r=sm._endpoints[end,1]
    extension_zrp=sm._tangents[end]/sm._speeds[end]*r
    control=_interpolate_section(g.config,g.mapping,v)
    beta=np.deg2rad(control["camberline"]["inlet_metal_angle_deg" if end==0 else "outlet_metal_angle_deg"])
    section=_build_section(g.mapping,control,np.array([0.,.5,1.]),g.config["numerics"]["integration_points"],g.blade_count,False,rake=g.rake_control)
    theta=section.theta[0 if end==0 else -1]
    circum=np.array([-np.sin(theta),np.cos(theta),0.])
    def offset_tangent(zrp):
        mapped=np.array([zrp[1]*np.cos(theta),zrp[1]*np.sin(theta),zrp[0]])/r
        return -np.sin(beta)*mapped+np.cos(beta)*circum
    si,se=offset_tangent(interior_zrp),offset_tangent(extension_zrp)
    hv=1e-5
    sv=(point(0.,v+hv)-point(0.,v-hv))/(2*hv)
    return dict(samples=values,
                limiting_table_vs_extension_tangent_jump_deg=angle(si,se),
                limiting_table_vs_extension_surface_normal_jump_deg=angle(np.cross(si,sv),np.cross(se,sv)),
                note="Analytic limiting seam tangents use actual PCHIP derivatives and exact tangent extension. This detects small table-induced discrepancies even when finite-q normal differences tend visually to zero.")


def actual_camber_table_curvature(g, v=.5):
    """Differentiate the actual PCHIP composition, not ideal metric formulas."""
    from scipy.integrate import cumulative_simpson
    from scipy.interpolate import PchipInterpolator
    from turbodash.geometry.blade_parametrization.geometry import turning_angle
    sm=g.mapping.section(v)
    control=_interpolate_section(g.config,g.mapping,v)
    grid=np.linspace(0,1,g.config["numerics"]["integration_points"])
    tp=PchipInterpolator(grid,sm.prime_length*cumulative_simpson(np.tan(turning_angle(grid,control["camberline"])),x=grid,initial=0.))
    shift=float(g.rake_control.target(v)-tp(1))

    def first_second(u):
        q=sm.prime_length*np.asarray(u)
        raw=q+sm._leading_prime
        s=sm._leading+sm._extent*sm._inverse(raw)
        su=sm._extent*sm._inverse.derivative(1)(raw)*sm.prime_length
        suu=sm._extent*sm._inverse.derivative(2)(raw)*sm.prime_length**2
        zr,zrs,zrss=[],[],[]
        for wall in (g.channel.hub,g.channel.shroud):
            t=wall._u_from_s(s)
            ts=wall._u_from_s.derivative(1)(s)
            tss=wall._u_from_s.derivative(2)(s)
            zr.append(wall.point(t))
            zrs.append(wall.derivative(t)*ts[...,None])
            zrss.append(wall.derivative(t,2)*ts[...,None]**2+wall.derivative(t)*tss[...,None])
        zr=(1-v)*zr[0]+v*zr[1]
        zs=(1-v)*zrs[0]+v*zrs[1]
        zss=(1-v)*zrss[0]+v*zrss[1]
        zu=zs*su[...,None]
        zuu=zss*su[...,None]**2+zs*suu[...,None]
        theta=tp(u)+shift
        th1,th2=tp.derivative(1)(u),tp.derivative(2)(u)
        r,r1,r2=zr[...,1],zu[...,1],zuu[...,1]
        co,si=np.cos(theta),np.sin(theta)
        first=np.stack([r1*co-r*si*th1,r1*si+r*co*th1,zu[...,0]],axis=-1)
        second=np.stack([r2*co-2*r1*si*th1-r*co*th1**2-r*si*th2,
                         r2*si+2*r1*co*th1-r*si*th1**2+r*co*th2,zuu[...,0]],axis=-1)
        return first,second

    # The union contains knots of both inverse maps and the azimuth integral.
    inverse_knots=(sm._inverse.x-sm._leading_prime)/sm.prime_length
    wall_knots=np.concatenate([sm.prime((w._u_from_s.x-sm._leading)/sm._extent)/sm.prime_length for w in (g.channel.hub,g.channel.shroud)])
    knots=np.unique(np.r_[grid,inverse_knots,wall_knots])
    knots=knots[(knots>.001)&(knots<.999)]
    eps=1e-9
    a,b=first_second(knots-eps),first_second(knots+eps)
    ka=np.linalg.norm(np.cross(*a),axis=-1)/np.linalg.norm(a[0],axis=-1)**3
    kb=np.linalg.norm(np.cross(*b),axis=-1)/np.linalg.norm(b[0],axis=-1)**3
    jump=np.abs(ka-kb)
    i=int(np.argmax(jump))
    knot=float(knots[i])
    epsilon_refinement=[]
    for step in (1e-7,1e-8,1e-9,1e-10):
        ca=curvature(*first_second(knot-step))
        cb=curvature(*first_second(knot+step))
        epsilon_refinement.append(dict(epsilon=step,left_curvature_per_m=ca,
                                       right_curvature_per_m=cb,jump_per_m=abs(ca-cb)))
    angle_acceleration_jump=float(tp.derivative(2)(knot+eps)-tp.derivative(2)(knot-eps))
    side_jumps={}
    for side in ("plus","minus"):
        du,dv=1e-6,1e-5
        center=evaluate(g,v,[knot],side=side)[0]
        su=(evaluate(g,v,[knot+du],side=side)[0]-evaluate(g,v,[knot-du],side=side)[0])/(2*du)
        sv=(evaluate(g,v+dv,[knot],side=side)[0]-evaluate(g,v-dv,[knot],side=side)[0])/(2*dv)
        normal=np.cross(su,sv)
        normal/=np.linalg.norm(normal)
        # Only integrated azimuth changes branch at this chosen knot; its
        # acceleration jump is r*e_theta*delta(theta''). Its projection is the
        # jump of normal curvature along the streamwise parameter direction.
        azimuth_vector=np.array([-center[1],center[0],0.])
        side_jumps[side]=float(normal@azimuth_vector*angle_acceleration_jump/(su@su))
    return dict(span=v,probed_knot_count=len(knots),separation=2*eps,
                maximum_curvature_jump_per_m=float(jump[i]),u_at_maximum=float(knots[i]),
                left_curvature_per_m=float(ka[i]),right_curvature_per_m=float(kb[i]),
                angle_acceleration_jump=float(angle_acceleration_jump),
                side_normal_curvature_jump_from_angle_table_per_m=side_jumps,
                epsilon_refinement_at_maximum=epsilon_refinement,
                note="Differentiates all actual PCHIP compositions. Tiny finite separation includes O(epsilon) smooth change; max jump persists on reducing epsilon.")


def tessellation_midpoint_probe(g):
    """Sample sag from side-cell diagonal facets to evaluated surface.

    Not a Hausdorff bound. Compares true parametric cell centers to the plane
    of the triangle sharing the exported (lower-left, upper-right) diagonal.
    """
    um=.5*(g.u[:-1]+g.u[1:])
    values={}
    for side in ("plus","minus"):
        grid=getattr(g,side)
        candidates=[]
        for j in range(len(g.v)-1):
            vm=float(.5*(g.v[j]+g.v[j+1]))
            true=evaluate(g,vm,um,side=side)
            a,b,d=grid[j,:-1],grid[j,1:],grid[j+1,1:]
            normal=np.cross(b-a,d-a)
            normal/=np.linalg.norm(normal,axis=-1)[:,None]
            sag=np.abs(np.sum((true-.5*(a+d))*normal,axis=-1))
            i=int(np.argmax(sag))
            candidates.append(dict(normal_distance_to_facet_plane_m=float(sag[i]),u=float(um[i]),v=vm))
        values[side]=max(candidates,key=lambda item:item["normal_distance_to_facet_plane_m"])
    return dict(sampled_maxima=values,note="One midpoint per side quad. Signed projection to one diagonal-sharing facet plane; sampled approximation error, not a continuous error bound.")


def interior_footprint_inverse_roundtrip(g):
    from turbodash.geometry.impeller import StreamSurfaceMap, BladeEdges
    values=[]
    for count in (201,2001):
        mapping=StreamSurfaceMap(g.channel,BladeEdges(leading_hub=.13,leading_shroud=.22,
                                                      trailing_hub=.87,trailing_shroud=.91),
                                 integration_points=count)
        sm=mapping.section(.417)
        raw=np.array([sm._leading_prime,sm._leading_prime+sm.prime_length])
        unforced=sm._inverse(raw)
        forced=np.array([0.,1.])
        displacement=np.linalg.norm(sm.point(unforced)-sm.point(forced),axis=-1)
        values.append(dict(integration_points=count,
                           inverse_reference_coordinate_residual=(unforced-forced).tolist(),
                           limiting_reference_position_difference_m=displacement.tolist()))
    return dict(samples=values,note="For interior footprint ends, u_from_prime forces exact reference endpoints although the independent forward/inverse PCHIP compositions need not roundtrip exactly. This creates a tiny numerical endpoint spike; values report the unforced limit versus the exact point.")


def main():
    output = Path(__file__).resolve().parent
    config = load_config(ROOT / "development/impeller/examples/reversible_impeller_zero_rake.yaml")
    g = build_impeller(config)
    mesh = blade_surface(g)
    multi = deepcopy(config)
    middle = deepcopy(config["sections"][0])
    middle["v"] = .5
    middle["camberline"] = _interpolate_section(g.config, g.mapping, .5)["camberline"]
    middle["thickness"]["maximum_thickness_m"] += .002
    multi["sections"].insert(1, middle)
    gm = build_impeller(multi)
    edited = deepcopy(config)
    edited["control_point_displacements"] = {"hub": {2: [0., .01]}}
    ge = build_impeller(edited)
    acceptance={}
    for name,override in (("body_exponent1",{"shape_exponent":1.}),
                          ("body_exponent1_5",{"shape_exponent":1.5}),
                          ("leading_rounding_exponent2",{"leading_edge_rounding_exponent":2.})):
        variant=deepcopy(config)
        for section in variant["sections"]:
            section["thickness"].update(override)
        try:
            accepted=build_impeller(variant)
            acceptance[name]=dict(accepted_with_default_intersection_checks=True,
                                  warnings=accepted.diagnostics["warnings"])
        except Exception as error:
            acceptance[name]=dict(accepted_with_default_intersection_checks=False,
                                  error=str(error))
    disk = build_disk(g)
    controls = np.asarray(disk.metadata["nose_control_points_zr_m"])
    first = 3*(controls[-1]-controls[-2])
    second = 6*(controls[-1]-2*controls[-2]+controls[-3])
    nose_k = float(np.linalg.det(np.stack([first, second])) / np.linalg.norm(first)**3)
    results = dict(
        scope="Geometric regularity only. Derivatives sampled with decreasing step; no global 3-D validity proof.",
        default=dict(fingerprint=g.fingerprint, samples=list(g.plus.shape),
                     max_absolute_paired_thickness_error_m=g.diagnostics["maximum_absolute_thickness_error_m"],
                     max_relative_paired_thickness_error=g.diagnostics["maximum_relative_thickness_error"],
                     min_channel_jacobian_m2=float(min(g.channel.jacobian(np.linspace(0,1,4001),0).min(), g.channel.jacobian(np.linspace(0,1,4001),1).min())),
                     exact_LE_TE_side_seam_error_m=float(np.max(np.abs(g.plus[:,[0,-1]]-g.minus[:,[0,-1]]))),
                     blade_triangles=len(mesh.faces), blade_vertices=len(mesh.vertices),
                     default_span=span_probe(g), leading_shoulder_exponent3=shoulder_probe(g,3.),
                     leading_seam=rounded_seam_probe(g,"leading"),
                     trailing_seam=rounded_seam_probe(g,"trailing"),
                     tessellation_midpoints=tessellation_midpoint_probe(g)),
        supported_variants=dict(full_api_acceptance=acceptance,
                                midspan_2mm_thickness_bump=span_probe(gm),
                                leading_shoulder_exponent2=shoulder_probe(g,2.),
                                body_peak_exponent1=body_peak_probe(g,1.),
                                body_peak_exponent1_5=body_peak_probe(g,1.5),
                                leading_nose_location_0_3=nose_chart_probe(g,.3),
                                leading_nose_location_0_1=nose_chart_probe(g,.1),
                                edited_hub_inlet_curvature_per_m=float(ge.channel.hub.curvature(0.)),
                                default_hub_inlet_curvature_per_m=float(g.channel.hub.curvature(0.))),
        interpolation=dict(wall_inverse_pchip=pchip_jumps(g.channel.hub._u_from_s),
                           conformal_inverse_midspan_pchip=pchip_jumps(g.mapping.section(.5)._inverse),
                           actual_midspan_camber_curvature=actual_camber_table_curvature(g),
                           interior_footprint_reference_roundtrip=interior_footprint_inverse_roundtrip(g),
                           note="PCHIP tables are C1, with piecewise second derivatives. Parameterization artifacts should be separated from geometric continuity: a single planar wall has unchanged geometric curvature under a regular reparameterization."),
        disk=dict(nose_end_meridional_curvature_per_m=nose_k,
                  hub_start_curvature_per_m=float(g.channel.hub.curvature(0.)),
                  note="Cubic disk nose is tangent continuous at hub join but its meridional curvature is not matched; root and tip caps also have deliberate sharp intersections with blade sides."))
    (output/"surface_findings.json").write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
