"""Meridional correspondence for spanwise transport of conformal passage meshes.

Initial 2D meshing stays in m-prime/theta. Mesh transport and blade material
correspondence use normalized physical meridional arclength. Geometry remains
authoritative; this module neither remeshes nor performs quality optimization.
"""
from __future__ import annotations
import numpy as np
from scipy.interpolate import CubicHermiteSpline, PchipInterpolator

def invert_physical_distance(section, distance_mm):
    """Invert actual meridional arclength, including both physical extensions.

    A monotone tabulated inverse supplies a seed. Newton correction uses the
    actual section speed and reports the round-trip error; no radius is clipped.
    """
    distance = np.asarray(distance_mm, float)/1000
    if not np.isfinite(distance).all():
        raise ValueError("Meridional distance must be finite.")
    low, high = map(float, section.channel_u_bounds)
    low_m, high_m = map(float, section.physical_distance([low, high]))
    if distance.min() < low_m:
        low -= (low_m-distance.min())/np.linalg.norm(section.derivative(low))
    for _ in range(8):
        high_m = float(section.physical_distance(high))
        if high_m >= distance.max():
            break
        high += 1.1*(distance.max()-high_m)/np.linalg.norm(section.derivative(high))
    else:
        raise ValueError("Could not bracket the target physical meridional distance.")
    grid = np.unique(np.r_[np.linspace(low, high, 8193), 0., 1.])
    measured = section.physical_distance(grid)
    if np.any(np.diff(measured) <= 0):
        raise ValueError("The actual physical-distance map is not monotone.")
    if distance.min() < measured[0]-1e-12 or distance.max() > measured[-1]+1e-12:
        raise ValueError("Physical inverse query escaped its valid bracket.")
    u = PchipInterpolator(measured, grid, extrapolate=False)(np.clip(distance, measured[0], measured[-1]))
    for _ in range(5):
        error = section.physical_distance(u)-distance
        if np.abs(error).max(initial=0.) < 1e-13:
            break
        u -= error/np.linalg.norm(section.derivative(u), axis=-1)
    error_mm = float(np.abs(section.physical_distance(u)-distance).max(initial=0.)*1000)
    if error_mm > 1e-7:
        raise ValueError(f"Physical arclength inverse has unresolved error {error_mm} mm.")
    return u, error_mm

def landmark_transport(values, reference, target):
    """Exact normalized body coordinate; C1 extensions terminate at exact caps.

    Four landmarks are inlet, main LE=0, main TE, outlet. Within the body the
    mapping is exactly linear, keeping m/L (or the conformal control) fixed.
    Hermite extensions match that derivative at LE/TE and the mean cap scale
    at the far endpoint. The derivative must stay positive throughout.
    """
    values = np.asarray(values, float)
    reference, target = np.asarray(reference, float), np.asarray(target, float)
    if (reference.shape != (4,) or target.shape != (4,)
            or reference[1] != 0 or target[1] != 0
            or np.any(np.diff(reference) <= 0) or np.any(np.diff(target) <= 0)):
        raise ValueError("Ordered inlet/LE/TE/outlet landmarks are required.")
    scale = target[2]/reference[2]
    result = values*scale
    info = {"body_scale": float(scale), "extension_min_derivative": float(scale)}
    for a, b, derivatives in ((0, 1, None), (2, 3, None)):
        mean = (target[b]-target[a])/(reference[b]-reference[a])
        slopes = [mean, scale] if a == 0 else [scale, mean]
        spline = CubicHermiteSpline(reference[[a, b]], target[[a, b]], slopes)
        samples = np.linspace(reference[a], reference[b], 257)
        derivative = float(spline(samples, 1).min())
        if derivative <= 0:
            raise ValueError("A cap extension would reverse its meridional ordering.")
        info["extension_min_derivative"] = min(info["extension_min_derivative"], derivative)
        selected = values < 0 if a == 0 else values > reference[2]
        if selected.any():
            if values[selected].min() < reference[0]-1e-7 or values[selected].max() > reference[3]+1e-7:
                raise ValueError("Reference nodes lie outside the actual flow caps.")
            result[selected] = spline(np.clip(values[selected], reference[a], reference[b]))
    return result, info

def periodic_x(y, curves, name):
    """Evaluate target periodic CAD graph x(y), using its exact spline pieces."""
    from scipy.interpolate import BSpline
    y = np.asarray(y)
    result = np.empty_like(y)
    assigned = np.zeros(len(y), dtype=bool)
    names = curves.get("reference_spline_names") or ("inlet_spline", "convergent_spline", "divergent", "outlet_spline")
    offset = curves[name][0, 0]-curves["passage_reference"][0, 0]
    for key in names:
        curve = curves[key]
        if isinstance(curve, BSpline):
            lo_t, hi_t = curve.t[curve.k], curve.t[-curve.k-1]
            endpoints = curve(np.array([lo_t, hi_t]))
        else:
            lo_t, hi_t = 0., 1.
            endpoints = curve[[0, -1]]
        upper, lower = endpoints[:, 1]
        chosen = (~assigned) & (y <= upper+1e-8) & (y >= lower-1e-8)
        if not np.any(chosen):
            continue
        if isinstance(curve, BSpline):
            low, high = np.full(chosen.sum(), lo_t), np.full(chosen.sum(), hi_t)
            for _ in range(42):
                mid = (low+high)/2
                before = curve(mid)[:, 1] > y[chosen]
                low, high = np.where(before, mid, low), np.where(before, high, mid)
            result[chosen] = curve((low+high)/2)[:, 0]+offset
        else:
            fraction = (upper-y[chosen])/(upper-lower)
            result[chosen] = endpoints[0, 0]+fraction*(endpoints[1, 0]-endpoints[0, 0])+offset
        assigned[chosen] = True
    if not assigned.all():
        raise ValueError("Sliding periodic nodes leave the target CAD graph range.")
    return result

def prescribed_meridional(design, section, numerics, eta):
    target = design.prescribed_section(section, numerics, eta)
    if eta == design.reference_span:
        return target
    destination = design.passage(eta)
    source_passage = design.passage(design.reference_span)
    for name, correspondence in design.collar_correspondence.items():
        srcmap = source_passage.sections[name].mapping
        dstmap = destination.sections[name].mapping
        sources = design.wall_blades[name]["boundary_splines"]
        targets = destination.wall_blades[name]["boundary_splines"]
        for number, (source, curve) in enumerate(zip(sources, targets)):
            chosen = correspondence["segment"] == number
            ids = correspondence["nodes"][chosen]
            if not len(ids):
                continue
            t = correspondence["parameter"][chosen]
            destination_t = t.copy()
            if hasattr(source, "impeller_material"):
                material = correspondence["material_coordinate"][chosen].copy()
                body = (material >= 0) & (material <= 1)
                if body.any():
                    source_u = srcmap.u_from_prime(material[body]*srcmap.prime_length)
                    fraction = srcmap.physical_distance(source_u)/srcmap.length_m
                    target_u, _ = invert_physical_distance(dstmap, fraction*dstmap.length_m*1000)
                    material[body] = dstmap.prime(target_u)/dstmap.prime_length
                curve_t, curve_u = curve.impeller_material
                if curve_u[-1] < curve_u[0]:
                    curve_u, curve_t = curve_u[::-1], curve_t[::-1]
                destination_t = np.interp(material, curve_u, curve_t)
            src_tangent = source.derivative()(t)
            dst_tangent = curve.derivative()(destination_t)
            src_tangent /= np.linalg.norm(src_tangent, axis=1)[:, None]
            dst_tangent /= np.linalg.norm(dst_tangent, axis=1)[:, None]
            src_normal = np.column_stack((-src_tangent[:, 1], src_tangent[:, 0]))
            dst_normal = np.column_stack((-dst_tangent[:, 1], dst_tangent[:, 0]))
            offset = section["xy"][ids]-source(t)
            target[ids] = (curve(destination_t)
                + np.sum(offset*src_tangent, axis=1)[:, None]*dst_tangent
                + np.sum(offset*src_normal, axis=1)[:, None]*dst_normal)
    return target


class MeridionalCorrespondence:
    """Prepare the same meridional background and prescribed nodes for any solver.

    A design supplies exact sections, wall splines and reference collar ownership.
    This class is independent of harmonic, elastic or RBF displacement extension.
    """
    def __init__(self, design, section, numerics):
        self.design, self.section, self.numerics = design, section, numerics
        self.reference = np.asarray(section["xy"], float)
        self.reference_eta = design.reference_span
        self.radius, self.pitch = design.mapping.reference_radius, design.mapping.pitch
        design.prepare_reference(section, numerics)
        self.collar = np.unique(np.concatenate([v["nodes"] for v in design.collar_correspondence.values()]))
        self.reference_prime = -self.reference[:,1]/self.radius
        self.reference_m = design.mapping.physical_distance_from_prime(self.reference_prime, self.reference_eta)
        curves = design.passage(self.reference_eta).curves
        left = periodic_x(self.reference[:,1], curves, "periodic_left")
        self.pitch_fraction = (self.reference[:,0]-left)/self.pitch
        self.reference_landmarks = self.landmarks(self.reference_eta)

    def landmarks(self, eta):
        mapping, curves = self.design.mapping, self.design.passage(float(eta)).curves
        prime = np.array([-curves["inlet"][0,1]/self.radius,0.,mapping.prime_chord(float(eta)),
                          -curves["outlet"][0,1]/self.radius])
        return mapping.physical_distance_from_prime(prime,float(eta))

    def background(self, eta):
        if abs(float(eta)-self.reference_eta)<1e-14:
            return self.reference.copy()
        distances,_ = landmark_transport(self.reference_m,self.reference_landmarks,self.landmarks(float(eta)))
        physical = self.design.mapping.downstream.section(float(eta))
        u,_ = invert_physical_distance(physical,distances)
        q=self.reference.copy();q[:,1]=-self.radius*physical.prime(u)
        q[:,0]=periodic_x(q[:,1],self.design.passage(float(eta)).curves,"periodic_left")+self.pitch_fraction*self.pitch
        return q

    def prescribed(self, eta, background=None):
        q=prescribed_meridional(self.design,self.section,self.numerics,float(eta))
        if abs(float(eta)-self.reference_eta)<1e-14:
            return self.reference.copy()
        background=self.background(eta) if background is None else background
        for name in ("periodic_left","periodic_right","inlet","outlet"):
            ids=np.unique(self.section["boundaries"][name]);q[ids]=background[ids]
        return q

    def prepare(self, stations):
        backgrounds=np.asarray([self.background(float(eta)) for eta in stations])
        targets=np.asarray([self.prescribed(float(eta),q) for eta,q in zip(stations,backgrounds)])
        return backgrounds,targets


from .deformation import MeridionalDeformation


class ElasticMeridionalDeformation(MeridionalDeformation):
    """Compatibility entry point for the accepted collar-stiffened method."""
    def __init__(self, design, section, numerics):
        super().__init__(design, section, numerics, method="elastic")
