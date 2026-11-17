"""Named impeller wall contours for a shared 2D periodic passage.

Geometry and wall correspondence are authoritative here. Gmsh meshing, the
cached harmonic core solve and cell-quality checks remain in the shared kernel.
"""
from __future__ import annotations

from dataclasses import dataclass, replace

import numpy as np

from .config import normalize_config
from .geometry import build_impeller
from ..blade_parametrization.turbomoc_adapter import _modules


@dataclass
class ImpellerWallPassage:
    geometry: object
    mapping: object
    wall_blades: dict
    sections: dict
    curves: dict
    span_fraction: float
    placement: dict


def build_wall_passage(config, *, span_fraction=0.5, options=None):
    """Evaluate both blade families in one reference chart and full main pitch.

    Splitter geometry already includes its half-pitch azimuth. Its local
    meridional origin is translated back before CAD conversion. Passage cuts
    are placed halfway between the occupied pitchwise extents of both bodies.
    The placement is an automatic coordinate choice, not a geometry edit or a
    feasibility gate; unsuccessful meshes remain diagnosable by the caller.
    """
    if isinstance(span_fraction, bool) or not np.isfinite(span_fraction) or not 0 <= span_fraction <= 1:
        raise ValueError("span_fraction must be finite and between zero and one.")
    from .meshing import ImpellerMapping, resolve_options
    config = normalize_config(config)
    resolved = resolve_options(config, options)
    geometry = build_impeller(config)
    mapping = ImpellerMapping(geometry, resolved)
    return _wall_passage(geometry, mapping, resolved, _modules(), span_fraction)


def _wall_passage(geometry, mapping, resolved, modules, span_fraction, main_wall_name="main_blade"):
    """Evaluate a section from prepared geometry without rebuilding the family."""
    from .meshing import _profile
    radius, pitch = mapping.reference_radius, mapping.pitch
    body_u = 0.5 * (1 - np.cos(np.linspace(0, np.pi, resolved["profile_points"])))
    main_name = main_wall_name
    families = {main_name: geometry}
    if geometry.splitter is not None:
        families["splitter"] = geometry.splitter
    profiles, sections = {}, {}
    for name, family in families.items():
        u = np.unique(np.r_[family.u, body_u])
        section = family.sample_section(float(span_fraction), u)
        origin = float(getattr(section.mapping, "main_prime_start", 0.0))
        global_section = replace(section,
            plus_chart=section.plus_chart + [origin, 0.0],
            minus_chart=section.minus_chart + [origin, 0.0])
        profiles[name] = _profile(global_section, radius, pitch)
        profiles[name]["wall_name"] = name
        sections[name] = section
    main = profiles[main_name]
    contour = modules["passage"].blade_contour(main)
    chord = float(np.ptp(contour[:, 1]))
    cap = -radius * mapping.outlet_prime(span_fraction)
    flow = {"inlet_chords": resolved["inlet_chords"],
            "outlet_chords": float((contour[:, 1].min() - cap) / chord),
            "domain_shift_mode": "manual", "domain_shift": 0.0, "num_points": 150}
    baseline = modules["rotor"]._flow_domain(main, flow)
    # The impeller reference guide is a meridional graph. Evaluate its
    # pitchwise coordinate at every wall sample and center both wall families
    # together. Sorting supports the native upstream-to-downstream ordering.
    reference = baseline["passage_reference"]
    order = np.argsort(reference[:, 1])
    offsets = []
    for profile in profiles.values():
        points = modules["passage"].blade_contour(profile)
        guide_x = np.interp(points[:, 1], reference[order, 1], reference[order, 0])
        offsets.append(points[:, 0] - guide_x)
    occupied = np.concatenate(offsets)
    shift = float((occupied.min() + occupied.max()) / (2 * pitch))
    curves = modules["passage"].apply_domain_shift(main, baseline, shift)
    placement = {"domain_shift_pitch": shift,
        "occupied_pitch_fraction": float(np.ptp(occupied) / pitch),
        "sampled_pitchwise_margin_mm": float((pitch - np.ptp(occupied)) / 2),
        "periodicity": "one main-blade pitch",
        "wall_names": list(profiles),
        "splitter_phase_applied_once": True,
        "shared_meridional_origin": True}
    return ImpellerWallPassage(geometry, mapping, profiles, sections, curves,
                               float(span_fraction), placement)


class SplitterMeshDesign:
    """Prepared main/splitter geometry with reference-owned inflation collars.

    The two walls share one reference graph and one sparse core solve. Every
    protected node retains its reference wall family, CAD segment and material
    coordinate when another span is evaluated. It never chooses a different
    wall from a nearest-neighbour query at the target span.

    Normal offsets are retained in reference-chart millimetres. They are not a
    true physical 3D wall-normal extrusion, whose spacing must be measured on
    the swept volume independently.
    """

    def __init__(self, config, *, options=None, main_wall_name="main_blade"):
        from .meshing import ImpellerMapping, resolve_options
        self.main_wall_name = main_wall_name
        self.options = resolve_options(normalize_config(config), options)
        self.geometry = build_impeller(normalize_config(config))
        self.mapping = ImpellerMapping(self.geometry, self.options)
        self.meridional_channel = self.mapping
        self._modules = _modules()
        self._passages = {}
        self._mesh_id = None
        self._deformation = None
        self.assembly = {}
        self.flow_domain = {"inlet_chords": self.options["inlet_chords"]}
        self.reference_span = .5
        reference = self.passage(self.reference_span)
        self.wall_blades = reference.wall_blades
        self.wall_names = tuple(reference.wall_blades)
        self.blade = next(iter(self.wall_blades.values()))
        self.curves = reference.curves
        self.placement = reference.placement
        self.collar_correspondence = {}

    def passage(self, eta):
        """Return cached named wall profiles and exactly translated periodics."""
        if isinstance(eta, bool) or not np.isscalar(eta) or not np.isfinite(eta) or not 0 <= eta <= 1:
            raise ValueError("Span fraction must be finite and between zero and one.")
        eta = float(eta)
        if eta not in self._passages:
            self._passages[eta] = _wall_passage(
                self.geometry, self.mapping, self.options, self._modules, eta,
                getattr(self, "main_wall_name", "main_blade"))
        return self._passages[eta]

    def section(self, eta):
        passage = self.passage(float(eta))
        return next(iter(passage.wall_blades.values())), passage.curves

    def prepare_reference(self, section, numerics):
        """Freeze ownership and factor the shared free-core system once."""
        from turbodash.meshing.kernel.meshing.mesh_2d import edge_topology, reconstruct_inflation
        from turbodash.meshing.kernel.meshing.mesh_3d import CoreDeformation
        from .meshing import _project

        if self._mesh_id == id(section):
            return self._deformation
        xy = section["xy"]
        wall_names = tuple(section.get("wall_names", self.wall_names))
        if wall_names != self.wall_names:
            raise ValueError("Reference wall families must match the prepared impeller geometry.")
        cells = [cell for block in section["cells"].values() for cell in block]
        topology = edge_topology(cells)
        thickness = section["profile"]["stack_thickness"] if section["profile"]["enabled"] else 0.
        distances, projections, protected_by_wall = {}, {}, {}
        wall_nodes = {name: np.unique(section["boundaries"][name]) for name in wall_names}
        for name in wall_names:
            splines = self.wall_blades[name]["boundary_splines"]
            owners, parameters = _project(xy, splines)
            nearest = np.empty_like(xy)
            for number, spline in enumerate(splines):
                selected = owners == number
                nearest[selected] = spline(parameters[selected])
            distance = np.linalg.norm(xy - nearest, axis=1)
            protected = wall_nodes[name]
            if thickness:
                mask, _, _ = reconstruct_inflation(xy, cells, topology,
                    section["boundaries"][name], numerics["inflation_layers"])
                column_nodes = (np.unique(np.concatenate([cell for cell, belongs in zip(cells, mask) if belongs]))
                                if mask.any() else np.empty(0, dtype=int))
                protected = np.union1d(protected, np.union1d(column_nodes,
                    np.flatnonzero(distance <= thickness * (1 + 1e-7))))
            distances[name] = distance
            projections[name] = owners, parameters
            protected_by_wall[name] = protected
        collar = np.unique(np.concatenate(list(protected_by_wall.values())))
        # A shared reference node can occur in two inferred fronts. Choose its
        # source once among those fronts. Wall nodes always keep their own wall.
        ownership_distance = np.full((len(wall_names), len(xy)), np.inf)
        for index, name in enumerate(wall_names):
            ids = protected_by_wall[name]
            ownership_distance[index, ids] = distances[name][ids]
            ownership_distance[index, wall_nodes[name]] = -1.
        family = np.argmin(ownership_distance[:, collar], axis=0)
        self.collar_correspondence = {}
        for index, name in enumerate(wall_names):
            ids = collar[family == index]
            owners, parameters = projections[name]
            material = parameters[ids].copy()
            material_parameter = np.zeros(len(ids), dtype=bool)
            for number, spline in enumerate(self.wall_blades[name]["boundary_splines"]):
                selected = owners[ids] == number
                if hasattr(spline, "impeller_material"):
                    source_t, source_u = spline.impeller_material
                    material[selected] = np.interp(parameters[ids[selected]], source_t, source_u)
                    material_parameter[selected] = True
            self.collar_correspondence[name] = {"nodes": ids,
                "segment": owners[ids].copy(), "parameter": parameters[ids].copy(),
                "material_coordinate": material, "uses_material_coordinate": material_parameter,
                "wall_nodes": wall_nodes[name].copy()}
        self._deformation = CoreDeformation(section, numerics, wall_names=wall_names,
            sliding_boundaries=("inlet", "outlet"), protected_nodes=collar,
            weight_mode="mean_value", untangle=True)
        self._mesh_id = id(section)
        return self._deformation

    def prescribed_section(self, section, numerics, eta):
        """Prescribe both CAD walls/collars and the flow-domain boundaries."""
        from turbodash.meshing.kernel.geometry.meridional_channel import corresponding_boundary

        self.prepare_reference(section, numerics)
        target = section["xy"].copy()
        destination = self.passage(eta)
        if float(eta) == self.reference_span:
            return target
        for name, correspondence in self.collar_correspondence.items():
            sources = self.wall_blades[name]["boundary_splines"]
            targets = destination.wall_blades[name]["boundary_splines"]
            if len(sources) != len(targets):
                raise ValueError("Changing edge topology across the span cannot share one reference mesh.")
            for number, (source, curve) in enumerate(zip(sources, targets)):
                selected = correspondence["segment"] == number
                ids = correspondence["nodes"][selected]
                if not len(ids):
                    continue
                t = correspondence["parameter"][selected]
                destination_t = t
                if hasattr(source, "impeller_material"):
                    target_t, target_u = curve.impeller_material
                    material = correspondence["material_coordinate"][selected]
                    if target_u[-1] < target_u[0]:
                        target_u, target_t = target_u[::-1], target_t[::-1]
                    destination_t = np.interp(material, target_u, target_t)
                source_tangent = source.derivative()(t)
                target_tangent = curve.derivative()(destination_t)
                source_tangent /= np.linalg.norm(source_tangent, axis=1)[:, None]
                target_tangent /= np.linalg.norm(target_tangent, axis=1)[:, None]
                source_normal = np.column_stack((-source_tangent[:, 1], source_tangent[:, 0]))
                target_normal = np.column_stack((-target_tangent[:, 1], target_tangent[:, 0]))
                offset = section["xy"][ids] - source(t)
                target[ids] = (curve(destination_t)
                    + np.sum(offset * source_tangent, axis=1)[:, None] * target_tangent
                    + np.sum(offset * source_normal, axis=1)[:, None] * target_normal)
        for name, edges in section["boundaries"].items():
            if name not in self.wall_names:
                ids = np.unique(edges)
                target[ids] = corresponding_boundary(section["xy"][ids], name,
                                                     self.curves, destination.curves)
        return target

    def deform_section(self, section, numerics, eta):
        """Use the cached shared harmonic solve for the remaining free core."""
        self.prepare_reference(section, numerics)
        if float(eta) == self.reference_span:
            return section["xy"].copy()
        prescribed = self.prescribed_section(section, numerics, eta)
        repairs_before = len(self._deformation.untangling)
        try:
            return self._deformation.deform_prescribed(prescribed, self.mapping.pitch)
        finally:
            for record in self._deformation.untangling[repairs_before:]:
                record["span_fraction"] = float(eta)

    def deformation_diagnostics(self):
        """JSON-safe provenance; detailed correspondence remains array data."""
        return {"wall_names": list(self.wall_names),
            "reference_span_fraction": self.reference_span,
            "ownership": "fixed reference wall family, CAD segment and material coordinate",
            "protected_nodes_by_wall": {name: len(values["nodes"])
                                        for name, values in self.collar_correspondence.items()},
            "coordinate_basis": "annular_conformal_reference_mm",
            "normal_spacing": "section-chart offsets; physical 3D spacing requires measurement",
            "repairs": list(self._deformation.untangling) if self._deformation else []}
