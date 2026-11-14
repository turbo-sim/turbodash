"""Impeller boundary adapter for the native 2D/3D meshing pipeline.

The impeller remains authoritative: every span evaluates its own angle,
thickness, footprint, stacking and rake laws. TurboDash's meshing kernel owns CAD meshing, the
sparse harmonic core solve, volume connectivity, quality and inspection.
Native meshes use millimetres and rotate about Z. The reference chart is
q=(-Rref*theta, -Rref*mprime); it is not a flattened physical 2D passage.
"""

from __future__ import annotations

from copy import deepcopy
from importlib import import_module
import json
from pathlib import Path
from time import perf_counter, sleep

import numpy as np
from scipy.interpolate import BSpline, make_interp_spline
from scipy.spatial import cKDTree

from .config import normalize_config, config_fingerprint
from .geometry import build_impeller, _build_section, _mapping_for_design, chart_to_xyz
from .mesh_domain import DownstreamDomain
from ..blade_parametrization import turbomoc_adapter as shared


def _endwall_options(options):
    from turbodash.meshing.spanwise import settings
    walls = dict(minimum_layers=options["span_layers"])
    for side in ("hub", "shroud"):
        source = "hub" if options["endwall_linked"] else side
        for name in ("first_height_mm", "growth", "mode", "layers", "thickness_mm"):
            key = ("first_height_" + side + "_mm" if name == "first_height_mm" else
                   "growth_" + side if name == "growth" else side + "_" + name)
            walls[key] = options[f"endwall_{source}_{name}"]
    return settings(walls)


def resolve_options(config, options=None):
    """Resolve compact reference-chart controls without building a blade mesh.

    The coarse-study ratios are chord/8 for the core and core/125 for the
    first height. Four target core spacings per blade pitch also adapt the
    defaults to blade count. The shared resolver derives surface spacing,
    curvature resolution and the inflation extent from the actual profile.
    Legacy explicit sizes remain optional overrides, rather than automatic
    values which could silently freeze that geometry-dependent policy.
    """
    config = normalize_config(config)
    d = config["dimensions"]
    defaults = {
        "profile_points": 601,
        "target_size_mm": None,
        "blade_size_mm": None,
        "domain_size_mm": None,
        "span_layers": 25,
        "span_stretch": 1.5,
        "spanwise_distribution": "endwall",
        "endwall_linked": True,
        "endwall_hub_first_height_mm": None,
        "endwall_shroud_first_height_mm": None,
        "endwall_hub_growth": 1.2,
        "endwall_shroud_growth": 1.2,
        "endwall_hub_mode": "auto",
        "endwall_shroud_mode": "auto",
        "endwall_hub_layers": 10,
        "endwall_shroud_layers": 10,
        "endwall_hub_thickness_mm": None,
        "endwall_shroud_thickness_mm": None,
        "inlet_chords": 0.15,
        "interspace_length_mm": 1000 * d["outlet_radius"] * 0.1,
        "diffuser_length_mm": 1000 * d["outlet_radius"] * 0.2,
        "pinch_ratio": 1.0,
        "pinch_side": "shroud",
        "inflation_enabled": True,
        "first_height_mm": None,
        "inflation_thickness_mm": None,
        "inflation_growth": 1.2,
        "surface_size_factor": 0.25,
        "clearance_fraction": 0.45,
        "outer_normal_aspect_limit": 1.5,
        "core_quality_optimization": True,
        "algorithm": None,
        "recombine": True,
        "curvature_elements": None,
        "recombination_algorithm": 1,
        "smoothing_steps": 5,
    }
    if options is not None and not isinstance(options, dict):
        raise ValueError("Mesh options must be a dictionary.")
    if set(options or {}) - defaults.keys():
        raise ValueError(
            "Unknown impeller mesh options: "
            + ", ".join(sorted(set(options) - defaults.keys()))
        )
    result = defaults | (options or {})
    if result["spanwise_distribution"] not in ("legacy", "endwall"):
        raise ValueError("spanwise_distribution must be legacy or endwall.")
    if type(result["endwall_linked"]) is not bool:
        raise ValueError("endwall_linked must be true or false.")
    _endwall_options(result)
    if result["target_size_mm"] is None:
        if result["domain_size_mm"] is not None:
            result["target_size_mm"] = result["domain_size_mm"]
        else:
            mapping = _mapping_for_design(config, np.array([0.5]), True)
            middle = mapping.section(0.5)
            reference_radius = 1000 * float(
                middle.from_prime(middle.prime_length / 2)[1]
            )
            chord = reference_radius * middle.prime_length
            pitch = 2 * np.pi * reference_radius / config["blade_count"]
            result["target_size_mm"] = min(chord / 8, pitch / 4)
    integer_controls = (
        ("profile_points", 101, 3001),
        ("span_layers", 2, 2000),
        ("curvature_elements", 0, 1000),
        ("recombination_algorithm", 0, 3),
        ("smoothing_steps", 0, 100),
    )
    for name, low, high in integer_controls:
        value = result[name]
        if name == "curvature_elements" and value is None:
            continue
        if (
            isinstance(value, (bool, np.bool_))
            or not isinstance(value, (int, np.integer))
            or not low <= value <= high
        ):
            raise ValueError(f"{name} must be an integer from {low} to {high}.")
        result[name] = int(value)
    for name in (
        defaults.keys()
        - {key for key in defaults if key.startswith("endwall_")}
        - {"spanwise_distribution"}
        - {item[0] for item in integer_controls}
        - {
            "inflation_enabled",
            "recombine",
            "core_quality_optimization",
            "pinch_side",
            "algorithm",
        }
    ):
        value = result[name]
        if value is None and name in {
            "first_height_mm",
            "blade_size_mm",
            "domain_size_mm",
            "inflation_thickness_mm",
        }:
            continue
        try:
            number = float(value)
        except (TypeError, ValueError):
            number = float("nan")
        if (
            isinstance(value, (bool, np.bool_))
            or not np.isscalar(value)
            or not np.isfinite(number)
        ):
            raise ValueError(f"{name} must be a finite number.")
        result[name] = number
        zero_allowed = {"span_stretch", "interspace_length_mm", "diffuser_length_mm"}
        if (
            (name == "span_stretch" and not 0 <= number <= 8)
            or (name in zero_allowed and number < 0)
            or (name not in zero_allowed and number <= 0)
        ):
            raise ValueError(f"{name} is outside its positive domain.")
    if result["first_height_mm"] is None:
        result["first_height_mm"] = result["target_size_mm"] / 125
    if result["domain_size_mm"] is not None and not np.isclose(
        result["domain_size_mm"], result["target_size_mm"], rtol=1e-12, atol=0
    ):
        raise ValueError(
            "target_size_mm and legacy domain_size_mm must agree; supply one core size."
        )
    if result["blade_size_mm"] is not None:
        factor = result["blade_size_mm"] / result["target_size_mm"]
        if "surface_size_factor" in (options or {}) and not np.isclose(
            factor, result["surface_size_factor"], rtol=1e-12, atol=0
        ):
            raise ValueError(
                "blade_size_mm and surface_size_factor specify conflicting surface sizes."
            )
        result["surface_size_factor"] = factor
    if result["surface_size_factor"] > 1 or result["clearance_fraction"] > 1:
        raise ValueError(
            "surface_size_factor and clearance_fraction must be at most one."
        )
    for name in ("inflation_enabled", "recombine", "core_quality_optimization"):
        if type(result[name]) is not bool:
            raise ValueError(f"{name} must be true or false.")
    if result["algorithm"] is not None and (
        isinstance(result["algorithm"], bool) or result["algorithm"] not in (5, 6, 8)
    ):
        raise ValueError(
            "algorithm must be Auto, 5 (Delaunay), 6 (Frontal-Delaunay), or 8 (quad-oriented)."
        )
    if result["pinch_side"] not in ("shroud", "hub", "symmetric"):
        raise ValueError("pinch_side must be shroud, hub, or symmetric.")
    if result["pinch_ratio"] > 1:
        raise ValueError(
            "pinch_ratio must be greater than zero and no larger than one."
        )
    if result["pinch_ratio"] < 1 and result["interspace_length_mm"] == 0:
        raise ValueError("A pinch requires positive interspace length.")
    if result["interspace_length_mm"] + result["diffuser_length_mm"] <= 0:
        raise ValueError(
            "The downstream flow domain needs positive total radial length."
        )
    if result["inflation_growth"] <= 1 or (
        result["inflation_thickness_mm"] is not None
        and result["inflation_thickness_mm"] < result["first_height_mm"]
    ):
        raise ValueError("Inflation requires growth > 1 and thickness >= first height.")
    return result


class _Definition:
    def __init__(self, config):
        self.config = config

    def to_dict(self):
        # Explicit provider marker prevents accidentally reconstructing this
        # independent-span design as TurboDash's meshing kernel's similar-section wall loft.
        return {
            "type": "turbodash_impeller",
            "config": self.config,
            "num_blades": self.config["blade_count"],
        }


class ImpellerMapping:
    """Native kernel mapping protocol backed by the exact impeller coordinate map."""

    is_linear = False

    def __init__(self, geometry, options):
        self.geometry = geometry
        self.downstream = DownstreamDomain(geometry, options)
        self.definition = _Definition(geometry.config)
        self.num_blades = geometry.blade_count
        self.pitch_angle = 2 * np.pi / self.num_blades
        middle = geometry.mapping.section(0.5)
        self.reference_radius = float(
            middle.from_prime(middle.prime_length / 2)[1] * 1000
        )
        self.reference_chord = self.reference_radius * middle.prime_length
        self.pitch = self.reference_radius * self.pitch_angle
        du, dv = geometry.mapping.derivatives(0.5, 0.5)
        self.orientation = int(np.sign(du[0] * dv[1] - du[1] * dv[0]))

    @property
    def characteristic_length(self):
        return self.reference_radius

    def prime_chord(self, eta):
        return self.geometry.mapping.section(float(eta)).prime_length

    def section_scale(self, eta):
        return self.prime_chord(eta) / self.prime_chord(0.5)

    def parameter_from_prime(self, prime, eta):
        return self.downstream.section(eta).u_from_prime(prime)

    def prime_from_parameter(self, parameter, eta):
        return self.downstream.section(eta).prime(parameter)

    def meridional_points(self, u, eta, *, derivative=False):
        section = self.downstream.section(eta)
        values = section.derivative(u) if derivative else section.point(u)
        return values[..., ::-1] * 1000

    def map_points(self, q, eta):
        chart = -np.asarray(q, dtype=float)[..., ::-1] / self.reference_radius
        return chart_to_xyz(self.downstream.section(eta), chart) * 1000

    def physical_distance_from_prime(self, prime, eta):
        section = self.downstream.section(eta)
        return section.physical_distance(section.u_from_prime(prime)) * 1000

    def domain_interfaces(self):
        return self.downstream.interfaces()

    def outlet_prime(self, eta):
        return self.downstream.section(eta).outlet_prime

    def periodic_transform(self):
        c, s = np.cos(-self.pitch_angle), np.sin(-self.pitch_angle)
        result = np.eye(4)
        result[:2, :2] = [[c, -s], [s, c]]
        return result

    rotation = periodic_transform


def _profile(section, radius, pitch):
    """Transfer the supplied rounded side samples as interpolating CAD curves.

    This is a geometry boundary adapter, not a mesher. Endpoint tangents keep
    the rounded nose/tail smooth; open ends use explicit straight end caps.
    No blade collision or adjacent-blade assessment is introduced here.
    """
    plus, minus = [
        -radius * getattr(section, name)[:, ::-1]
        for name in ("plus_chart", "minus_chart")
    ]
    tolerance = max(1e-10, radius * 1e-12)
    closed = [np.linalg.norm(plus[j] - minus[j]) <= tolerance for j in (0, -1)]
    thickness = section.parameters["thickness"]
    from ..blade_parametrization.thickness_models import family_of, leading_edge_radius
    from .geometry import thickness_context

    if family_of(thickness) == "denton":
        rounded = [
            closed[index]
            and thickness[f"{edge}_edge_fraction"] > 0
            and thickness[f"{edge}_edge_thickness_m"] > 0
            for index, edge in enumerate(("leading", "trailing"))
        ]
    else:
        context = thickness_context(section.mapping, section.parameters)
        rounded = [closed[0] and leading_edge_radius(thickness, **context) > 0, False]
    normals = [
        np.array([-np.cos(beta), np.sin(beta)])
        for beta in (section.beta[0], section.beta[-1])
    ]

    def side(points, first, last, material):
        distance = np.r_[
            0.0, np.cumsum(np.linalg.norm(np.diff(points, axis=0), axis=1))
        ]
        keep = np.r_[True, np.diff(distance) > tolerance * 0.001]
        points, distance = points[keep], distance[keep]
        tangent0 = (
            first
            if first is not None
            else (points[1] - points[0]) / (distance[1] - distance[0])
        )
        tangent1 = (
            last
            if last is not None
            else (points[-1] - points[-2]) / (distance[-1] - distance[-2])
        )
        spline = make_interp_spline(
            distance / distance[-1],
            points,
            k=3,
            bc_type=([(1, tangent0 * distance[-1])], [(1, tangent1 * distance[-1])]),
        )
        # CAD arclength parameters differ between the independently shaped
        # sections. Retain the common body/cap sampling coordinate for
        # transferring corresponding material points between the sections.
        spline.impeller_material = (distance / distance[-1], np.asarray(material)[keep])
        return spline

    splines = [
        side(
            plus,
            normals[0] if rounded[0] else None,
            -normals[1] if rounded[1] else None,
            (
                section.u
                if getattr(section, "sample_u", None) is None
                else section.sample_u
            ),
        )
    ]
    if not closed[1]:
        splines.append(BSpline([0, 0, 1, 1], [plus[-1], minus[-1]], 1))
    splines.append(
        side(
            minus[::-1],
            -normals[1] if rounded[1] else None,
            normals[0] if rounded[0] else None,
            (
                section.u
                if getattr(section, "sample_u", None) is None
                else section.sample_u
            )[::-1],
        )
    )
    if not closed[0]:
        splines.append(BSpline([0, 0, 1, 1], [minus[0], plus[0]], 1))
    sampled = np.vstack(
        [
            spline(np.unique(np.r_[spline.t, (spline.t[:-1] + spline.t[1:]) / 2]))[:-1]
            for spline in splines
        ]
        + [splines[0](np.array([0.0]))]
    )
    polyline = np.vstack((plus, minus[::-1], plus[:1]))
    deviation = max(
        shared._curve_distance(sampled, polyline).max(),
        shared._curve_distance(polyline, sampled).max(),
    )
    if deviation > max(1e-7, np.ptp(polyline[:, 1]) * 5e-4):
        raise ValueError(
            "The impeller CAD boundary needs finer profile sampling for this edge shape."
        )
    return {
        "provider": "turbodash_impeller",
        "pitch": pitch,
        "boundary_splines": splines,
        "blade_curve": {"x": sampled[:, 0].tolist(), "y": sampled[:, 1].tolist()},
        "trailing_edge": {"x": [], "y": []},
        "metal_angle_in": -float(np.rad2deg(section.beta[0])),
        "metal_angle_out": -float(np.rad2deg(section.beta[-1])),
        "cad_polyline_deviation_mm": float(deviation),
    }


def _project(points, splines):
    """Find each collar node's closest reference CAD segment and parameter."""
    # Compare a projection onto *each* side. Shared tip samples can tie in a
    # nearest-sample query even when the actual point lies on the other side.
    # Include native CAD knots to resolve the smallest rounded-edge samples.
    curve = np.zeros(len(points), dtype=int)
    location = np.zeros(len(points))
    best = np.full(len(points), np.inf)
    for number, spline in enumerate(splines):
        parameters = np.unique(np.r_[np.linspace(0.0, 1.0, 4001), spline.t])
        index = cKDTree(spline(parameters)).query(points)[1]
        t = parameters[index].copy()
        lower = parameters[np.maximum(0, index - 2)]
        upper = parameters[np.minimum(len(parameters) - 1, index + 2)]
        first = spline.derivative()
        second = spline.derivative(2) if spline.k > 1 else None
        for _ in range(12):
            delta, tangent = spline(t) - points, first(t)
            denominator = np.sum(tangent * tangent, axis=1)
            if second is not None:
                denominator += np.sum(delta * second(t), axis=1)
            t = np.clip(t - np.sum(delta * tangent, axis=1) / denominator, lower, upper)
        distance = np.sum((spline(t) - points) ** 2, axis=1)
        selected = distance < best
        best[selected], location[selected], curve[selected] = (
            distance[selected],
            t[selected],
            number,
        )
    return curve, location


class ImpellerDesign:
    """Actual independent profiles with imported harmonic mesh deformation."""

    def __init__(self, config, options):
        self.options = options
        self.geometry = build_impeller(config)
        self.meridional_channel = ImpellerMapping(self.geometry, options)
        self.assembly = {}
        self.flow_domain = {
            "inlet_chords": options["inlet_chords"],
            # The per-section ratio below is only an input conversion for
            # TurboDash's meshing kernel's existing CAD builder. The physical cap is prescribed
            # by one shared radial diffuser outlet, independent of blade chord.
            "outlet_chords": 1.0,
            "domain_shift_mode": "manual",
            "domain_shift": 0.0,
            "num_points": 100,
        }
        self._modules = shared._modules()
        self._profiles = {}
        self._sections = {}
        self._deformation = None
        self._mesh_id = None
        self._u = np.unique(
            np.r_[
                self.geometry.u,
                0.5 * (1 - np.cos(np.linspace(0, np.pi, options["profile_points"]))),
            ]
        )
        self.blade = self._blade(0.5)
        self.curves, self.placement = shared._center_passage(
            self._modules,
            self.blade,
            self._flow_settings(self.blade, 0.5),
            self.meridional_channel.reference_chord * 1e-4,
        )
        self.flow_domain["domain_shift"] = (
            self.curves["shift_mm"] / self.meridional_channel.pitch
        )
        self.curves.update(
            blade_curve=self._modules["passage"].blade_contour(self.blade),
            trailing_edge=np.empty((0, 2)),
        )
        self._sections[0.5] = (self.blade, self.curves)

    def _flow_settings(self, blade, eta):
        contour = self._modules["passage"].blade_contour(blade)
        chord = np.ptp(contour[:, 1])
        cap = (
            -self.meridional_channel.reference_radius
            * self.meridional_channel.outlet_prime(eta)
        )
        extension = (contour[:, 1].min() - cap) / chord
        if extension <= 0:
            raise ValueError(
                "The downstream domain must end beyond the full rounded blade profile."
            )
        return self.flow_domain | {"outlet_chords": float(extension)}

    def _blade(self, eta):
        if eta not in self._profiles:
            geometry = self.geometry
            section = _build_section(
                geometry.mapping,
                geometry._section_interpolator(eta),
                self._u,
                geometry.config["numerics"]["integration_points"],
                rake=geometry.rake_control,
            )
            self._profiles[eta] = _profile(
                section,
                self.meridional_channel.reference_radius,
                self.meridional_channel.pitch,
            )
        return self._profiles[eta]

    def section(self, eta):
        eta = float(eta)
        if eta not in self._sections:
            blade = self._blade(eta)
            curves = self._modules["rotor"]._flow_domain(
                blade, self._flow_settings(blade, eta)
            )
            curves.update(
                blade_curve=self._modules["passage"].blade_contour(blade),
                trailing_edge=np.empty((0, 2)),
            )
            self._modules["row"].require_containment(blade, curves)
            self._sections[eta] = blade, curves
        return self._sections[eta]

    def deform_section(self, section, numerics, eta):
        from turbodash.meshing.kernel.meshing.mesh_3d import CoreDeformation
        from turbodash.meshing.kernel.meshing.mesh_2d import (
            reconstruct_inflation,
            edge_topology,
        )
        from turbodash.meshing.kernel.geometry.meridional_channel import (
            corresponding_boundary,
        )

        if eta == 0.5:
            return section["xy"].copy()
        if self._mesh_id != id(section):
            protected = None
            if section["profile"]["enabled"]:
                owners, parameters = _project(
                    section["xy"], self.blade["boundary_splines"]
                )
                nearest = np.empty_like(section["xy"])
                for number, spline in enumerate(self.blade["boundary_splines"]):
                    selected = owners == number
                    nearest[selected] = spline(parameters[selected])
                within_stack = np.linalg.norm(
                    section["xy"] - nearest, axis=1
                ) <= section["profile"]["stack_thickness"] * (1 + 1e-7)
                # Recombination also creates quadrilaterals in the free core;
                # cell type cannot identify inflation membership. CAD distance
                # includes the actual normal layers and rounded-tip fans only.
                cells = [cell for block in section["cells"].values() for cell in block]
                mask, _, _ = reconstruct_inflation(
                    section["xy"],
                    cells,
                    edge_topology(cells),
                    section["boundaries"]["blade"],
                    numerics["inflation_layers"],
                )
                columns = (
                    np.concatenate(
                        [cell for cell, include in zip(cells, mask) if include]
                    )
                    if mask.any()
                    else np.empty(0, dtype=int)
                )
                protected = np.union1d(np.flatnonzero(within_stack), columns)
            self._deformation = CoreDeformation(
                section,
                numerics,
                sliding_boundaries=("inlet", "outlet"),
                protected_nodes=protected,
                weight_mode="mean_value",
                untangle=True,
            )
            self._mesh_id = id(section)
            self._collar = self._deformation.collar
            self._projection = _project(
                section["xy"][self._collar], self.blade["boundary_splines"]
            )
        blade, curves = self.section(eta)
        sources, targets = self.blade["boundary_splines"], blade["boundary_splines"]
        if len(sources) != len(targets):
            raise ValueError(
                "Spanwise changes between open and rounded edge topology cannot share one reference mesh."
            )
        target = section["xy"].copy()
        owners, parameters = self._projection
        for number, (source, destination) in enumerate(zip(sources, targets)):
            selected = owners == number
            if not np.any(selected):
                continue
            ids, t = self._collar[selected], parameters[selected]
            target_t = t
            if hasattr(source, "impeller_material"):
                source_t, source_u = source.impeller_material
                destination_t, destination_u = destination.impeller_material
                material = np.interp(t, source_t, source_u)
                if destination_u[-1] < destination_u[0]:
                    destination_u, destination_t = (
                        destination_u[::-1],
                        destination_t[::-1],
                    )
                target_t = np.interp(material, destination_u, destination_t)
            a, b = source.derivative()(t), destination.derivative()(target_t)
            a /= np.linalg.norm(a, axis=1)[:, None]
            b /= np.linalg.norm(b, axis=1)[:, None]
            normal_a, normal_b = np.column_stack((-a[:, 1], a[:, 0])), np.column_stack(
                (-b[:, 1], b[:, 0])
            )
            offset = section["xy"][ids] - source(t)
            target[ids] = (
                destination(target_t)
                + np.sum(offset * a, axis=1)[:, None] * b
                + np.sum(offset * normal_a, axis=1)[:, None] * normal_b
            )
        for name, edges in section["boundaries"].items():
            if name != "blade":
                ids = np.unique(edges)
                target[ids] = corresponding_boundary(
                    section["xy"][ids], name, self.curves, curves
                )
        previous_repairs = len(self._deformation.untangling)
        try:
            return self._deformation.deform_prescribed(
                target, self.meridional_channel.pitch
            )
        finally:
            for record in self._deformation.untangling[previous_repairs:]:
                record["span_fraction"] = float(eta)


def build_design(config, *, options=None):
    return ImpellerDesign(normalize_config(config), resolve_options(config, options))


def load_design(directory):
    directory = Path(directory)
    source = json.loads(
        (directory / "source_impeller.json").read_text(encoding="utf-8")
    )
    metadata = json.loads(
        (directory / "geometry_metadata.json").read_text(encoding="utf-8")
    )
    return build_design(source, options=metadata["options"])


def load_section(directory, *, design=None):
    """Load topology without discarding the impeller's independent span laws."""
    directory = Path(directory)
    with np.load(directory / "reference_mesh.npz", allow_pickle=False) as arrays:
        section = {name: arrays[name] for name in ("xy", "slave", "master")}
        section["cells"] = {
            int(name[6:]): arrays[name]
            for name in arrays.files
            if name.startswith("cells_")
        }
        section["boundaries"] = {
            name[9:]: arrays[name]
            for name in arrays.files
            if name.startswith("boundary_")
        }
    metadata = json.loads(
        (directory / "reference_definition.json").read_text(encoding="utf-8")
    )
    section.update(profile=metadata["profile"], transition=metadata["transition"])
    return section, design or load_design(directory)


def _write(path, value):
    pending = path.with_suffix(path.suffix + ".tmp")
    pending.write_text(json.dumps(value, indent=2, allow_nan=False), encoding="utf-8")
    for attempt in range(21):
        try:
            pending.replace(path)
            return
        except PermissionError:
            if attempt == 20:
                raise
            sleep(0.05)


def _configuration_for_design(design):
    """Use the kept three-input resolver on this actual midspan passage."""
    from turbodash.meshing.controls import (
        curvature_limited_growth,
        geometric_profile,
        resolve_controls,
    )
    from turbodash.meshing.turbomoc import _mesh_configuration

    options = design.options
    configuration = _mesh_configuration(options)
    if options["spanwise_distribution"] == "endwall":
        configuration["mesh"]["numerics"]["endwall_inflation"] = _endwall_options(options)
    resolved = resolve_controls(
        design.blade,
        design.curves,
        target_size=options["target_size_mm"],
        first_height=options["first_height_mm"],
        growth_ratio=options["inflation_growth"],
        surface_size_factor=options["surface_size_factor"],
        curvature_elements=options["curvature_elements"],
        clearance_fraction=options["clearance_fraction"],
        outer_normal_aspect_limit=options["outer_normal_aspect_limit"],
        base_numerics=configuration["mesh"]["numerics"],
    )
    numerics, diagnostics = resolved["numerics"], resolved["diagnostics"]
    automatic = deepcopy(diagnostics)
    numerics.update(
        {
            name: options[name]
            for name in (
                "recombine",
                "recombination_algorithm",
                "smoothing_steps",
                "core_quality_optimization",
            )
        }
    )
    if options["algorithm"] is not None:
        numerics["algorithm"] = options["algorithm"]
    elif not options["inflation_enabled"]:
        numerics["algorithm"] = 8
    inflation = numerics["inflation_layers"]
    if options["blade_size_mm"] is not None:
        # Older requests explicitly own this wall-size limit. They do not
        # opt into the compact policy's automatic tangential-spacing cap.
        numerics["blade_size"] = options["blade_size_mm"]
    if options["inflation_thickness_mm"] is not None:
        # Retain an explicit older API request. It replaces the automatic
        # extent only; the requested first height and maximum-growth meaning
        # remain intact, using the same shared helpers as the compact policy.
        thickness = options["inflation_thickness_mm"]
        previous_profile = diagnostics["nominal_profile"]
        curvature_thickness = (
            diagnostics["growth_cap"]["maximum_curvature_times_thickness"]
            * thickness
            / inflation["thickness"]
        )
        growth = curvature_limited_growth(
            options["inflation_growth"],
            numerics["curvature_elements"],
            curvature_thickness,
            outer_normal_aspect_limit=options["outer_normal_aspect_limit"],
        )
        profile = geometric_profile(
            inflation["first_height"], growth, maximum_thickness=thickness
        )
        inflation.update(thickness=thickness, growth_ratio=growth)
        diagnostics.update(
            nominal_profile=profile,
            effective_growth_ratio=growth,
            extent_profile_before_growth_cap=geometric_profile(
                inflation["first_height"],
                options["inflation_growth"],
                maximum_thickness=thickness,
            ),
        )
        diagnostics["growth_cap"].update(
            active=growth < options["inflation_growth"],
            maximum_curvature_times_thickness=curvature_thickness,
        )
        diagnostics["last_layer_aspect_ratio_estimate"] = {
            key: value * previous_profile["last_height"] / profile["last_height"]
            for key, value in diagnostics["last_layer_aspect_ratio_estimate"].items()
        }
    inflation["enabled"] = options["inflation_enabled"]
    diagnostics["inflation_enabled"] = options["inflation_enabled"]
    legacy = {
        name: options[name]
        for name in ("blade_size_mm", "domain_size_mm", "inflation_thickness_mm")
        if options[name] is not None
    }
    if legacy:
        diagnostics = {
            "policy": "legacy-explicit-overrides",
            "length_basis": automatic["length_basis"],
            "inputs": automatic["inputs"],
            "legacy_overrides": legacy,
            "inflation_enabled": options["inflation_enabled"],
            "effective_growth_ratio": inflation["growth_ratio"],
            "nominal_profile": diagnostics["nominal_profile"],
            "automatic_recommendation": automatic,
        }
    else:
        diagnostics["legacy_overrides"] = {}
    configuration["mesh"]["numerics"] = numerics
    configuration["mesh"]["cgns"]["enabled"] = False
    return configuration, diagnostics


def _reference_diagnostics(section, numerics, directory):
    """Save measured 2D inventories and area transitions, without new gates."""
    from turbodash.meshing.kernel.meshing.mesh_2d import analyze_mesh

    cells = [cell for block in section["cells"].values() for cell in block]
    report = analyze_mesh(
        section["xy"],
        cells,
        np.arange(1, len(cells) + 1),
        section["boundaries"],
        periodic_map=dict(zip(section["slave"], section["master"])),
        inflation=numerics["inflation_layers"],
    )
    data = report.pop("cell_data")
    np.savez_compressed(directory / "reference_cell_data.npz", **data)
    _write(directory / "reference_report.json", report)
    return {
        "boundary_counts": {
            name: int(len(edges)) for name, edges in section["boundaries"].items()
        },
        "adjacent_area_ratio": report["adjacent_area_ratio"],
        "inflation_core_area_ratio": report["inflation_core_area_ratio"],
    }


def generate_mesh(config, output_directory, *, options=None, progress=None):
    """Generate the real midspan reference and independently shaped 3D sweep.

    Run in a separate worker process because Gmsh has process-global state.
    Publish the validated reference immediately, even if a later sweep fails.
    """
    started = perf_counter()
    directory = Path(output_directory)
    if any(
        (directory / name).exists()
        for name in ("manifest.json", "reference_mesh.npz", "volume_data.npz")
    ):
        raise ValueError(
            "Choose a fresh artifact directory for each impeller mesh job."
        )
    design = build_design(config, options=options)
    mesh = import_module("turbodash.meshing.kernel.meshing.mesh_3d")
    configuration, resolved_controls = _configuration_for_design(design)
    numerics = configuration["mesh"]["numerics"]
    directory.mkdir(parents=True, exist_ok=True)
    mapping = design.meridional_channel
    metadata = {
        "source_fingerprint": config_fingerprint(normalize_config(config)),
        "coordinate_units": "mm",
        "axis_of_rotation": "Z",
        "blade_count": design.geometry.blade_count,
        "stage_number": 1,
        "row": "impeller",
        "geometry_type": "radial",
        "options": design.options,
        "resolved_controls": resolved_controls,
        "reference_radius_mm": mapping.reference_radius,
        "reference_prime_chord": mapping.prime_chord(0.5),
        "reference_chord_mm": mapping.reference_chord,
        "downstream_interfaces": mapping.domain_interfaces(),
        "downstream_definition": "Common radial interspace/diffuser lengths from R2; pinch_ratio=b3/b2.",
        "source_package": str(shared.meshing_source()),
        "meshing_backend": "turbodash.meshing.kernel",
        "reference_cad_polyline_deviation_mm": design.blade[
            "cad_polyline_deviation_mm"
        ],
        "geometry_model": "independent impeller sections on exact curved stream surfaces",
        "notes": [
            "Midspan conformal reference; imported Gmsh mesh and harmonic deformation.",
            "No tip clearance. Inflation, when enabled, is section-normal, not 3D wall-normal.",
        ],
    }
    _write(directory / "source_impeller.json", normalize_config(config))
    _write(directory / "geometry_metadata.json", metadata)
    _write(directory / "mesh_configuration.json", configuration)

    def stage_progress(label, fraction, offset, scale):
        if progress is not None:
            progress(label, None if fraction is None else offset + scale * fraction)

    reference = mesh.reference_mesh(
        design,
        configuration,
        directory,
        progress=lambda label, fraction=None: stage_progress(label, fraction, 0.0, 0.5),
    )
    section, _ = load_section(directory, design=design)
    reference.update(_reference_diagnostics(section, numerics, directory))
    _write(directory / "reference_summary.json", reference)
    manifest = {
        "stage": "reference",
        "reference_available": True,
        "metadata": metadata,
        "reference_summary": reference,
        "elapsed_s": perf_counter() - started,
        "paths": {
            "reference_mesh": "reference_mesh.msh",
            "reference_data": "reference_mesh.npz",
            "reference_definition": "reference_definition.json",
            "reference_summary": "reference_summary.json",
            "reference_report": "reference_report.json",
            "reference_cell_data": "reference_cell_data.npz",
            "metadata": "geometry_metadata.json",
            "source": "source_impeller.json",
            "configuration": "mesh_configuration.json",
            "readme": "README.txt",
        },
    }
    (directory / "README.txt").write_text(
        "Validated impeller midspan 2D reference mesh.\n"
        "Reference chart: q=(-Rref*theta,-Rref*mprime), in mm; it is not a physical flat passage.\n"
        "Source geometry uses metres. Mesh settings use reference-chart millimetres.\n"
        "Interspace and diffuser lengths are physical radial lengths from the common channel exit.\n"
        "This reference remains usable if the 3D sweep fails. See manifest.json for its stage and any error.\n",
        encoding="utf-8",
    )
    _write(directory / "manifest.json", manifest)
    stage_progress("2D reference mesh ready; building the 3D volume", 0.0, 0.5, 0.5)

    def save_deformation_diagnostics():
        deformation = getattr(design, "_deformation", None)
        diagnostics = {
            "method": "Mean-value harmonic deformation with local free-core Jacobian repair",
            "coordinate_basis": "annular_conformal_reference_mm",
            "repair_constraints": "Blade, inflation, periodic and outer-boundary nodes remain fixed during repair",
            "repairs": getattr(deformation, "untangling", []),
        }
        _write(directory / "deformation_diagnostics.json", diagnostics)
        return diagnostics

    try:
        if not getattr(mesh, "SUPPORTS_INDEPENDENT_SECTIONS", False):
            raise RuntimeError(
                "The packaged meshing kernel lacks independent-section deformation; reinstall turbodash-core."
            )
        volume = mesh.volume_mesh(
            section,
            design,
            configuration,
            directory,
            progress=lambda label, fraction=None: stage_progress(
                label, fraction, 0.5, 0.5
            ),
        )
    except Exception as error:
        manifest.update(
            volume_error=str(error),
            elapsed_s=perf_counter() - started,
            deformation=save_deformation_diagnostics(),
        )
        manifest["paths"]["deformation"] = "deformation_diagnostics.json"
        _write(directory / "manifest.json", manifest)
        raise ValueError(
            f"3D mesh failed: {error} The validated 2D reference mesh remains available."
        ) from error
    report = json.loads((directory / "mesh_report.json").read_text(encoding="utf-8"))
    manifest = {
        "stage": "volume",
        "reference_available": True,
        "metadata": metadata,
        "reference_summary": reference,
        "summary": volume,
        "report": report,
        "deformation": save_deformation_diagnostics(),
        "elapsed_s": perf_counter() - started,
        "paths": {
            "mesh": "stator_mesh_3d.msh",
            "surfaces": "browser_surfaces.json",
            "volume": "volume_data.npz",
            "report": "mesh_report.json",
            "summary": "mesh_summary.json",
            "deformation": "deformation_diagnostics.json",
            "reference_mesh": "reference_mesh.msh",
            "reference_data": "reference_mesh.npz",
            "reference_definition": "reference_definition.json",
            "reference_summary": "reference_summary.json",
            "reference_report": "reference_report.json",
            "reference_cell_data": "reference_cell_data.npz",
            "metadata": "geometry_metadata.json",
            "source": "source_impeller.json",
            "configuration": "mesh_configuration.json",
            "readme": "README.txt",
        },
    }
    (directory / "README.txt").write_text(
        "TurboDash impeller / native mesh pipeline\n\n"
        "Native Gmsh MSH, NPZ, JSON geometry and browser XYZ coordinates are MILLIMETRES.\n"
        "Rotation axis is Z; XYZ = (r*cos(theta), r*sin(theta), z). Positive theta is counterclockwise.\n"
        "reference_mesh.msh is the midspan CONFORMAL chart q=(-Rref*theta, -Rref*mprime), in mm.\n"
        "mprime is the dimensionless integral dm/r, measured from the blade's reference leading edge.\n"
        "The reference chart is not a physical planar blade passage. Size controls use chart mm.\n"
        "stator_mesh_3d.msh is TurboDash's meshing kernel's standard filename for this actual IMPELLER fluid passage.\n"
        "The seven surface patches are blade, hub, shroud, inlet, outlet, periodic_left, periodic_right.\n"
        "The periodic-left to periodic-right transform rotates by -360/blade_count degrees about Z.\n"
        "Every span evaluates the original independent angle/thickness/footprint/stacking/rake laws.\n"
        "There is no tip clearance. Recombined quads sweep into hexahedra; remaining triangles into prisms.\n"
        "Blade inflation and quad recombination are enabled by default.\n"
        "Interspace and diffuser lengths are common physical radial lengths from the channel exit.\n"
        "The optional pinch moves the shroud toward a fixed hub unless another side is selected.\n"
        "Only meshes with positive sampled Gmsh Jacobians/quality and audited periodicity are published.\n"
        "Positive Jacobians do not imply a CFD-ready mesh. Inspect low-quality cells before refinement.\n"
        "Quality definitions are TurboDash's meshing kernel's and may differ from your CFD solver's metrics.\n"
        "This bundle contains native Gmsh files; no CGNS export is generated by this prototype.\n"
        "Read geometry_metadata.json, source_impeller.json and mesh_configuration.json for provenance.\n"
        "Use turbodash.geometry.impeller.meshing.load_section to reload the independent-span design.\n",
        encoding="utf-8",
    )
    if "endwall_inflation" in volume:
        manifest["paths"].update(spanwise_grid="spanwise_grid.npz", endwall_report="endwall_report.json")
    _write(directory / "manifest.json", manifest)
    return manifest
