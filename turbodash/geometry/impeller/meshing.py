"""Impeller boundary adapter for TurboMoC's existing 2D/3D mesh pipeline.

The impeller remains authoritative: every span evaluates its own angle,
thickness, footprint, stacking and rake laws. TurboMoC owns CAD meshing, the
sparse harmonic core solve, volume connectivity, quality and inspection.
Native meshes use millimetres and rotate about Z. The reference chart is
q=(-Rref*theta, -Rref*mprime); it is not a flattened physical 2D passage.
"""

from __future__ import annotations

from importlib import import_module
import json
from pathlib import Path
from time import perf_counter, sleep

import numpy as np
from scipy.interpolate import BSpline, make_interp_spline
from scipy.spatial import cKDTree

from .config import normalize_config, config_fingerprint
from .geometry import build_impeller, _build_section, chart_to_xyz
from .mesh_domain import DownstreamDomain
from ..blade_parametrization import turbomoc_adapter as shared


def resolve_options(config, options=None):
    """Cheap deterministic mesh controls; sizes are reference-chart mm."""
    config = normalize_config(config)
    d = config["dimensions"]
    radius = (d["inlet_hub_radius"] + d["inlet_shroud_radius"]) / 2
    length = 1000 * np.hypot(d["axial_length"], d["outlet_radius"] - radius)
    defaults = {
        "profile_points": 601,
        "blade_size_mm": length / 35,
        "domain_size_mm": length / 8,
        "span_layers": 25,
        "span_stretch": 1.5,
        "inlet_chords": 0.15,
        "interspace_length_mm": 1000 * d["outlet_radius"] * 0.1,
        "diffuser_length_mm": 1000 * d["outlet_radius"] * 0.2,
        "pinch_ratio": 1.0,
        "pinch_side": "shroud",
        "inflation_enabled": True,
        "first_height_mm": length / 1000,
        "inflation_thickness_mm": length / 100,
        "inflation_growth": 1.2,
        "algorithm": None,
        "recombine": True,
        "curvature_elements": 30,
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
    integer_controls = (
        ("profile_points", 101, 3001),
        ("span_layers", 2, 200),
        ("curvature_elements", 0, 1000),
        ("recombination_algorithm", 0, 3),
        ("smoothing_steps", 0, 100),
    )
    for name, low, high in integer_controls:
        value = result[name]
        if (
            isinstance(value, (bool, np.bool_))
            or not isinstance(value, (int, np.integer))
            or not low <= value <= high
        ):
            raise ValueError(f"{name} must be an integer from {low} to {high}.")
        result[name] = int(value)
    for name in (
        defaults.keys()
        - {item[0] for item in integer_controls}
        - {
            "inflation_enabled",
            "recombine",
            "pinch_side",
            "algorithm",
        }
    ):
        value = result[name]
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
    for name in ("inflation_enabled", "recombine"):
        if type(result[name]) is not bool:
            raise ValueError(f"{name} must be true or false.")
    if result["algorithm"] is not None and (
        isinstance(result["algorithm"], bool) or result["algorithm"] not in (6, 8)
    ):
        raise ValueError(
            "algorithm must be Auto, 6 (Frontal-Delaunay), or 8 (quad-oriented)."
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
    if result["domain_size_mm"] < result["blade_size_mm"]:
        raise ValueError("Domain size must be at least blade size.")
    if (
        result["inflation_growth"] <= 1
        or result["inflation_thickness_mm"] < result["first_height_mm"]
    ):
        raise ValueError("Inflation requires growth > 1 and thickness >= first height.")
    return result


class _Definition:
    def __init__(self, config):
        self.config = config

    def to_dict(self):
        # Explicit provider marker prevents accidentally reconstructing this
        # independent-span design as TurboMoC's similar-section wall loft.
        return {
            "type": "turbodash_impeller",
            "config": self.config,
            "num_blades": self.config["blade_count"],
        }


class ImpellerMapping:
    """TurboMoC mapping protocol backed by the exact impeller coordinate map."""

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
            # TurboMoC's existing CAD builder. The physical cap is prescribed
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
        from turbo_moc.meshing.mesh_3d import CoreDeformation
        from turbo_moc.meshing.mesh_2d import reconstruct_inflation, edge_topology
        from turbo_moc.geometry.meridional_channel import corresponding_boundary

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
    mesh = import_module("turbo_moc.meshing.mesh_3d")
    from turbodash.meshing.turbomoc import _mesh_configuration

    configuration = _mesh_configuration(design.options)
    numerics = configuration["mesh"]["numerics"]
    for name in (
        "recombine",
        "curvature_elements",
        "recombination_algorithm",
        "smoothing_steps",
    ):
        numerics[name] = design.options[name]
    if design.options["algorithm"] is not None:
        numerics["algorithm"] = design.options["algorithm"]
    configuration["mesh"]["cgns"]["enabled"] = False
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
        "reference_radius_mm": mapping.reference_radius,
        "reference_prime_chord": mapping.prime_chord(0.5),
        "reference_chord_mm": mapping.reference_chord,
        "downstream_interfaces": mapping.domain_interfaces(),
        "downstream_definition": "Common radial interspace/diffuser lengths from R2; pinch_ratio=b3/b2.",
        "source_package": str(shared.turbo_moc_source()),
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
    section, _ = load_section(directory, design=design)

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
                "The 3D impeller needs TurboMoC's independent-section deformation hook; update the companion checkout."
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
            "metadata": "geometry_metadata.json",
            "source": "source_impeller.json",
            "configuration": "mesh_configuration.json",
            "readme": "README.txt",
        },
    }
    (directory / "README.txt").write_text(
        "TurboDash impeller / imported TurboMoC mesh pipeline\n\n"
        "Native Gmsh MSH, NPZ, JSON geometry and browser XYZ coordinates are MILLIMETRES.\n"
        "Rotation axis is Z; XYZ = (r*cos(theta), r*sin(theta), z). Positive theta is counterclockwise.\n"
        "reference_mesh.msh is the midspan CONFORMAL chart q=(-Rref*theta, -Rref*mprime), in mm.\n"
        "mprime is the dimensionless integral dm/r, measured from the blade's reference leading edge.\n"
        "The reference chart is not a physical planar blade passage. Size controls use chart mm.\n"
        "stator_mesh_3d.msh is TurboMoC's standard filename for this actual IMPELLER fluid passage.\n"
        "The seven surface patches are blade, hub, shroud, inlet, outlet, periodic_left, periodic_right.\n"
        "The periodic-left to periodic-right transform rotates by -360/blade_count degrees about Z.\n"
        "Every span evaluates the original independent angle/thickness/footprint/stacking/rake laws.\n"
        "There is no tip clearance. Recombined quads sweep into hexahedra; remaining triangles into prisms.\n"
        "Blade inflation and quad recombination are enabled by default.\n"
        "Interspace and diffuser lengths are common physical radial lengths from the channel exit.\n"
        "The optional pinch moves the shroud toward a fixed hub unless another side is selected.\n"
        "Only meshes with positive sampled Gmsh Jacobians/quality and audited periodicity are published.\n"
        "Positive Jacobians do not imply a CFD-ready mesh. Inspect low-quality cells before refinement.\n"
        "Quality definitions are TurboMoC's and may differ from your CFD solver's metrics.\n"
        "This bundle contains native Gmsh files; no CGNS export is generated by this prototype.\n"
        "Read geometry_metadata.json, source_impeller.json and mesh_configuration.json for provenance.\n"
        "Use turbodash.geometry.impeller.meshing.load_section to reload the independent-span design.\n",
        encoding="utf-8",
    )
    _write(directory / "manifest.json", manifest)
    return manifest
