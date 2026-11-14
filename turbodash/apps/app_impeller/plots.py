"""Native engineering scenes from evaluated geometry; no duplicate shape laws."""

from numbers import Real
from types import SimpleNamespace

import numpy as np
from dash import html
from scipy.special import expit

from turbodash.geometry.blade_parametrization.thickness_models import (
    family_of as thickness_family,
    full_thickness,
    sampling_grid as thickness_sampling_grid,
    thickness_curve,
    trailing_edge_is_rounded,
)
from turbodash.geometry.impeller.angles import metal_angle, family_of, sampling_grid
from turbodash.geometry.impeller.geometry import thickness_context

HUB_COLOR = "#176b89"
SHROUD_COLOR = "#d16b27"

GRAPH_CONFIG = {
    "displaylogo": False,
    "responsive": True,
    "scrollZoom": False,
    "modeBarButtonsToRemove": ["lasso2d", "select2d"],
    "toImageButtonOptions": {"format": "svg", "filename": "impeller_geometry"},
}


def _refined_law(function, initial, tolerance):
    """Sample the maintained law until straight display segments resolve it."""
    u = np.unique(initial)
    for _ in range(12):
        y = function(u)
        middle = 0.5 * (u[:-1] + u[1:])
        error = np.abs(function(middle) - 0.5 * (y[:-1] + y[1:]))
        indices = np.flatnonzero(error > tolerance)
        if not len(indices) or len(u) >= 4000:
            return u, y
        if len(u) + len(indices) > 4000:
            indices = indices[np.argsort(error[indices])[-(4000 - len(u)) :]]
        u = np.unique(np.r_[u, middle[indices]])
    return u, function(u)


def _section_laws(section, count):
    control = section.parameters
    camber = control["camberline"]
    thickness = control["thickness"]
    context = thickness_context(section.mapping, control)
    base = 0.5 * (1 - np.cos(np.linspace(0, np.pi, count)))
    if family_of(camber) == "turning":
        fraction = np.linspace(1e-6, 1 - 1e-6, 161)
        log_odds = (np.log(fraction) - np.log1p(-fraction)) / camber[
            "turning_concentration"
        ]
        log_odds += np.log(camber["turning_location"]) - np.log1p(
            -camber["turning_location"]
        )
        # Preserve the concentrated legacy-law sampling exactly.
        angle_grid = np.r_[base, expit(log_odds), camber["turning_location"]]
    else:
        angle_grid = sampling_grid(camber, count)
    angle = _refined_law(
        lambda u: metal_angle(u, camber), angle_grid, np.deg2rad(0.002)
    )
    if thickness_family(thickness) == "denton":
        edge = 0.5 * (1 - np.cos(np.linspace(0, np.pi, 51)))
        thickness_grid = np.r_[
            base,
            thickness["leading_edge_fraction"] * edge,
            1 - thickness["trailing_edge_fraction"] * edge,
            thickness["maximum_thickness_location"],
        ]
    else:
        thickness_grid = thickness_sampling_grid(thickness, count, **context)
    full = _refined_law(
        lambda u: full_thickness(u, thickness, **context),
        thickness_grid,
        5e-7,
    )
    if thickness_family(thickness) == "naca" and trailing_edge_is_rounded(thickness):
        tail = thickness_curve(thickness, count, **context)
        # The body remains adaptively resolved. The cap uses its own angular
        # samples because arbitrary wedges need not be a single-valued graph.
        tail = tail[len(thickness_sampling_grid(thickness, count, **context)) :]
        full = (np.r_[full[0], tail[:, 0]], np.r_[full[1], tail[:, 1]])
    return angle, full


def _coordinates(section, prime):
    """Section distances and fractions, all relative to the reference LE/TE."""
    prime = np.asarray(prime)
    meridional_u = section.mapping.u_from_prime(prime)
    physical = section.mapping.physical_distance(meridional_u)
    return {
        "m_prime": prime.tolist(),
        "m": (1000 * physical).tolist(),
        "m_prime_normalized": (prime / section.mapping.prime_length).tolist(),
        "m_normalized": (physical / section.mapping.length_m).tolist(),
    }


def _profile_section(geometry, section, count):
    """Evaluate a dense display section without changing the accepted design.

    Only the requested display section is evaluated. The grid resolves its own
    edge rounding and concentrated turning, independent of interior span grids.
    """
    count = min(1201, max(601, count or 601))
    control = section.parameters
    thickness, camber = control["thickness"], control["camberline"]
    edge = 0.5 * (1 - np.cos(np.linspace(0, np.pi, 51)))
    if family_of(camber) == "turning":
        fraction = np.linspace(1e-6, 1 - 1e-6, 161)
        turning_grid = expit(
            (np.log(fraction) - np.log1p(-fraction)) / camber["turning_concentration"]
            + np.log(camber["turning_location"])
            - np.log1p(-camber["turning_location"])
        )
    else:
        turning_grid = sampling_grid(camber, count)
    mapper = geometry.mapping.section(control["v"])
    if hasattr(mapper, "main_prime_start"):
        start = mapper.main_prime_start / mapper.parent.prime_length
        turning_grid = (turning_grid - start) / (1 - start)
        turning_grid = turning_grid[(turning_grid >= 0) & (turning_grid <= 1)]
    if thickness_family(thickness) == "denton":
        thickness_grid = np.r_[
            thickness["maximum_thickness_location"],
            thickness["leading_edge_fraction"] * edge,
            1 - thickness["trailing_edge_fraction"] * edge,
        ]
    else:
        thickness_grid = thickness_sampling_grid(
            thickness, count, **thickness_context(mapper, control)
        )
    grid = np.unique(
        np.r_[
            0.5 * (1 - np.cos(np.linspace(0, np.pi, count))),
            thickness_grid,
            turning_grid,
        ]
    )
    grid = grid[np.r_[True, np.diff(grid) > 1e-13]]
    grid[0], grid[-1] = 0.0, 1.0
    return geometry.sample_section(control["v"], grid)


def build_scenes(geometry, *, display_points=601, span=0.0):
    """Build the native renderer payload without intermediate figure objects.

    Angle and thickness scenes share one accepted coordinate map. Only the
    selected blade section is evaluated densely; its repeat transforms serve
    every blade count and projection without duplicating profile coordinates.
    """
    from .thickness_handles import descriptors

    editor = angle_editor_metadata(geometry)
    scenes = {
        "angles": dict(
            kind="angles",
            curves=[],
            sections=editor["sections"],
            y_label="Metal angle [degrees]",
        ),
        "thickness": dict(
            kind="thickness",
            curves=[],
            sections=descriptors(geometry.config, geometry=geometry),
            y_label="Full normal thickness [mm]",
        ),
        "profiles": profile_section_data(geometry, span, count=display_points or 601),
        "maps": editor["maps"],
    }
    for index, name, color in ((0, "hub", HUB_COLOR), (-1, "shroud", SHROUD_COLOR)):
        section = geometry.sections[index]
        if display_points is None:
            angle_u, beta = section.u, section.beta
            thickness_u, full = section.u, section.target_thickness_m
        else:
            (angle_u, beta), (thickness_u, full) = _section_laws(section, display_points)
        for kind, u, values in (
            ("angles", angle_u, np.degrees(beta)),
            ("thickness", thickness_u, full * 1000),
        ):
            scenes[kind]["curves"].append(
                dict(
                    section=name,
                    color=color,
                    coordinates=_coordinates(section, section.mapping.prime_length * u),
                    y=values.tolist(),
                )
            )
    return scenes


def angle_editor_metadata(geometry):
    """Accepted Python distance maps and physical metal-angle controls.

    The browser only projects these samples onto the selected distance axes. It
    never evaluates a turning law, Bezier polynomial, or meridional geometry.
    """
    from .angle_handles import descriptors

    u = np.linspace(0.0, 1.0, 1001)
    maps = {}
    for index, name in ((0, "hub"), (-1, "shroud")):
        section = geometry.sections[index]
        maps[name] = {
            "u": u.tolist(),
            **_coordinates(section, u * section.mapping.prime_length),
        }
    return {"sections": descriptors(geometry.config), "maps": maps}


def metric_cards(geometry):
    rake = geometry.diagnostics["rake"]
    lean = np.degrees(geometry.sections[-1].theta[0] - geometry.sections[0].theta[0])
    requested = rake["target_angle_deg"]
    items = [
        ("Main blades", str(geometry.blade_count), "One repeated blade family"),
        (
            "Exit rake",
            "Free" if requested is None else f"{requested:g}°",
            (
                "Prescribed trailing-edge angle"
                if requested is not None
                else "Result of the section wraps"
            ),
        ),
        (
            "Leading-edge azimuth shift",
            f"{lean:+.2f}°",
            "Shroud relative to hub; not local lean",
        ),
        (
            "Thickness residual",
            f"{100*geometry.diagnostics['maximum_relative_thickness_error']:.4f}%",
            "Maximum sampled paired-distance error",
        ),
    ]
    return [
        html.Div(
            [html.Span(label), html.Strong(value)],
            title=detail,
            className="impeller-metric",
        )
        for label, value, detail in items
    ]


def _profile_span(span):
    """Validate a view coordinate without adding shape-feasibility checks."""
    if (
        isinstance(span, (bool, np.bool_))
        or not isinstance(span, Real)
        or not np.isfinite(span)
        or not 0 <= span <= 1
    ):
        raise ValueError("Span location must be a finite number from zero to one.")
    return float(span)


def profile_section_data(geometry, span=0.0, *, count=601, section=None):
    """Prepare one actual span section for all five blade-view coordinates.

    Only the selected section is evaluated. Repetition matrices and bounds
    describe that outline; Cartesian views never substitute the full blade.
    """
    span = _profile_span(span)
    if section is None:
        control = geometry._section_interpolator(span)
        section = _profile_section(geometry, SimpleNamespace(parameters=control), count)

    def curve_data(selected, color, label):
        rounded = trailing_edge_is_rounded(selected.parameters["thickness"])
        reverse = (
            selected.minus_chart[-2::-1] if rounded else selected.minus_chart[::-1]
        )
        outline = np.vstack((selected.plus_chart, reverse, selected.plus_chart[:1]))
        xyzreverse = selected.minus[-2::-1] if rounded else selected.minus[::-1]
        vertices = np.vstack((selected.plus, xyzreverse, selected.plus[:1])) * 1000
        coords = _coordinates(selected, outline[:, 0])
        radius = selected.mapping.from_prime(outline[:, 0])[:, 1] * 1000
        angular = outline[:, 1] - section.theta[0]
        prime_start = getattr(selected.mapping, "main_prime_start", 0.0)
        physical_start = 1000 * getattr(selected.mapping, "main_physical_start_m", 0.0)
        return {
            "conformal": np.column_stack(
                (outline[:, 0] + prime_start, angular)
            ).tolist(),
            "local_circumference": np.column_stack(
                (np.asarray(coords["m"]) + physical_start, radius * angular, radius)
            ).tolist(),
            "cartesian": vertices.tolist(),
            "color": color,
            "label": label,
        }

    curves = {"section": curve_data(section, "#0072bd", "Blade section")}
    splitter = getattr(geometry, "splitter", None)
    if splitter is not None:
        control = splitter._section_interpolator(span)
        selected = _profile_section(
            splitter, SimpleNamespace(parameters=control), count
        )
        curves["splitter"] = curve_data(selected, "#d95319", "Splitter blade")
    blade_count = geometry.blade_count
    order = [0]
    k = 1
    while len(order) < blade_count:
        for index in (-k, k):
            if len(order) < blade_count:
                order.append(index)
        k += 1
    if splitter is not None:
        order = list(range(blade_count))
    offsets = (2 * np.pi / blade_count * np.asarray(order)).tolist()
    matrices = []
    for angle in offsets:
        c, sine = np.cos(angle), np.sin(angle)
        matrix = np.array(
            [[c, -sine, 0, 0], [sine, c, 0, 0], [0, 0, 1, 0], [0, 0, 0, 1]]
        )
        matrices.append(matrix.ravel(order="F").tolist())
    instances = [
        dict(family=family, offset=offset, matrix=matrix)
        for offset, matrix in zip(offsets, matrices)
        for family in curves
    ]
    extents = {key: [] for key in ("xy", "yz", "zx")}
    cumulative = {key: None for key in extents}
    for instance in instances:
        vertices = np.asarray(curves[instance["family"]]["cartesian"])
        matrix = np.asarray(instance["matrix"]).reshape((4, 4), order="F")
        rotated = vertices @ matrix[:3, :3].T
        for key, axes in (("xy", (0, 1)), ("yz", (1, 2)), ("zx", (2, 0))):
            points = rotated[:, axes]
            current = np.array([points.min(axis=0), points.max(axis=0)])
            old = cumulative[key]
            cumulative[key] = (
                current
                if old is None
                else np.array(
                    [np.minimum(old[0], current[0]), np.maximum(old[1], current[1])]
                )
            )
            extents[key].append(cumulative[key].tolist())
    return dict(
        kind="profiles",
        span=span,
        fingerprint=geometry.fingerprint,
        curves=curves,
        offsets=offsets,
        matrices=matrices,
        bounds_by_count=extents,
        blade_count=len(instances),
        **(
            dict(instances=instances, main_blade_count=blade_count)
            if splitter is not None
            else {}
        ),
        chord={
            "conformal": section.mapping.prime_length,
            "meridional_mm": 1000 * section.mapping.length_m,
        },
        x_bounds={
            "conformal": [
                -0.1 * section.mapping.prime_length,
                1.1 * section.mapping.prime_length,
            ],
            "local_circumference": [
                -100 * section.mapping.length_m,
                1100 * section.mapping.length_m,
            ],
        },
        labels={
            "conformal": [
                "Conformal distance [dimensionless]",
                "Angular displacement from leading edge [rad]",
            ],
            "local_circumference": [
                "Meridional distance [mm]",
                "Local circumferential displacement [mm]",
            ],
            "xy": ["Cartesian X [mm]", "Cartesian Y [mm]"],
            "yz": ["Cartesian Y [mm]", "Cartesian Z [mm]"],
            "zx": ["Cartesian Z [mm]", "Cartesian X [mm]"],
        },
    )
