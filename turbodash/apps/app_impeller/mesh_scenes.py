"""Native 2D scenes from saved reference cells and the Python passage map."""

from copy import deepcopy
from functools import lru_cache
import json
from pathlib import Path

import numpy as np


COORDINATES = {
    "m_prime": "Conformal distance [dimensionless]",
    "m": "Meridional distance [mm]",
    "m_prime_normalized": "Normalized conformal distance",
    "m_normalized": "Normalized meridional distance",
}


def empty_scene():
    """Clear native contents while retaining the plot's canvas and camera."""
    return dict(
        kind="mesh", empty=True, curves=[], patches=[], showLegend=False,
        xLabel="", yLabel="",
    )


def cell_edges(cells):
    """Return every unique triangle/quad perimeter edge, without diagonals."""
    parts = [
        np.stack((values, np.roll(values, -1, axis=1)), axis=-1).reshape(-1, 2)
        for values in cells.values() if len(values)
    ]
    return (
        np.unique(np.sort(np.concatenate(parts), axis=1), axis=0)
        if parts else np.empty((0, 2), dtype=int)
    )


def _curve(points, *, name, color="#698a99", width=0.6, segments=False, dash=False, hairline=False):
    return dict(
        points=np.asarray(points).reshape(-1, 2).tolist(), name=name,
        color=color, width=width, segments=segments, dash=dash, hairline=hairline,
    )


def _closed_loops(edges):
    """Follow saved boundary edges; open components simply have no fill."""
    remaining = {tuple(sorted(map(int, edge))) for edge in edges}
    adjacency = {}
    for a, b in remaining:
        adjacency.setdefault(a, set()).add(b)
        adjacency.setdefault(b, set()).add(a)
    while remaining:
        first = min(remaining)
        remaining.remove(first)
        path = list(first)
        while path[-1] != path[0]:
            current = path[-1]
            following = next((
                node for node in sorted(adjacency[current])
                if tuple(sorted((current, node))) in remaining
            ), None)
            if following is None:
                break
            remaining.remove(tuple(sorted((current, following))))
            path.append(following)
        if path[-1] == path[0] and len(path) >= 4:
            yield path


def _patch(points, name):
    from .walls import _filled_patch

    patch = _filled_patch(points, name)
    return {**patch, "color": "#b8bec2", "opacity": 0.65}


def profile_scene(section, design, coordinate="m_prime_normalized"):
    """Display exact saved nodes and cell connectivity in the chosen chart."""
    coordinate = coordinate if coordinate in COORDINATES else "m_prime_normalized"
    mapping = design.meridional_channel
    # The stored chart is q=(-Rref*theta, -Rref*mprime), in millimetres.
    chart = -np.asarray(section["xy"], dtype=float)[:, ::-1] / mapping.reference_radius
    prime = chart[:, 0]
    prime_chord = float(mapping.prime_chord(0.5))
    section_map = design.geometry.mapping.section(0.5)
    physical_chord = float(section_map.physical_distance(1.0)) * 1000
    if coordinate in {"m", "m_normalized"}:
        if hasattr(mapping, "physical_distance_from_prime"):
            x = np.asarray(mapping.physical_distance_from_prime(prime, 0.5))
        else:
            x = 1000 * section_map.physical_distance(section_map.u_from_prime(prime))
        if coordinate == "m_normalized":
            x = x / physical_chord
    else:
        x = prime / prime_chord if coordinate == "m_prime_normalized" else prime
    vertices = np.column_stack((x, chart[:, 1]))
    edges = cell_edges(section["cells"])
    curves = [_curve(vertices[edges], name="Cell edges", segments=True, hairline=True)]
    patches = []
    for name, boundary in section.get("boundaries", {}).items():
        boundary = np.asarray(boundary, dtype=int).reshape(-1, 2)
        body = "blade" in name or "splitter" in name
        color = "#171c1f" if body else "#526d79"
        curves.append(_curve(
            vertices[boundary], name=name.replace("_", " ").title(),
            color=color, width=1.3 if body else 1.0, segments=True,
        ))
        if body:
            patches.extend(_patch(vertices[loop], name) for loop in _closed_loops(boundary))
    return dict(
        kind="mesh", empty=False, curves=curves, patches=patches,
        coordinate=coordinate, fingerprint=design.geometry.fingerprint,
        xLabel=COORDINATES[coordinate], yLabel="Angular position [rad]",
        equalScale=coordinate == "m_prime", showLegend=False,
        meta=dict(
            span_fraction=0.5, prime_chord=prime_chord,
            meridional_chord_mm=physical_chord, section_nodes=len(vertices),
            section_cells=sum(len(values) for values in section["cells"].values()),
            triangle_cells=sum(len(values) for values in section["cells"].values() if values.shape[1] == 3),
            quadrilateral_cells=sum(len(values) for values in section["cells"].values() if values.shape[1] == 4),
            cell_edges=len(edges), coordinate_kind=coordinate,
        ),
    )


def meridional_scene(section, design, numerics, xyz_sections=None):
    """Project the actual periodic mesh stations through the saved span law."""
    from turbodash.meshing.kernel.geometry.blade_row import meridional_grid

    if xyz_sections is not None:
        ids = np.unique(section["boundaries"]["periodic_left"])
        ids = ids[np.argsort(-section["xy"][ids, 1])]
        p = xyz_sections[:, ids]
        rz = np.stack((np.linalg.norm(p[..., :2], axis=-1), p[..., 2]), axis=-1)
        data = dict(rz=rz, span_layers=len(p)-1, streamwise_stations=len(ids),
                    basis="Saved physical spanwise mesh stations", coordinate_basis="annular_meridional")
    else:
        data = meridional_grid(design, numerics, section)
        if numerics.get("endwall_inflation") is not None:
            data["rz"] = np.asarray(data["rz"])[[0, -1]]
            data["span_layers"] = None
            data["basis"] = "Endwall outlines; physical layer mapping pending"
    rz = np.asarray(data["rz"])
    rows = rz[..., ::-1]
    streamwise = np.stack((rows[:, :-1], rows[:, 1:]), axis=-2).reshape(-1, 2)
    spanwise = np.stack((rows[:-1], rows[1:]), axis=-2).reshape(-1, 2)
    curves = [_curve(
        np.vstack((streamwise, spanwise)), name="Projected mesh edges", segments=True, hairline=True,
    )]
    for row, name, color in ((rows[0], "Hub", "#176b89"), (rows[-1], "Shroud", "#d16b27")):
        curves.append(_curve(row, name=name, color=color, width=1.8))
    mapping = design.meridional_channel
    stations = np.linspace(0, 1, 90)
    envelope = np.vstack((
        mapping.meridional_points(stations, 0),
        mapping.meridional_points(stations, 1)[::-1],
    ))[:, ::-1]
    # Grey fill represents the actual hub/disk metal, not the fluid passage.
    # Its accepted Python profile is cached with this saved reference artifact.
    from turbodash.geometry.impeller.disk import build_disk

    try:
        disk = build_disk(
            design.geometry, stream_samples=41, angular_samples=16,
            nose_samples=81, include_root_stations=False, validate_geometry=False,
        )
        patches = [_patch(1000 * np.asarray(disk.profile_zr), "Hub and disk metal")]
    except (ValueError, TypeError, KeyError, IndexError, OverflowError):
        patches = []
    curves.append(_curve(
        np.vstack((envelope, envelope[:1])), name="Blade meridional envelope",
        color="#171c1f", width=1.3,
    ))
    for name, blade_station in (("inlet", 0.0), ("outlet", 1.0)):
        cap, walls = [], []
        for span in np.linspace(0, 1, 17):
            _, target = design.section(float(span))
            q = target[name][0]
            station = float(mapping.parameter_from_prime(-q[1] / mapping.reference_radius, float(span)))
            cap.append(mapping.meridional_points(station, float(span)))
            if span in (0, 1):
                walls.append(mapping.meridional_points(np.linspace(blade_station, station, 25), float(span)))
        outline = np.vstack((walls[0], np.asarray(cap)[1:], walls[1][-2::-1]))[:, ::-1]
        curves.append(_curve(outline, name=name.title() + " flow domain", color="#72858e", width=1.2, dash=True))
    interfaces = mapping.domain_interfaces() if hasattr(mapping, "domain_interfaces") else []
    for interface, color in zip(interfaces, ("#6c7d88", "#937448", "#4f846c")):
        curves.append(_curve(interface["points"], name=interface["name"], color=color, width=1.8))
    return dict(
        kind="mesh", empty=False, curves=curves, patches=patches,
        coordinate="meridional", fingerprint=design.geometry.fingerprint,
        xLabel="Axial position [mm]", yLabel="Radius [mm]", equalScale=True,
        showLegend=False, meta={
            **{key: data.get(key) for key in ("basis", "coordinate_basis", "span_layers", "streamwise_stations")},
            "domain_interfaces": interfaces,
        },
    )


@lru_cache(maxsize=2)
def _saved_data(directory, signature):
    from turbodash.geometry.impeller.meshing import load_section

    section, design = load_section(directory)
    configuration = json.loads((Path(directory) / "mesh_configuration.json").read_text(encoding="utf-8"))
    try:
        path = Path(directory) / "spanwise_grid.npz"
        xyz = None
        if path.is_file():
            with np.load(path, allow_pickle=False) as saved:
                xyz = saved["xyz"]
        meridional = meridional_scene(section, design, configuration["mesh"]["numerics"], xyz)
    except Exception as error:
        # A failed volume/channel projection must not hide the usable 2D mesh.
        meridional = {**empty_scene(), "error": f"Meridional projection unavailable: {error}"}
    return section, design, meridional, {}


def saved_scenes(directory, coordinate="m_prime_normalized"):
    """Read existing artifacts only; no Gmsh or volume generation is required."""
    directory = Path(directory).resolve()
    files = ("reference_mesh.npz", "reference_definition.json", "mesh_configuration.json")
    signature = tuple((directory / name).stat().st_mtime_ns for name in files)
    span_grid = directory / "spanwise_grid.npz"
    signature += (span_grid.stat().st_mtime_ns if span_grid.exists() else None,)
    section, design, meridional, profiles = _saved_data(str(directory), signature)
    coordinate = coordinate if coordinate in COORDINATES else "m_prime_normalized"
    if coordinate not in profiles:
        profiles[coordinate] = profile_scene(section, design, coordinate)
    channel = deepcopy(meridional)
    channel["data_revision"] = str(signature[-1] or 0)
    return deepcopy(profiles[coordinate]), channel
