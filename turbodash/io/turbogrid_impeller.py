"""TurboGrid profile-point imports from the authoritative impeller geometry."""

from io import StringIO
from numbers import Integral

import numpy as np
import yaml

from turbodash.geometry.impeller import build_impeller
from turbodash.geometry.impeller.geometry import chart_to_xyz
from turbodash.geometry.blade_parametrization.thickness_models import (
    trailing_edge_is_rounded,
)
from .turbogrid import _profile_curve, _zip_files


def _profile(section):
    """Walk the blade perimeter with its known leading and trailing edges."""
    points = section.plus
    trailing = len(points) - 1
    if not trailing_edge_is_rounded(section.parameters["thickness"]):
        # Evaluate the middle of the cut edge on the same curved surface.
        centre = chart_to_xyz(
            section.mapping, (section.plus_chart[-1] + section.minus_chart[-1]) / 2
        )
        points = np.vstack((points, centre))
        trailing += 1
    points = np.vstack((points, section.minus[::-1]))
    keep = [0]
    for index in range(1, len(points)):
        if np.linalg.norm(points[index] - points[keep[-1]]) > 1e-9:
            keep.append(index)
    if len(keep) > 1 and np.linalg.norm(points[keep[-1]] - points[0]) <= 1e-9:
        keep.pop()
    trailing = int(np.argmin(np.abs(np.asarray(keep) - trailing)))
    # Positive cyclic permutation takes the app's +Z rotation axis to +X.
    return dict(
        points=points[keep][:, [2, 0, 1]],
        leading_index=0,
        trailing_index=trailing,
        span_fraction=section.v,
        angle_in_deg=float(np.rad2deg(section.beta[0])),
        angle_out_deg=float(np.rad2deg(section.beta[-1])),
    )


def _endwall(geometry, span, extension_fraction):
    stations = np.linspace(0, 1, 201)
    points = geometry.channel.point(stations, span)
    tangents, _ = geometry.channel.derivatives(np.array([0.0, 1.0]), span)
    tangents /= np.linalg.norm(tangents, axis=1)[:, None]
    length = float(np.linalg.norm(np.diff(points, axis=0), axis=1).sum())
    extension = max(0.002, extension_fraction * length)
    offsets = np.linspace(extension, 0, 21)[:-1, None]
    points = np.vstack(
        (
            points[0] - offsets * tangents[0],
            points,
            points[-1] + offsets[::-1] * tangents[-1],
        )
    )
    stream = StringIO()
    np.savetxt(
        stream, 1000 * np.column_stack((points, np.zeros(len(points)))), fmt="%.12e"
    )
    return stream.getvalue(), extension


def build_impeller_turbogrid_files(
    config,
    *,
    span_sections=11,
    hub_shroud_offset_fraction=0.01,
    endwall_extension_fraction=0.1,
):
    """Return BladeGen.inf, curves and provenance for one repeating blade set.

    Accept a configuration or a completed ImpellerGeometry. Each profile is
    evaluated on its own stream surface, retaining twist, rake and splitters.
    Curves use millimetres with X as the rotation axis, matching turbine exports.
    """
    if (
        isinstance(span_sections, bool)
        or not isinstance(span_sections, Integral)
        or span_sections < 2
    ):
        raise ValueError("span_sections must be an integer of at least two.")
    if (
        not np.isfinite(hub_shroud_offset_fraction)
        or not 0 <= hub_shroud_offset_fraction < 0.08
    ):
        raise ValueError("hub_shroud_offset_fraction must be in [0, 0.08).")
    if not np.isfinite(endwall_extension_fraction) or endwall_extension_fraction < 0:
        raise ValueError("endwall_extension_fraction must be finite and nonnegative.")
    geometry = build_impeller(config) if isinstance(config, dict) else config
    spans = np.linspace(
        hub_shroud_offset_fraction, 1 - hub_shroud_offset_fraction, span_sections
    )
    families = {"blade": geometry}
    if geometry.splitter is not None:
        families["splitter"] = geometry.splitter
    profiles, trailing_edges = [], []
    for name, family in families.items():
        sections = [family.section(float(span)) for span in spans]
        profiles.append(
            f"## {name}\n"
            + _profile_curve([_profile(section) for section in sections], "rotor")
        )
        rounded = all(
            trailing_edge_is_rounded(section.parameters["thickness"])
            for section in sections
        )
        trailing_edges.append("EllipseEnd" if rounded else "CutOffEnd")
    hub, hub_extension = _endwall(geometry, 0.0, endwall_extension_fraction)
    shroud, shroud_extension = _endwall(geometry, 1.0, endwall_extension_fraction)
    settings = [
        "!======  CFX-BladeGen Export  ========",
        "Axis of Rotation: X",
        f"Number of Blade Sets: {geometry.blade_count}",
        f"Number of Blades Per Set: {len(families)}",
        "Blade Loft Direction: Spanwise",
        "Geometry Units: MM",
        "Coordinate System Orientation: Righthanded",
    ]
    for index, trailing in enumerate(trailing_edges):
        settings.extend(
            (f"Blade {index} LE: EllipseEnd", f"Blade {index} TE: {trailing}")
        )
    settings.extend(
        (
            "Hub Data File: hub.curve",
            "Shroud Data File: shroud.curve",
            "Profile Data File: profile.curve",
            "",
        )
    )
    return {
        "BladeGen.inf": "\n".join(settings),
        "profile.curve": "".join(profiles),
        "hub.curve": hub,
        "shroud.curve": shroud,
        "source_impeller.yaml": yaml.safe_dump(geometry.config, sort_keys=False),
        "metadata.yaml": yaml.safe_dump(
            dict(
                source_fingerprint=geometry.fingerprint,
                axis_of_rotation="X",
                geometry_units="MM",
                coordinate_transform="TurboGrid (X,Y,Z) = 1000 * impeller (z,x,y)",
                blade_sets=geometry.blade_count,
                blades_per_set=len(families),
                blade_names=list(families),
                span_fractions=spans.tolist(),
                endwall_extension_mm=dict(
                    hub=1000 * hub_extension, shroud=1000 * shroud_extension
                ),
            ),
            sort_keys=False,
        ),
        "README.txt": (
            "TurboDash impeller geometry for Ansys TurboGrid\n\n"
            "Extract the ZIP and use File > Load TurboGrid Init File to open BladeGen.inf.\n"
            "Use Cartesian coordinates in millimetres, rotation about +X, right handed.\n"
            "The app's (x,y,z) in metres becomes (z,x,y)*1000 in these files.\n"
            "Each blade set contains the main blade and its optional splitter at half pitch.\n"
            "The number of blade sets equals the main blade count.\n"
            f"Each blade has {span_sections} profiles, inset {100 * hub_shroud_offset_fraction:g}% from each endwall.\n"
            "Hub/shroud curves follow the complete design channel, with tangent extensions\n"
            f"of {100 * endwall_extension_fraction:g}% of each wall length, with a minimum of 2 mm at each end.\n"
            "Choose the machine type, inlet/outlet locations, tip clearance, topology and\n"
            "mesh resolution in TurboGrid before generating the mesh.\n"
            "source_impeller.yaml retains the source design and metadata.yaml records units and spacing.\n"
        ),
    }


def export_impeller_turbogrid_zip(config, **options):
    """Return a ZIP suitable for the app's geometry download."""
    return _zip_files(build_impeller_turbogrid_files(config, **options))
