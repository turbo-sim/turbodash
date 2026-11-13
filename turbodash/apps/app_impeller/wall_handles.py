"""Engineering parameter mappings for the impeller's meridional handles."""

from copy import deepcopy
from numbers import Integral, Real
from types import SimpleNamespace

import numpy as np

from turbodash.geometry.impeller import (
    MeanlineDimensions,
    MeridionalChannel,
    WallShape,
    normalize_config,
)


def _geometry(config):
    config = promote_config(config)
    channel = MeridionalChannel(
        MeanlineDimensions(**config["dimensions"]),
        WallShape(**config["hub"]),
        WallShape(**config["shroud"]),
        control_point_displacements=config["control_point_displacements"],
        family=config.get("meridional_family", "smooth_bezier"),
    )
    return config, channel


def _family(config):
    return config.get("meridional_family", "smooth_bezier")


def promote_config(config):
    """Resolve legacy projected reaches into explicit Cartesian handle lengths.

    Migration happens before editing so rotating a tangent never recalculates
    its length. Old negative projected reaches reverse the stored direction,
    retaining the same curve while expressing the distance as nonnegative.
    """
    config = normalize_config(config)
    dimensions = MeanlineDimensions(**config["dimensions"])
    coefficient = _handle_coefficient(config)
    for index, name in enumerate(("hub", "shroud")):
        chord = dimensions.outlet_points[index] - dimensions.inlet_points[index]
        for end in ("inlet", "outlet"):
            key = f"{end}_tangent_length_m"
            if config[name].get(key) is not None:
                continue
            angle = config[name][f"{end}_angle_deg"]
            if angle is None:
                angle = config["dimensions"][f"{end}_flow_angle_deg"]
            radians = np.deg2rad(angle)
            direction = np.array([np.cos(radians), np.sin(radians)])
            signed_length = (
                coefficient
                * config[name][f"{end}_tangent_fraction"]
                * float(np.dot(chord, direction))
            )
            config[name][key] = abs(signed_length)
            if signed_length < 0:
                config[name][f"{end}_angle_deg"] = float(angle + 180)
    return normalize_config(config)


def tangent_length_maximum(config, name=None, end=None):
    """Maximum physical handle distance in metres, independent of its angle."""
    return 4 * abs(config["dimensions"]["outlet_radius"])


def _handle_coefficient(config):
    return 1.0 if _family(config) in ("cubic_bezier", "ellipse") else 5 / 12


def _control_points(wall, family):
    if family == "ellipse":
        return np.array([wall.start, wall.end])
    return wall.as_nurbs()["control_points"]


def _editable_indices(config):
    return {
        "ellipse": (0, 1),
        "cubic_bezier": (0, 1, 2, 3),
        "smooth_bezier": (0, 1, 3, 5, 6),
    }[_family(config)]


def _radius_direction(config):
    angle = np.deg2rad(config["dimensions"]["inlet_flow_angle_deg"])
    return np.array([-0.5 * np.tan(angle), 1.0])


def _tangent_angle(config, name, end):
    angle = None if _family(config) == "ellipse" else config[name][f"{end}_angle_deg"]
    return config["dimensions"][f"{end}_flow_angle_deg"] if angle is None else angle


def _tangent_direction(config, name, end):
    angle = np.deg2rad(_tangent_angle(config, name, end))
    return np.array([np.cos(angle), np.sin(angle)])


def control_points(config, *, channel=None):
    """Return every actual spline coefficient in the physical z-r plane, in mm."""
    if channel is None:
        config, channel = _geometry(config)
    return {
        name: (1000 * _control_points(getattr(channel, name), _family(config))).tolist()
        for name in ("hub", "shroud")
    }


def nose_descriptor(config, disk):
    """Locate the nose length handle using the authoritative disk construction."""
    if disk.metadata["bore_radius_m"] != 0:
        return None
    length = float(disk.metadata["nose_length_m"])
    hub_start = np.asarray(disk.hub_profile_zr[0], dtype=float)
    tip = np.array([hub_start[0] - length, 0.0])
    _, channel = _geometry(config)
    tangent = channel.hub.derivative(0.0)
    norm = np.linalg.norm(tangent)
    tangent = tangent / norm if norm else _tangent_direction(config, "hub", "inlet")
    return {
        "index": 0,
        "kind": "nose",
        "name": "nose",
        "path": "disk.nose_length_m",
        "label": "Rounded nose length",
        "position": (1000 * tip).tolist(),
        "direction": [-1.0, 0.0],
        "displacement_per_value": [-1.0, 0.0],
        "value": 1000 * length,
        "unit": "mm",
        "min": 0.0,
        "hub_start": (1000 * hub_start).tolist(),
        "hub_tangent": tangent.tolist(),
    }


def edit_nose(config, position, *, context=None):
    """Map an axial nose edit without rebuilding the blade or revolved disk.

    The current accepted overlay supplies the exact blade-root hub extension.
    Legacy callers without an overlay resolve that context once on demand.
    """
    position = np.asarray(position, dtype=float)
    if position.shape != (2,) or not np.isfinite(position).all():
        raise ValueError("A handle position needs two finite coordinates [z, r] in mm.")
    config = promote_config(config)
    if context is None:
        from .model import validate_config

        geometry = validate_config(config)
        context = nose_descriptor(geometry.config, geometry._app_disk)
        config = geometry.config
    if context is None or config["disk"]["bore_radius_m"] != 0:
        raise ValueError(
            "A rounded nose requires a solid centre with zero bore radius."
        )
    start = np.asarray(context["hub_start"], dtype=float)
    if start.shape != (2,) or not np.isfinite(start).all():
        raise ValueError("A nose preview needs a finite hub start.")
    length = (start[0] - position[0]) / 1000
    if length < 0:
        raise ValueError("Rounded nose length must be nonnegative.")
    candidate = deepcopy(config)
    candidate["disk"]["nose_length_m"] = float(length)
    return candidate


def nose_preview(config, position, *, context=None, samples=81):
    """Sample the authoritative Python nose polynomial using accepted context."""
    if context is None:
        from .model import validate_config

        geometry = validate_config(config)
        config = geometry.config
        context = nose_descriptor(config, geometry._app_disk)
    candidate = edit_nose(config, position, context=context)
    start = np.asarray(context["hub_start"], dtype=float) / 1000
    tangent = np.asarray(context["hub_tangent"], dtype=float)
    length = candidate["disk"]["nose_length_m"]
    if length == 0:
        curve = np.array([[start[0], 0.0], start])
    else:
        from turbodash.geometry.impeller.disk import _rounded_nose

        mapper = SimpleNamespace(
            u_from_prime=lambda _: 0.0, derivative=lambda _: tangent
        )
        curve, _ = _rounded_nose(mapper, 0.0, start, length, samples)
    handle = deepcopy(context)
    handle.update(position=[1000 * start[0] - 1000 * length, 0.0], value=1000 * length)
    return candidate, handle, (1000 * curve).tolist()


def tangent_maximum(config, name, end):
    """Maximum proportion for a visible handle distance of two outlet diameters.

    The caller supplies a canonical configuration. Endpoint positions and the
    degree-elevated handle coefficient suffice, without evaluating either wall.
    """
    if name not in ("hub", "shroud") or end not in ("inlet", "outlet"):
        raise ValueError("Select a hub/shroud inlet or outlet tangent.")
    dimensions = MeanlineDimensions(**config["dimensions"])
    index = 0 if name == "hub" else 1
    chord = dimensions.outlet_points[index] - dimensions.inlet_points[index]
    projection = abs(float(np.dot(chord, _tangent_direction(config, name, end))))
    coefficient = _handle_coefficient(config) * projection
    diameter_limit = 4 * abs(dimensions.outlet_radius)
    if coefficient == 0 or diameter_limit == 0:
        # A zero projected reach has no physical travel to constrain. Keep the
        # public UI bound finite; drawing the degenerate wall remains allowed.
        return float(np.finfo(float).max)
    return min(diameter_limit / coefficient, float(np.finfo(float).max))


def validate_tangent_reaches(config):
    """Apply the requested two-diameter limit to physical handle distances."""
    if _family(config) == "ellipse":
        return
    config = promote_config(config)
    maximum = tangent_length_maximum(config)
    for name in ("hub", "shroud"):
        for end in ("inlet", "outlet"):
            value = config[name][f"{end}_tangent_length_m"]
            if not np.isfinite(value) or value < 0:
                raise ValueError(
                    f"{name}.{end}_tangent_length_m must be finite and nonnegative."
                )
            if value > maximum * (1 + 1e-12):
                raise ValueError(
                    f"{name.title()} {end} tangent handle must stay within twice the impeller outlet diameter."
                )


def descriptors(config, *, channel=None):
    """Describe the engineering handles belonging to the selected wall family."""
    config = promote_config(config)
    if channel is None:
        config, channel = _geometry(config)
    dimensions = config["dimensions"]
    family = _family(config)
    result = {}
    for name in ("hub", "shroud"):
        wall = getattr(channel, name)
        points = _control_points(wall, family) * 1000
        outlet_index = len(points) - 1
        tangent_indices = (1, outlet_index - 1) if family != "ellipse" else ()
        handles = []
        for index in _editable_indices(config):
            handle = {"index": index, "position": points[index].tolist()}
            if index == 0:
                direction = _radius_direction(config)
                parameter = f"inlet_{name}_radius"
                handle.update(
                    kind="radius",
                    path=f"dimensions.{parameter}",
                    label=f"Inlet {name} radius",
                    direction=(direction / np.linalg.norm(direction)).tolist(),
                    displacement_per_value=direction.tolist(),
                    value=1000 * dimensions[parameter],
                    unit="mm",
                )
            elif index in tangent_indices:
                end = "inlet" if index == tangent_indices[0] else "outlet"
                parameter = f"{end}_tangent_length_m"
                direction = _tangent_direction(config, name, end)
                coefficient = 1 if end == "inlet" else -1
                handle.update(
                    kind="tangent",
                    path=f"{name}.{parameter}",
                    label=f"{name.title()} {end} tangent length",
                    direction=direction.tolist(),
                    displacement_per_value=(coefficient * direction).tolist(),
                    value=1000 * config[name][parameter],
                    unit="mm",
                    min=0.0,
                    max=1000 * tangent_length_maximum(config, name, end),
                    end=end,
                    angle_deg=float(_tangent_angle(config, name, end)),
                    angle_path=f"{name}.{end}_angle_deg",
                    pivot=(
                        1000 * (wall.start if end == "inlet" else wall.end)
                    ).tolist(),
                )
            elif index != outlet_index:
                chord = wall.end - wall.start
                normal = np.array([-chord[1], chord[0]])
                norm = np.linalg.norm(normal)
                handle.update(
                    kind="bow",
                    path=f"{name}.bow",
                    label=f"{name.title()} interior bow",
                    position=(1000 * wall.point(0.5)).tolist(),
                    direction=(
                        normal / norm if norm else np.array([0.0, 1.0])
                    ).tolist(),
                    displacement_per_value=(1000 * normal).tolist(),
                    value=config[name]["bow"],
                    unit="",
                )
            elif name == "hub":
                handle.update(
                    kind="axial",
                    path="dimensions.hub_outlet_axial_position",
                    label="Hub outlet axial position",
                    direction=[1.0, 0.0],
                    displacement_per_value=[1.0, 0.0],
                    value=1000 * wall.end[0],
                    unit="mm",
                )
            else:
                angle = np.deg2rad(dimensions["outlet_flow_angle_deg"])
                direction = np.array([-np.sin(angle), np.cos(angle)])
                handle.update(
                    kind="width",
                    path="dimensions.outlet_width",
                    label="Outlet passage width",
                    direction=direction.tolist(),
                    displacement_per_value=direction.tolist(),
                    value=1000 * dimensions["outlet_width"],
                    unit="mm",
                )
            handles.append(handle)
        result[name] = handles
    return result


def edit(
    config,
    name,
    index,
    position,
    *,
    mode="reach",
    angle_deg=None,
    channel=None,
    nose_handle=None,
):
    """Project a handle's requested position onto its engineering constraint.

    Geometry and offsets regenerate from the same parameters as sidebar edits.
    Coupled inlet axial coordinates and dependent tangent coefficients therefore
    retain their existing definitions. No channel feasibility screening is run.
    """
    if mode not in ("reach", "angle"):
        raise ValueError("Select a tangent reach or angle edit.")
    if name == "nose":
        if (
            isinstance(index, bool)
            or not isinstance(index, Integral)
            or index != 0
            or mode != "reach"
        ):
            raise ValueError("Select the axial nose length handle.")
        return edit_nose(config, position, context=nose_handle)
    if name not in ("hub", "shroud"):
        raise ValueError("Select the hub or shroud wall.")
    if (
        isinstance(index, bool)
        or not isinstance(index, Integral)
        or index not in _editable_indices(config)
    ):
        raise ValueError(
            "Select an engineering handle belonging to the current parametrization."
        )
    position = np.asarray(position, dtype=float)
    if position.shape != (2,) or not np.isfinite(position).all():
        raise ValueError("A handle position needs two finite coordinates [z, r] in mm.")
    config = promote_config(config)
    if channel is None:
        config, channel = _geometry(config)
    wall = getattr(channel, name)
    family = _family(config)
    points = _control_points(wall, family)
    outlet_index = len(points) - 1
    tangent_indices = (1, outlet_index - 1) if family != "ellipse" else ()
    bow_index = 3 if family == "smooth_bezier" else None
    if mode == "angle":
        if index not in tangent_indices:
            raise ValueError(
                "Angular editing requires an inlet or outlet tangent handle."
            )
        if (
            isinstance(angle_deg, bool)
            or not isinstance(angle_deg, Real)
            or not np.isfinite(angle_deg)
        ):
            raise ValueError("A tangent angle must be a finite number of degrees.")
        candidate = deepcopy(config)
        end = "inlet" if index == tangent_indices[0] else "outlet"
        candidate[name][f"{end}_angle_deg"] = float(angle_deg)
        validate_tangent_reaches(candidate)
        return normalize_config(candidate)
    starting = 1000 * (wall.point(0.5) if index == bow_index else points[index])
    if np.array_equal(position, starting):
        return config
    candidate = deepcopy(config)
    if index == 0:
        direction = _radius_direction(config)
        radius_change = np.dot(position - starting, direction) / np.dot(
            direction, direction
        )
        candidate["dimensions"][f"inlet_{name}_radius"] += radius_change / 1000
    elif index in tangent_indices:
        end = "inlet" if index == tangent_indices[0] else "outlet"
        direction = _tangent_direction(config, name, end)
        sign = 1 if end == "inlet" else -1
        length_change = sign * np.dot(position - starting, direction) / 1000
        candidate[name][f"{end}_tangent_length_m"] += length_change
    elif index == bow_index:
        chord = wall.end - wall.start
        normal = 1000 * np.array([-chord[1], chord[0]])
        normal_squared = np.dot(normal, normal)
        if normal_squared == 0:
            return config
        candidate[name]["bow"] += np.dot(position - starting, normal) / normal_squared
    elif name == "hub":
        candidate["dimensions"]["axial_length"] += (position[0] - starting[0]) / 1000
    else:
        angle = np.deg2rad(config["dimensions"]["outlet_flow_angle_deg"])
        normal = np.array([-np.sin(angle), np.cos(angle)])
        width_change = np.dot(position - starting, normal) / 1000
        candidate["dimensions"]["outlet_width"] += width_change
        candidate["dimensions"]["axial_length"] += 0.5 * width_change * normal[0]
        candidate["dimensions"]["outlet_radius"] += 0.5 * width_change * normal[1]
    validate_tangent_reaches(candidate)
    return normalize_config(candidate)
