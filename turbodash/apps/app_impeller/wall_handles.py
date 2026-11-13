"""Engineering parameter mappings for the impeller's meridional handles."""

from copy import deepcopy
from numbers import Integral, Real

import numpy as np

from turbodash.geometry.impeller import (
    MeanlineDimensions,
    MeridionalChannel,
    WallShape,
    normalize_config,
)
from turbodash.geometry.impeller.nose import nose_profile, nose_tip_radius_from_handle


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
    return {
        "ellipse": 1.0,
        "cubic_bezier": 1.0,
        "quintic_bezier": 0.5,
        "smooth_bezier": 5 / 12,
    }[_family(config)]


def _control_points(wall, family):
    if family == "ellipse":
        return np.array([wall.start, wall.end])
    return wall.as_nurbs()["control_points"]


def _editable_indices(config):
    return {
        "ellipse": (0, 1),
        "cubic_bezier": (0, 1, 2, 3),
        "quintic_bezier": (0, 1, 4, 5),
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


def _nose_scene(config, context, *, samples=81):
    """Generate the editable nose scene with the shared Python polynomial."""
    start = np.asarray(context["hub_start"], dtype=float) / 1000
    tangent = np.asarray(context["hub_tangent"], dtype=float)
    curvature = float(context["hub_curvature"])
    length = config["disk"]["nose_length_m"]
    curve, points, metadata = nose_profile(
        start,
        tangent,
        curvature,
        length,
        config["disk"].get("nose_tip_radius_m"),
        samples,
    )
    common = {
        "hub_start": (1000 * start).tolist(),
        "hub_tangent": tangent.tolist(),
        "hub_curvature": curvature,
        "nose_tip_radius_m": metadata["nose_tip_radius_m"],
        "hub_continuation_points": context.get("hub_continuation_points", []),
    }
    tip = np.array([start[0] - length, 0.0])
    length_handle = {
        "index": 0,
        "kind": "nose",
        "name": "nose",
        "path": "disk.nose_length_m",
        "label": "Nose axial length",
        "position": (1000 * tip).tolist(),
        "direction": [-1.0, 0.0],
        "displacement_per_value": [-1.0, 0.0],
        "value": 1000 * length,
        "unit": "mm",
        "min": 0.0,
        **common,
    }
    handles = [length_handle]
    if points is not None:
        radius = metadata["nose_tip_radius_m"]
        distance = points[1, 1]
        # ds/drho for the first coefficient: the inverse remains in Python.
        derivative = distance / (2 * radius)
        handles.append(
            {
                "index": 1,
                "kind": "nose_radius",
                "name": "nose",
                "path": "disk.nose_tip_radius_m",
                "label": "Nose tip radius",
                "position": (1000 * points[1]).tolist(),
                "direction": [0.0, 1.0],
                "displacement_per_value": [0.0, float(derivative)],
                "value": 1000 * radius,
                "unit": "mm",
                "min": 0.0,
                **common,
            }
        )
    for handle in handles:
        handle["gestures"] = {
            "left": {
                "direction": handle["direction"],
                "kind": "axis",
                "mode": "reach",
                "path": handle["path"],
                "label": handle["label"],
            }
        }
    return {
        "nose_handle": length_handle,
        "nose_handles": handles,
        "nose_control_points": [] if points is None else (1000 * points).tolist(),
        "curve": (1000 * curve).tolist(),
        "continuation": common["hub_continuation_points"] if length > 0 else [],
    }


def nose_scene(config, disk):
    """Return physical controls and all derived coefficients of the actual cap."""
    if disk.metadata["bore_radius_m"] != 0:
        return {"nose_handle": None, "nose_handles": [], "nose_control_points": []}
    metadata = disk.metadata
    context = {
        "hub_start": (1000 * np.asarray(metadata["nose_join_point_zr_m"])).tolist(),
        "hub_tangent": metadata["nose_join_tangent"],
        "hub_curvature": metadata["nose_join_curvature_per_m"],
        "hub_continuation_points": (
            (1000 * np.asarray(metadata.get("hub_continuation_profile_zr_m"))).tolist()
            if metadata.get("hub_continuation_profile_zr_m") is not None
            else []
        ),
    }
    resolved = deepcopy(config)
    resolved["disk"]["nose_length_m"] = metadata["nose_length_m"]
    resolved["disk"]["nose_tip_radius_m"] = metadata["nose_tip_radius_m"]
    return _nose_scene(resolved, context)


def nose_descriptor(config, disk):
    """Return the axial handle, including exact accepted hub join context."""
    return nose_scene(config, disk)["nose_handle"]


def edit_nose(config, position, *, index=0, context=None, parameter_delta=None):
    """Map a physical nose edit without rebuilding the blade or revolved disk.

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
    candidate = deepcopy(config)
    if candidate["disk"].get("nose_tip_radius_m") is None:
        # Freeze the accepted physical roundness before either nose parameter
        # changes. Reading a design alone must retain its legacy omission.
        candidate["disk"]["nose_tip_radius_m"] = float(context["nose_tip_radius_m"])
    if index == 0:
        length = (start[0] - position[0]) / 1000
        if length < 0:
            raise ValueError("Nose axial length must be nonnegative.")
        candidate["disk"]["nose_length_m"] = float(length)
    else:
        length = candidate["disk"]["nose_length_m"]
        if parameter_delta is None:
            radius = nose_tip_radius_from_handle(start / 1000, length, position / 1000)
        else:
            if (
                isinstance(parameter_delta, bool)
                or not isinstance(parameter_delta, Real)
                or not np.isfinite(parameter_delta)
            ):
                raise ValueError("A nose radius step must be a finite distance in mm.")
            radius = candidate["disk"]["nose_tip_radius_m"] + parameter_delta / 1000
            if not np.isfinite(radius) or radius <= 0:
                raise ValueError("Nose tip radius must be positive.")
        candidate["disk"]["nose_tip_radius_m"] = float(radius)
    return candidate


def nose_preview(
    config, position, *, index=0, context=None, parameter_delta=None, samples=81
):
    """Sample the authoritative Python nose polynomial using accepted context."""
    if context is None:
        from .model import validate_config

        geometry = validate_config(config)
        config = geometry.config
        context = nose_descriptor(config, geometry._app_disk)
    candidate = edit_nose(
        config, position, index=index, context=context, parameter_delta=parameter_delta
    )
    scene = _nose_scene(candidate, context, samples=samples)
    return candidate, scene, scene["curve"]


def _backface_scene(config, context, *, samples=81):
    """Build a backface-only scene from the accepted front-boundary snapshot."""
    from turbodash.geometry.impeller.backface import backface_scene as profile_scene

    scene = profile_scene(config.get("disk", {}), context, samples=samples)
    anchor = scene["backface_reference_z_m"]
    rim = scene["back_thickness_m"]
    center = scene["backface_center_depth_m"]
    transition = scene["backface_transition_radius_m"]
    outer = context["outer_radius_m"]
    bore = context["bore_radius_m"]
    definitions = (
        (
            "back_thickness_m",
            "Disk rim thickness",
            [anchor + rim, 0.5 * (outer + transition)],
            [1.0, 0.0],
            rim,
        ),
        (
            "backface_center_depth_m",
            "Central backface depth",
            [anchor + center, bore],
            [1.0, 0.0],
            center,
        ),
        (
            "backface_transition_radius_m",
            "Backface transition radius",
            [anchor + rim, transition],
            [0.0, 1.0],
            transition,
        ),
    )
    handles = []
    for index, (field, label, position, direction, value) in enumerate(definitions):
        path = "disk." + field
        handles.append(
            dict(
                index=index,
                kind="backface",
                name="backface",
                path=path,
                label=label,
                position=(1000 * np.asarray(position)).tolist(),
                direction=direction,
                displacement_per_value=direction,
                value=1000 * value,
                unit="mm",
                panel="row",
                gestures={
                    "left": dict(
                        direction=direction,
                        kind="axis",
                        mode="reach",
                        path=path,
                        label=label,
                    )
                },
            )
        )
    return {
        "backface_context": deepcopy(context),
        "backface_handles": handles,
        "backface_control_points": (
            1000 * np.asarray(scene["backface_control_points_zr_m"])
        ).tolist(),
        "curve": (1000 * np.asarray(scene["backface_profile_zr_m"])).tolist(),
        "profile": (1000 * np.asarray(scene["profile_zr_m"])).tolist(),
    }


def backface_scene(config, disk):
    """Expose the physical backface inputs on the accepted disk boundary."""
    return _backface_scene(config, disk.metadata["backface_context"])


def backface_preview(config, position, *, index, context, samples=81):
    """Update one physical backface input without rebuilding blade or disk."""
    if (
        isinstance(index, bool)
        or not isinstance(index, Integral)
        or index not in (0, 1, 2)
    ):
        raise ValueError("Select a rim, central-depth, or transition-radius handle.")
    position = np.asarray(position, dtype=float)
    if position.shape != (2,) or not np.isfinite(position).all():
        raise ValueError(
            "A backface handle needs finite [axial position, radius] coordinates."
        )
    if not isinstance(context, dict):
        raise ValueError("Wait for the accepted disk before editing its backface.")
    source = promote_config(config)
    from turbodash.geometry.impeller.backface import backface_scene as profile_scene

    resolved = profile_scene(source.get("disk", {}), context, samples=samples)
    candidate = deepcopy(source)
    settings = candidate.setdefault("disk", {})
    for field in (
        "back_thickness_m",
        "backface_center_depth_m",
        "backface_transition_radius_m",
    ):
        settings[field] = resolved[field]
    if index == 2:
        settings["backface_transition_radius_m"] = float(position[1] / 1000)
    else:
        field = "back_thickness_m" if index == 0 else "backface_center_depth_m"
        settings[field] = float(position[0] / 1000 - resolved["backface_reference_z_m"])
    return candidate, _backface_scene(candidate, context, samples=samples)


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
            direction = handle["direction"]
            handle["gestures"] = {
                "left": {
                    "direction": direction,
                    "kind": "axis",
                    "mode": "reach",
                    "path": handle["path"],
                    "label": handle["label"],
                }
            }
            if handle["kind"] == "tangent":
                handle["gestures"]["right"] = {
                    "direction": [-direction[1], direction[0]],
                    "kind": "angle",
                    "mode": "angle",
                    "path": handle["angle_path"],
                    "label": f"{name.title()} {handle['end']} tangent angle",
                }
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
    parameter_delta=None,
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
            or index not in (0, 1)
            or mode != "reach"
        ):
            raise ValueError("Select an axial nose length or tip radius handle.")
        return edit_nose(
            config,
            position,
            index=index,
            context=nose_handle,
            parameter_delta=parameter_delta,
        )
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
        end = "inlet" if index == tangent_indices[0] else "outlet"
        if angle_deg is None:
            pivot = 1000 * (wall.start if end == "inlet" else wall.end)
            vector = (position - pivot) * (1 if end == "inlet" else -1)
            reference = float(_tangent_angle(config, name, end))
            if np.linalg.norm(vector) > 1e-12:
                measured = float(np.rad2deg(np.arctan2(vector[1], vector[0])))
                angle_deg = reference + (measured - reference + 180) % 360 - 180
            else:
                angle_deg = reference
        if (
            isinstance(angle_deg, bool)
            or not isinstance(angle_deg, Real)
            or not np.isfinite(angle_deg)
        ):
            raise ValueError("A tangent angle must be a finite number of degrees.")
        candidate = deepcopy(config)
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
