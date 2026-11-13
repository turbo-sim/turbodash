"""Pure Python metal-angle controls and preview transport.

Raw angle previews evaluate only scalar laws. The main app remains the sole
writer of accepted blade and disk geometry after an editing gesture finishes.
"""

from copy import deepcopy

import numpy as np
from flask import jsonify, request

from turbodash.geometry.impeller import normalize_config
from turbodash.geometry.impeller.angles import (
    control_points,
    elevate_cubic_camber,
    family_of,
    metal_angle,
    normalize_camber,
    resolved_camber,
    sampling_grid,
)

_ANGLE_LIMIT = 90 - 1e-6


def _section(config, name):
    if name not in ("hub", "shroud"):
        raise ValueError("Select a hub or shroud metal-angle section.")
    return config["sections"][0 if name == "hub" else -1]


def descriptors(config):
    """Return handles in normalized conformal fraction and angle degrees."""
    result = {}
    for name in ("hub", "shroud"):
        parameters = normalize_camber(_section(config, name)["camberline"])
        values = resolved_camber(parameters)
        family = family_of(parameters)
        points = np.asarray(control_points(parameters), dtype=float).reshape(-1, 2)
        if family == "turning":
            location = values["turning_location"]
            beta = float(np.rad2deg(metal_angle(location, parameters)))
            positions = [
                [0.0, values["inlet_metal_angle_deg"]],
                [location, beta],
                [1.0, values["outlet_metal_angle_deg"]],
            ]
            kinds = ["endpoint", "turning", "endpoint"]
        else:
            positions = points.tolist()
            kinds = ["endpoint"] + ["point"] * (len(points) - 2) + ["endpoint"]
        handles = []
        last = len(positions) - 1
        for index, (position, kind) in enumerate(zip(positions, kinds)):
            alternate_path = alternate_label = alternate_mode = None
            alternate_direction = None
            alternate_kind = "axis"
            pivot = None
            if kind == "endpoint":
                mode = "endpoint"
                end = "inlet" if index == 0 else "outlet"
                path = f"sections.{0 if name == 'hub' else -1}.camberline.{end}_metal_angle_deg"
                label, value = f"{name.title()} {end} metal angle", position[1]
                direction = [0.0, 1.0]
            elif kind == "turning":
                mode = "location"
                path = (
                    f"sections.{0 if name == 'hub' else -1}.camberline.turning_location"
                )
                label, value = (
                    f"{name.title()} half-turning location",
                    values["turning_location"],
                )
                direction = [1.0, 0.0]
                alternate_path = path.replace(
                    "turning_location", "turning_concentration"
                )
                alternate_label = f"{name.title()} turning concentration"
                alternate_mode = "concentration"
                alternate_direction = [0.0, 1.0]
            else:
                mode = "ordinate"
                path = f"sections.{0 if name == 'hub' else -1}.camberline.control_{index}_angle_deg"
                label, value = (
                    f"{name.title()} interior control point {index} angle",
                    position[1],
                )
                direction = [0.0, 1.0]
                alternate_path = path.replace("_angle_deg", "_location")
                alternate_label = (
                    f"{name.title()} interior control point {index} location"
                )
                alternate_mode = "location"
                alternate_direction = [1.0, 0.0]
            gestures = {
                "left": dict(
                    direction=direction, kind="axis", mode=mode, path=path, label=label
                )
            }
            if alternate_path:
                gestures["right"] = dict(
                    direction=alternate_direction,
                    kind=alternate_kind,
                    mode=alternate_mode,
                    path=alternate_path,
                    label=alternate_label,
                    pivot=pivot,
                )
            handles.append(
                dict(
                    index=index,
                    kind=kind,
                    position=position,
                    label=label,
                    value=float(value),
                    path=path,
                    direction=direction,
                    alternate_path=alternate_path,
                    alternate_label=alternate_label,
                    alternate_mode=alternate_mode,
                    gestures=gestures,
                    concentration=(
                        float(values["turning_concentration"])
                        if kind == "turning"
                        else None
                    ),
                )
            )
        result[name] = dict(
            family=family,
            handles=handles,
            control_points=points.tolist(),
            parameters=values,
        )
    return result


def edit(
    config,
    section,
    index,
    position,
    *,
    mode="point",
    vertical_delta=None,
    parameter_delta=None,
):
    """Map one physical plot gesture to the authoritative scalar parameters."""
    candidate = normalize_config(config)
    selected = _section(candidate, section)
    parameters = selected["camberline"]
    values = resolved_camber(parameters)
    family = family_of(parameters)
    if isinstance(index, bool) or not isinstance(index, int):
        raise ValueError("Select a metal-angle control point.")
    position = np.asarray(position, dtype=float)
    if position.shape != (2,) or not np.isfinite(position).all():
        raise ValueError(
            "An angle handle needs finite [conformal fraction, angle degrees]."
        )
    last = {"turning": 2, "quartic_bezier": 4}[family]
    if index < 0 or index > last:
        raise ValueError("Select a metal-angle control point in the current family.")
    if index in (0, last):
        end = "inlet" if index == 0 else "outlet"
        parameters[f"{end}_metal_angle_deg"] = float(
            np.clip(position[1], -_ANGLE_LIMIT, _ANGLE_LIMIT)
        )
    elif family == "turning":
        if mode == "concentration":
            if parameter_delta is not None:
                change = float(parameter_delta)
                if not np.isfinite(change):
                    raise ValueError("The concentration step must be finite.")
                concentration = values["turning_concentration"] + change
            else:
                delta = float(vertical_delta or 0.0)
                if not np.isfinite(delta):
                    raise ValueError("The concentration drag must be finite.")
                concentration = values["turning_concentration"] * np.exp(
                    np.clip(delta / 80.0, -30, 30)
                )
            parameters["turning_concentration"] = float(max(1.0, concentration))
        else:
            parameters["turning_location"] = float(np.clip(position[0], 1e-6, 1 - 1e-6))
    else:
        if mode in ("location", "alternate"):
            parameters[f"control_{index}_location"] = float(position[0])
        else:
            parameters[f"control_{index}_angle_deg"] = float(position[1])
    return normalize_config(candidate)


def select_family(config, family, section="hub", *, reference_section="hub"):
    """Select one section or share a family without linking numerical values."""
    if family not in ("turning", "quartic_bezier"):
        raise ValueError("Choose turning or quartic_bezier.")
    candidate = deepcopy(config)
    if section == "all":
        reference = _section(candidate, reference_section)["camberline"]
        interpolation = reference.get("interpolation", "angle")
        for control in candidate["sections"]:
            if (
                family == "quartic_bezier"
                and family_of(control["camberline"]) == "cubic_bezier"
            ):
                control["camberline"] = elevate_cubic_camber(control["camberline"])
            else:
                control["camberline"]["family"] = family
            if family == "turning":
                control["camberline"]["interpolation"] = interpolation
    else:
        selected = _section(candidate, section)
        if (
            family == "quartic_bezier"
            and family_of(selected["camberline"]) == "cubic_bezier"
        ):
            selected["camberline"] = elevate_cubic_camber(selected["camberline"])
        else:
            selected["camberline"]["family"] = family
    return normalize_config(candidate)


def _preview_controls(config):
    from . import controls

    values, limits = {}, {}
    for path in controls.FIELD_PATHS:
        if ".camberline." not in path:
            continue
        value = controls.to_display(path, controls.get_value(config, path))
        values[path] = value
        spec = controls.FIELD_SPECS[path]
        limits[path] = {
            "min": min(spec["min"], value),
            "max": controls.slider_maximum(config, path, value),
        }
    return values, limits


def preview(config):
    values, limits = _preview_controls(config)
    curves = {}
    for name in ("hub", "shroud"):
        parameters = _section(config, name)["camberline"]
        u = sampling_grid(parameters, 401)
        curves[name] = np.column_stack(
            (u, np.rad2deg(metal_angle(u, parameters)))
        ).tolist()
    return dict(
        config=config,
        sections=descriptors(config),
        curves=curves,
        control_values=values,
        control_limits=limits,
    )


def register(app):
    prefix = app.config.routes_pathname_prefix.rstrip("/")

    @app.server.route(prefix + "/_impeller_angles/parameter", methods=["POST"])
    def metal_angle_parameter_preview():
        try:
            payload = request.get_json()
            source = payload["config"]
            candidate = edit(
                source,
                payload.get("section"),
                payload.get("index"),
                payload.get("position"),
                mode=payload.get("mode", "point"),
                vertical_delta=payload.get("vertical_delta"),
                parameter_delta=payload.get("parameter_delta"),
            )
            packet = preview(candidate)
            packet["source_control_values"], packet["source_control_limits"] = (
                _preview_controls(source)
            )
            response = jsonify(packet)
            response.headers["Cache-Control"] = "no-store"
            return response
        except (ValueError, TypeError, KeyError, IndexError, OverflowError) as error:
            return jsonify(error=str(error)), 400

    @app.server.route(prefix + "/_impeller_angles/family", methods=["POST"])
    def metal_angle_family_selection():
        try:
            payload = request.get_json()
            response = jsonify(
                config=select_family(
                    payload["config"],
                    payload["family"],
                    payload.get("section", "hub"),
                    reference_section=payload.get("reference_section", "hub"),
                )
            )
            response.headers["Cache-Control"] = "no-store"
            return response
        except (ValueError, TypeError, KeyError, IndexError, OverflowError) as error:
            return jsonify(error=str(error)), 400
