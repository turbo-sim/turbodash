"""Backend parameter handles and curve-only previews for blade thickness."""

from copy import deepcopy
import math
import numpy as np
from flask import jsonify, request
from turbodash.geometry.impeller import normalize_config
from turbodash.geometry.impeller.geometry import (
    section_thickness_context,
    thickness_context,
)
from turbodash.geometry.blade_parametrization.thickness_models import (
    family_of,
    full_thickness,
    resolved_thickness,
    thickness_curve,
)
from .thickness_controls import section_control


def _physical(config, section, geometry=None):
    control = section_control(config, section)
    parameters = control["thickness"]
    context = (
        section_thickness_context(config, section)
        if geometry is None
        else thickness_context(geometry.mapping.section(control["v"]), control)
    )
    return parameters, resolved_thickness(parameters, **context), context


def _put(parameters, field, value, context):
    if field.endswith("_m") and parameters.get("specification") == "normalized":
        parameters[field[:-2] + "_ratio"] = float(value) / context["length_m"]
    else:
        parameters[field] = float(value)


def descriptors(config, geometry=None):
    result = {}
    for section, index in (("hub", 0), ("shroud", -1)):
        parameters, values, context = _physical(config, section, geometry=geometry)
        family = family_of(parameters)
        prefix = f"sections.{index}.thickness."
        location = values["maximum_thickness_location"]
        maximum = 1000 * float(full_thickness(location, parameters, **context))
        handles = []

        def add(
            kind,
            position,
            field,
            label,
            *,
            alternate=None,
            direction=None,
            parameter=None,
        ):
            alternate_label = None
            if alternate == "maximum_thickness_location":
                alternate_label = section.title() + " maximum thickness location"
            elif alternate == "trailing_edge_wedge_angle_deg":
                alternate_label = section.title() + " trailing edge wedge angle"
            gestures = {
                "left": dict(
                    direction=direction,
                    kind="axis",
                    mode="point",
                    path=prefix + field,
                    label=label,
                )
            }
            if alternate:
                gestures["right"] = dict(
                    direction=[1, 0] if kind == "peak" else [0, 1],
                    kind="axis" if kind == "peak" else "angle",
                    mode="location" if kind == "peak" else "angle",
                    path=prefix + alternate,
                    label=alternate_label,
                )
            handles.append(
                dict(
                    index=len(handles),
                    kind=kind,
                    position=list(map(float, position)),
                    path=prefix + field,
                    alternate_path=prefix + alternate if alternate else None,
                    alternate_label=alternate_label,
                    gestures=gestures,
                    alternate_mode=(
                        ("location" if kind == "peak" else "angle")
                        if alternate
                        else None
                    ),
                    label=label,
                    direction=direction,
                    parameter=parameter or field,
                )
            )

        add(
            "peak",
            [location, maximum],
            "maximum_thickness_m",
            section.title() + " maximum thickness",
            alternate="maximum_thickness_location",
            direction=[0, 1],
        )
        if family in ("naca", "impeller"):
            x = min(0.08, 0.25 * location)
            y = 1000 * float(full_thickness(x, parameters, **context))
            add(
                "radius",
                [x, y],
                "leading_edge_radius_m",
                section.title() + " leading edge radius",
                direction=[0, 1],
            )
            rounded = (
                family == "naca"
                and parameters.get("trailing_edge_shape", "cut_off") == "rounded"
            )
            add(
                "trailing",
                [1.0, 1000 * values["trailing_edge_thickness_m"]],
                "trailing_edge_thickness_m",
                section.title()
                + (
                    " trailing edge cap-connection thickness"
                    if rounded
                    else " trailing edge normal thickness"
                ),
                alternate="trailing_edge_wedge_angle_deg" if family == "naca" else None,
                direction=[0, 1],
            )
        else:
            leading_fraction, trailing_fraction = (
                values["leading_edge_fraction"],
                values["trailing_edge_fraction"],
            )
            # The shoulder inputs are unrounded endpoint scales. Their
            # handles belong on the evaluated curve, away from the prescribed
            # maximum where changing an endpoint scale has zero sensitivity.
            leading_station = min(leading_fraction, 0.5 * location)
            trailing_station = max(1 - trailing_fraction, 0.5 * (1 + location))
            add(
                "shoulder",
                [
                    leading_station,
                    1000
                    * float(full_thickness(leading_station, parameters, **context)),
                ],
                "leading_edge_thickness_m",
                section.title() + " leading edge shoulder thickness",
                direction=[0, 1],
            )
            add(
                "shoulder",
                [
                    trailing_station,
                    1000
                    * float(full_thickness(trailing_station, parameters, **context)),
                ],
                "trailing_edge_thickness_m",
                section.title() + " trailing edge shoulder thickness",
                direction=[0, 1],
            )
            add(
                "fraction",
                [leading_fraction, 0],
                "leading_edge_fraction",
                section.title() + " leading edge rounding fraction",
                direction=[1, 0],
            )
            add(
                "fraction",
                [1 - trailing_fraction, 0],
                "trailing_edge_fraction",
                section.title() + " trailing edge rounding fraction",
                direction=[-1, 0],
            )
            for side, x in (
                ("leading", 0.5 * leading_fraction),
                ("trailing", 1 - 0.5 * trailing_fraction),
            ):
                y = 1000 * float(full_thickness(x, parameters, **context))
                add(
                    "rounding",
                    [x, y],
                    side + "_edge_rounding_exponent",
                    section.title() + " " + side + " edge roundness",
                    direction=[0, 1],
                )
            for side, x in (
                ("leading", 0.5 * location),
                ("trailing", 0.5 * (1 + location)),
            ):
                y = 1000 * float(full_thickness(x, parameters, **context))
                add(
                    "fullness",
                    [x, y],
                    side + "_edge_fullness",
                    section.title() + " " + side + " shoulder fullness",
                    direction=[0, 1],
                )
        result[section] = dict(
            family=family,
            handles=handles,
            control_points=[],
            parameters=values,
            context=context,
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
    candidate = normalize_config(config)
    parameters, values, context = _physical(candidate, section)
    handles = descriptors(candidate)[section]["handles"]
    if (
        isinstance(index, bool)
        or not isinstance(index, int)
        or not 0 <= index < len(handles)
    ):
        raise ValueError("Select a thickness parameter handle.")
    point = np.asarray(position, dtype=float)
    if point.shape != (2,) or not np.isfinite(point).all():
        raise ValueError(
            "A thickness handle requires finite location and thickness coordinates."
        )
    handle = handles[index]
    field = handle["parameter"]
    alternate = mode in ("angle", "location", "alternate")
    delta = point[1] - handle["position"][1]
    if not np.isfinite(delta):
        raise ValueError("Use a finite handle movement.")

    def set_curve_height():
        # Denton's body is affine in each dimensional thickness scale.
        # Invert the displayed ordinate, keeping every other input fixed.
        current = values[field]
        step = max(abs(current), 0.001)
        trial = deepcopy(parameters)
        _put(trial, field, current + step, context)
        ordinate = 1000 * float(full_thickness(handle["position"][0], trial, **context))
        sensitivity = (ordinate - handle["position"][1]) / step
        if sensitivity != 0:
            _put(parameters, field, current + delta / sensitivity, context)

    if handle["kind"] == "peak":
        if alternate:
            _put(
                parameters,
                "maximum_thickness_location",
                float(np.clip(point[0], 1e-7, 1 - 1e-7)),
                context,
            )
        else:
            if family_of(parameters) == "denton":
                set_curve_height()
            else:
                _put(parameters, "maximum_thickness_m", point[1] / 1000, context)
    elif handle["kind"] == "shoulder":
        set_curve_height()
    elif handle["kind"] == "trailing" and alternate and family_of(parameters) == "naca":
        parameters["trailing_edge_wedge_angle_deg"] = values[
            "trailing_edge_wedge_angle_deg"
        ] + (float(parameter_delta) if parameter_delta is not None else delta * 5)
    elif handle["kind"] == "radius":
        # Both laws are affine in sqrt(radius) at any nonzero forebody station.
        x = handle["position"][0]
        zero, one = deepcopy(parameters), deepcopy(parameters)
        _put(zero, field, 0.0, context)
        _put(one, field, 0.001, context)
        y0 = 1000 * float(full_thickness(x, zero, **context))
        y1 = 1000 * float(full_thickness(x, one, **context))
        coefficient = (point[1] - y0) / (y1 - y0) if y1 != y0 else 0.0
        _put(parameters, field, 0.001 * max(0.0, coefficient) ** 2, context)
    elif handle["kind"] == "fraction":
        value = point[0] if field.startswith("leading") else 1 - point[0]
        parameters[field] = float(np.clip(value, 1e-7, 1 - 1e-7))
    elif handle["kind"] == "rounding":
        # Invert the edge rounding multiplier at its half-fraction station.
        x = handle["position"][0]
        test = deepcopy(parameters)
        test[field] = 2.0
        reference = 1000 * float(full_thickness(x, test, **context))
        factor = reference / math.sqrt(0.75) if reference != 0 else 0
        ratio = point[1] / factor if factor != 0 else 0
        square = min(1 - 1e-12, max(1e-12, ratio * ratio))
        parameters[field] = math.log1p(-square) / math.log(0.5)
    elif handle["kind"] == "fullness":
        # Parameter handles expose the scalar directly through a stable gesture.
        scale = max(abs(1000 * values["maximum_thickness_m"]), 1.0)
        parameters[field] = values[field] + (
            float(parameter_delta) if parameter_delta is not None else delta / scale
        )
    else:
        _put(parameters, field, point[1] / 1000, context)
    return normalize_config(candidate)


def _preview_controls(config):
    from . import controls

    values, limits = {}, {}
    for path in controls.FIELD_PATHS:
        if ".thickness." not in path:
            continue
        value = controls.to_display(path, controls.get_value(config, path), config)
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
    for section in ("hub", "shroud"):
        parameters, _, context = _physical(config, section)
        curve = thickness_curve(parameters, 401, **context)
        curve[:, 1] *= 1000
        curves[section] = curve.tolist()
    return dict(
        config=config,
        sections=descriptors(config),
        curves=curves,
        control_values=values,
        control_limits=limits,
    )


def register(app):
    prefix = app.config.routes_pathname_prefix.rstrip("/")

    @app.server.route(prefix + "/_impeller_thickness/describe", methods=["POST"])
    def thickness_description():
        try:
            return jsonify(preview(normalize_config(request.get_json()["config"])))
        except (ValueError, TypeError, KeyError, IndexError, OverflowError) as error:
            return jsonify(error=str(error)), 400

    @app.server.route(prefix + "/_impeller_thickness/preview", methods=["POST"])
    @app.server.route(prefix + "/_impeller_thickness/edit", methods=["POST"])
    def thickness_parameter():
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
