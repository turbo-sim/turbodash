"""Pure Python section-local thickness selection and dimensional conversion."""

from copy import deepcopy
from flask import jsonify, request
from turbodash.geometry.impeller import normalize_config
from turbodash.geometry.impeller.geometry import section_thickness_context
from turbodash.geometry.blade_parametrization.thickness_models import (
    DEFAULT_LEADING_EDGE_RADIUS_M,
    family_of,
    resolved_thickness,
)

FAMILIES = ("naca", "denton")
LENGTH_FIELDS = (
    "maximum_thickness",
    "leading_edge_thickness",
    "trailing_edge_thickness",
    "leading_edge_radius",
)


def section_control(config, section):
    if section not in ("hub", "shroud"):
        raise ValueError("Select the hub or shroud section.")
    return config["sections"][0 if section == "hub" else -1]


def select_family(config, family, section="hub", *, reference_section="hub"):
    """Select a section or share a family, preserving each control's dimensions."""
    if family == "impeller":
        family = "naca"
    if family not in FAMILIES:
        raise ValueError("Choose Modified NACA or Modified Denton thickness.")
    source = normalize_config(config)
    if section == "all":
        section_control(source, reference_section)
        indices = list(range(len(source["sections"])))
        contexts = {
            index: section_thickness_context(source, index) for index in indices
        }
    else:
        section_control(source, section)
        indices = [0 if section == "hub" else len(source["sections"]) - 1]
        contexts = {indices[0]: section_thickness_context(source, section)}
    candidate = deepcopy(source)
    for index in indices:
        thickness = candidate["sections"][index]["thickness"]
        context = contexts[index]
        physical = resolved_thickness(thickness, **context)
        maximum = physical["maximum_thickness_m"]
        seeds = {
            "maximum_thickness_m": maximum,
            "leading_edge_thickness_m": 0.5 * maximum,
            "trailing_edge_thickness_m": physical["trailing_edge_thickness_m"],
            "maximum_thickness_location": physical["maximum_thickness_location"],
            "leading_edge_radius_m": physical["leading_edge_radius_m"],
        }
        for name, value in seeds.items():
            thickness.setdefault(name, value)
        if family == "naca":
            thickness.setdefault("trailing_edge_wedge_angle_deg", 0.0)
        if thickness.get("specification") == "normalized":
            for name in LENGTH_FIELDS:
                thickness.setdefault(
                    name + "_ratio", thickness[name + "_m"] / context["length_m"]
                )
        thickness["family"] = family
    return normalize_config(candidate)


def select_specification(config, specification, section="hub"):
    """Change active units without moving the current physical profile."""
    if specification not in ("dimensional", "normalized"):
        raise ValueError("Choose millimetres or normalized thickness.")
    candidate = normalize_config(config)
    thickness = section_control(candidate, section)["thickness"]
    if thickness.get("specification", "dimensional") == specification:
        return candidate
    context = section_thickness_context(candidate, section)
    physical = resolved_thickness(thickness, **context)
    for name in LENGTH_FIELDS:
        thickness[name + "_m"] = physical[name + "_m"]
        if specification == "normalized":
            thickness[name + "_ratio"] = physical[name + "_m"] / context["length_m"]
    thickness["specification"] = specification
    return normalize_config(candidate)


def select_trailing_edge_shape(config, shape, section="hub"):
    """Use one NACA trailing-edge finish while retaining section dimensions."""
    if shape not in ("cut_off", "rounded"):
        raise ValueError("Choose a cut-off or rounded trailing edge.")
    candidate = normalize_config(config)
    if any(family_of(item["thickness"]) != "naca" for item in candidate["sections"]):
        raise ValueError("Select Modified NACA to choose its trailing-edge shape.")
    for item in candidate["sections"]:
        item["thickness"]["trailing_edge_shape"] = shape
    return normalize_config(candidate)


def register(app):
    prefix = app.config.routes_pathname_prefix.rstrip("/")

    def handle(selection, key):
        try:
            payload = request.get_json()
            if key == "family" and payload[key] not in FAMILIES:
                raise ValueError("Choose Modified NACA or Modified Denton thickness.")
            response = jsonify(
                config=selection(
                    payload["config"],
                    payload[key],
                    "all" if key == "family" else payload.get("section", "hub"),
                    **(
                        {"reference_section": payload.get("reference_section", "hub")}
                        if key == "family"
                        else {}
                    ),
                )
            )
            response.headers["Cache-Control"] = "no-store"
            return response
        except (ValueError, TypeError, KeyError, IndexError, OverflowError) as error:
            return jsonify(error=str(error)), 400

    @app.server.route(prefix + "/_impeller_thickness/family", methods=["POST"])
    def thickness_family_selection():
        return handle(select_family, "family")

    @app.server.route(prefix + "/_impeller_thickness/specification", methods=["POST"])
    def thickness_specification_selection():
        return handle(select_specification, "specification")

    @app.server.route(prefix + "/_impeller_thickness/trailing_edge", methods=["POST"])
    def thickness_trailing_edge_selection():
        return handle(select_trailing_edge_shape, "trailing_edge_shape")
