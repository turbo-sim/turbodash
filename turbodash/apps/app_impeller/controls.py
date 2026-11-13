"""Engineering controls for the impeller's existing SI configuration.

Slider ranges are exploration aids; typed inputs keep their full precision and
are validated by the geometry kernel. This module owns display conversion only.
"""

from __future__ import annotations

import json
import math

from dash import dcc, html

FIELD_SPECS = {}


def _field(
    path, label, group, low, high, step, *, unit="", scale=1.0, kind="float", help=""
):
    FIELD_SPECS[path] = dict(
        label=label,
        group=group,
        min=low,
        max=high,
        step=step,
        unit=unit,
        scale=scale,
        kind=kind,
        help=help,
    )


for wall, index in (("Hub", 0), ("Shroud", -1)):
    prefix = f"sections.{index}"
    _field(
        f"{prefix}.camberline.inlet_metal_angle_deg",
        "Inlet metal angle",
        f"{wall} angles",
        -80,
        20,
        0.25,
        unit="°",
    )
    _field(
        f"{prefix}.camberline.outlet_metal_angle_deg",
        "Outlet metal angle",
        f"{wall} angles",
        -80,
        20,
        0.25,
        unit="°",
    )
    _field(
        f"{prefix}.camberline.turning_location",
        "Half-turning location",
        f"{wall} angles",
        0.05,
        0.95,
        0.01,
        help="Location along the normalized conformal coordinate u.",
    )
    _field(
        f"{prefix}.camberline.turning_concentration",
        "Turning concentration",
        f"{wall} angles",
        1,
        5,
        0.05,
    )
    for name, label, low, high, step, unit, angle_family, help_text in (
        *[
            (
                f"control_{i}_location",
                f"Interior control point {i} location",
                0.01,
                0.99,
                0.01,
                "",
                "quartic_bezier",
                "Horizontal coordinate of this interior angle control point. Right-drag or Alt-left-drag changes this coordinate independently of its angle.",
            )
            for i in range(1, 4)
        ],
        *[
            (
                f"control_{i}_angle_deg",
                f"Interior control point {i} metal angle",
                -80,
                20,
                0.25,
                "deg",
                "quartic_bezier",
                "Vertical coordinate of this free interior Bezier control point. The curve need not pass through it; nonmonotonic angle distributions are allowed.",
            )
            for i in range(1, 4)
        ],
    ):
        _path = f"{prefix}.camberline.{name}"
        _field(
            _path, label, f"{wall} angles", low, high, step, unit=unit, help=help_text
        )
        FIELD_SPECS[_path]["angle_family"] = angle_family
    for _name in ("turning_location", "turning_concentration"):
        FIELD_SPECS[f"{prefix}.camberline.{_name}"]["angle_family"] = "turning"
    for name, label, low, high, step, unit, scale in (
        ("maximum_thickness_m", "Maximum thickness", 0.1, 15, 0.05, "mm", 1000),
        ("maximum_thickness_location", "Maximum location", 0.05, 0.95, 0.01, "", 1),
        ("leading_edge_radius_m", "Leading edge radius", 0.01, 5, 0.01, "mm", 1000),
        (
            "leading_edge_thickness_m",
            "Leading edge shoulder thickness",
            0.05,
            10,
            0.05,
            "mm",
            1000,
        ),
        (
            "trailing_edge_thickness_m",
            "Trailing edge shoulder thickness",
            0.05,
            10,
            0.05,
            "mm",
            1000,
        ),
        (
            "leading_edge_fraction",
            "Leading edge rounding fraction",
            0.01,
            0.3,
            0.005,
            "",
            1,
        ),
        (
            "trailing_edge_fraction",
            "Trailing edge rounding fraction",
            0.01,
            0.3,
            0.005,
            "",
            1,
        ),
        (
            "leading_edge_rounding_exponent",
            "Leading edge rounding exponent",
            2,
            8,
            0.1,
            "",
            1,
        ),
        (
            "trailing_edge_rounding_exponent",
            "Trailing edge rounding exponent",
            2,
            8,
            0.1,
            "",
            1,
        ),
        ("leading_edge_fullness", "Leading edge shoulder fullness", -1, 1, 0.05, "", 1),
        (
            "trailing_edge_fullness",
            "Trailing edge shoulder fullness",
            -1,
            1,
            0.05,
            "",
            1,
        ),
        ("shape_exponent", "Body shape exponent", 1, 6, 0.1, "", 1),
        (
            "trailing_edge_wedge_angle_deg",
            "Trailing edge wedge angle",
            -60,
            60,
            0.25,
            "degrees",
            1,
        ),
    ):
        _field(
            f"{prefix}.thickness.{name}",
            label,
            f"{wall} thickness",
            low,
            high,
            step,
            unit=unit,
            scale=scale,
        )
        _families = {
            "maximum_thickness_m": ("denton", "naca"),
            "maximum_thickness_location": ("denton", "naca"),
            "leading_edge_radius_m": ("naca",),
            "trailing_edge_thickness_m": ("denton", "naca"),
            "trailing_edge_wedge_angle_deg": ("naca",),
        }.get(name, ("denton",))
        FIELD_SPECS[f"{prefix}.thickness.{name}"]["thickness_families"] = _families
    FIELD_SPECS[f"{prefix}.thickness.leading_edge_radius_m"][
        "help"
    ] = "Leading-edge radius of curvature in the locally developed Modified NACA profile, expressed in physical millimetres."
    FIELD_SPECS[f"{prefix}.thickness.trailing_edge_thickness_m"][
        "help"
    ] = "Full normal thickness at the trailing body endpoint or rounded cap connection. A rounded tip closes to zero thickness. The finished cut-face width also depends on the local metal angle."

for name, label, low, high in (
    ("inlet_hub_radius", "Inlet hub radius", 10, 250),
    ("inlet_shroud_radius", "Inlet shroud radius", 20, 400),
    ("outlet_radius", "Outlet radius", 30, 600),
    ("outlet_width", "Outlet passage width", 1, 100),
    ("hub_outlet_axial_position", "Hub outlet axial position", 10, 300),
):
    _field(
        f"dimensions.{name}",
        label,
        "Channel dimensions",
        low,
        high,
        0.25,
        unit="mm",
        scale=1000,
    )
_field(
    "dimensions.inlet_flow_angle_deg",
    "Inlet station direction",
    "Channel dimensions",
    -45,
    45,
    0.5,
    unit="°",
)
_field(
    "dimensions.outlet_flow_angle_deg",
    "Outlet station direction",
    "Channel dimensions",
    30,
    90,
    0.5,
    unit="°",
)

for wall in ("hub", "shroud"):
    group = f"{wall.title()} wall"
    _field(
        f"{wall}.inlet_angle_deg", "Inlet tangent angle", group, -45, 75, 0.5, unit="°"
    )
    _field(
        f"{wall}.outlet_angle_deg",
        "Outlet tangent angle",
        group,
        10,
        120,
        0.5,
        unit="°",
    )
    _field(
        f"{wall}.inlet_tangent_length_m",
        "Inlet tangent length",
        group,
        0.01,
        200.0,
        0.01,
        unit="mm",
        scale=1000,
    )
    _field(
        f"{wall}.outlet_tangent_length_m",
        "Outlet tangent length",
        group,
        0.01,
        200.0,
        0.01,
        unit="mm",
        scale=1000,
    )
    _field(f"{wall}.bow", "Interior bow", group, -0.25, 0.25, 0.005)

for name, label, low, high, help_text in (
    (
        "nose_length_m",
        "Nose axial length",
        0,
        150,
        "Axial distance from the hub attachment to the nose tip. Zero uses a flat front. Drag the nose tip axially in the plot; a rounded nose requires a solid centre.",
    ),
    (
        "nose_tip_radius_m",
        "Nose tip radius",
        0.1,
        400,
        "Physical radius of curvature at the nose tip. Larger values make a blunter tip; smaller values make a sharper tip. Drag the first nose control point radially to change roundness, with no upper travel limit. Folded or overlapping nose shapes remain editable. Hub position, tangent, and curvature are matched automatically.",
    ),
    (
        "back_thickness_m",
        "Rim thickness",
        1,
        100,
        "Axial thickness behind the hub outlet at the outer rim. Drag the outer backface handle axially; the central backface depth stays independent.",
    ),
    (
        "backface_center_depth_m",
        "Central backface depth",
        1,
        100,
        "Total axial depth of the central backface from the outer hub reference plane. This is independent of rim thickness. Drag the centre backface handle axially.",
    ),
    (
        "backface_transition_radius_m",
        "Transition radius",
        0,
        400,
        "Radius where the flat outer backface joins the smooth inner transition. Drag its handle radially. The profile and its first two derivatives join smoothly without another fillet input.",
    ),
    (
        "bore_radius_m",
        "Shaft bore radius (0 = solid)",
        0,
        100,
        "Zero closes the centre. Set nose length to zero before adding a shaft bore.",
    ),
):
    _field(
        f"disk.{name}",
        label,
        "Hub nose" if name.startswith("nose_") else "Disk",
        low,
        high,
        0.25,
        unit="mm",
        scale=1000,
        help=help_text,
    )

for name, label, low, high in (
    ("leading_hub", "Hub leading-edge station", 0, 0.4),
    ("leading_shroud", "Shroud leading-edge station", 0, 0.4),
    ("trailing_hub", "Hub trailing-edge station", 0.6, 1),
    ("trailing_shroud", "Shroud trailing-edge station", 0.6, 1),
    ("leading_bow", "Leading-edge bow", -0.2, 0.2),
    ("trailing_bow", "Trailing-edge bow", -0.2, 0.2),
):
    _field(f"blade_edges.{name}", label, "Blade footprint", low, high, 0.005)
_field("blade_count", "Main blade count", "Stacking and row", 5, 40, 1, kind="int")
_field(
    "construction.splitter_length_fraction",
    "Splitter length fraction",
    "Stacking and row",
    0.05,
    1.0,
    0.01,
    help="Splitter meridional length divided by main-blade meridional length at each span. A value of 0.7 starts the splitter 30% along the main blade. One splitter is placed halfway between each pair of main blades.",
)
_field("rake.angle_deg", "Exit rake", "Stacking and row", -30, 30, 0.5, unit="°")
_field(
    "sections.0.stacking_offset_deg",
    "Hub leading edge azimuth",
    "Stacking and row",
    -60,
    60,
    0.5,
    unit="°",
    help="In trailing-edge mode this fixes the hub reference only; leading edge lean is an outcome.",
)
_field(
    "sections.-1.stacking_offset_deg",
    "Shroud leading edge azimuth",
    "Stacking and row",
    -60,
    60,
    0.5,
    unit="°",
    help="Used by free/preserved-leading edge modes. Trailing-edge stacking derives this position.",
)

_HELP = {
    "inlet_metal_angle_deg": "Blade camber-line angle at the leading edge, measured from the meridional direction toward circumferential rotation. Set independently at the hub and shroud.",
    "outlet_metal_angle_deg": "Blade camber-line angle at the trailing edge, measured from the meridional direction toward circumferential rotation. This sets the exit metal angle of the selected section.",
    "turning_location": "Position of half the prescribed turning, expressed as normalized conformal distance normalized conformal distance from the leading edge. Moving it downstream delays the change from inlet to outlet angle; this is not a fraction of physical meridional length.",
    "turning_concentration": "Concentrates the angle change around the half-turning location. Larger values produce a more localized transition; smaller values spread turning along the blade.",
    "maximum_thickness_m": "Target maximum full blade thickness in millimetres, measured approximately normal to the camber line. Hub and shroud thickness laws are independent.",
    "maximum_thickness_location": "Location of the maximum body thickness in normalized conformal distance normalized conformal distance, measured from the leading edge.",
    "leading_edge_thickness_m": "Full thickness at the leading-edge shoulder, where the rounded leading edge joins the blade body. This is not the thickness at the closed leading-edge point.",
    "trailing_edge_thickness_m": "Full normal thickness at the trailing body endpoint or rounded cap connection. A rounded tip closes to zero thickness. The finished cut-face width also depends on the local metal angle.",
    "leading_edge_fraction": "Fraction of normalized conformal blade length used by the rounded leading-edge part of the profile. This rounds the profile nose, not the spanwise blade tip.",
    "trailing_edge_fraction": "Fraction of normalized conformal blade length used by the rounded trailing-edge part of the profile. This rounds the profile tail, not the spanwise blade tip.",
    "leading_edge_rounding_exponent": "Controls the shape of the rounded leading-edge profile between its closed point and shoulder. It changes how rapidly thickness grows away from the leading edge.",
    "trailing_edge_rounding_exponent": "Controls the rounded trailing-edge profile between its shoulder and closed point. It changes how rapidly thickness reduces toward the trailing edge.",
    "leading_edge_fullness": "Adjusts fullness near the leading-edge shoulder while retaining the prescribed edge and body thickness conditions. Positive and negative values redistribute local thickness.",
    "trailing_edge_fullness": "Adjusts fullness near the trailing-edge shoulder while retaining the prescribed edge and body thickness conditions.",
    "shape_exponent": "Controls how broadly the body thickness is distributed around its maximum. Edge rounding is controlled separately.",
}
_CHANNEL_HELP = {
    "inlet_hub_radius": "Radius of the hub at the channel inlet station, in millimetres.",
    "inlet_shroud_radius": "Radius of the shroud at the channel inlet station, in millimetres. Together with the hub radius it defines the inlet annulus.",
    "outlet_radius": "Radius at the centre of the channel outlet station, in millimetres.",
    "outlet_width": "Hub-to-shroud width of the outlet station in the meridional plane, in millimetres. Changing width anchors the hub outlet endpoint and moves the shroud along the outlet station.",
    "hub_outlet_axial_position": "Axial position z of the hub outlet endpoint relative to the inlet reference, in millimetres. Moving it translates the outlet station axially at the selected passage width.",
    "inlet_flow_angle_deg": "Direction of the channel inlet station, expressed through the meridional flow direction: zero is axial. Also supplies wall inlet tangents when their explicit angles are omitted.",
    "outlet_flow_angle_deg": "Meridional direction at the outlet: 90 degrees is radial. It sets the outlet station orientation and supplies wall outlet tangents when omitted.",
    "inlet_angle_deg": "Direction of the wall tangent at the inlet, measured from the axial z direction toward increasing radius. Right-drag or Alt+left-drag the adjacent tangent point to rotate at fixed length. This is the wall slope, not the blade metal angle.",
    "outlet_angle_deg": "Direction of the wall tangent at the outlet, measured from the axial z direction toward increasing radius. Right-drag or Alt+left-drag the adjacent tangent point to rotate at fixed length.",
    "inlet_tangent_length_m": "Straight-line Cartesian distance from the inlet endpoint to its adjacent tangent control point, in millimetres. Left-drag the point to change length; right-drag or Alt+left-drag rotates it at fixed length. Arrow keys change length; Alt+arrows change angle. The maximum is twice the impeller outlet diameter.",
    "outlet_tangent_length_m": "Straight-line Cartesian distance from the outlet endpoint to its adjacent tangent control point, in millimetres. Left-drag the point to change length; right-drag or Alt+left-drag rotates it at fixed length. Arrow keys change length; Alt+arrows change angle. The maximum is twice the impeller outlet diameter.",
    "bow": "Signed interior wall displacement as a fraction of the inlet-to-outlet chord length. In the smooth Bezier family, the bow handle moves perpendicular to the chord and updates this value. Positive points toward the chord's left normal in the z–r plane.",
}
for _path, _spec in FIELD_SPECS.items():
    _name = _path.rsplit(".", 1)[-1]
    if _path.startswith("sections.") and _name in _HELP:
        _spec["help"] = _HELP[_name]
        if _name in {"turning_location", "maximum_thickness_location"}:
            _spec["unit"] = "fraction"
    elif _path.startswith(("dimensions.", "hub.", "shroud.")):
        _spec["help"] = _CHANNEL_HELP[_name]
    elif _path.startswith("blade_edges."):
        if _name.endswith("bow"):
            _spec["help"] = (
                "Additional midspan displacement of this blade edge, expressed as a fraction of full channel-wall length. Positive moves it downstream; negative moves it upstream. Hub and shroud endpoint stations remain fixed. See the edge line in the meridional view."
            )
        else:
            _spec["help"] = (
                "Blade-edge position as a fraction of the selected full wall's physical meridional length: 0 is channel inlet and 1 is channel outlet. For example, 0.04 means 4% along that wall. This controls the blade footprint, not its metal angle."
            )
FIELD_SPECS["blade_count"][
    "help"
] = "Number of equally spaced main blades in the full impeller row. The profile plot shows three adjacent blades with circumferential pitch 2π divided by this count."
FIELD_SPECS["rake.angle_deg"][
    "help"
] = "Prescribed trailing-edge rake from hub toward shroud. Zero aligns trailing-edge azimuths; a signed nonzero value sets their circumferential slope relative to the meridional trailing-edge direction."
FIELD_SPECS["sections.0.stacking_offset_deg"][
    "help"
] = "Hub leading-edge azimuth. With prescribed rake it sets the hub circumferential reference; other sections rotate to meet the trailing-edge rake while retaining their angle laws."
FIELD_SPECS["sections.-1.stacking_offset_deg"][
    "help"
] = "Shroud leading-edge azimuth used in free-rake mode. With prescribed trailing-edge rake this position is derived and the control is disabled."
_GROUP_ORDER = (
    "Channel dimensions",
    "Hub wall",
    "Shroud wall",
    "Hub nose",
    "Blade footprint",
    "Hub angles",
    "Hub thickness",
    "Shroud angles",
    "Shroud thickness",
    "Stacking and row",
    "Disk",
)
FIELD_SPECS = dict(
    sorted(FIELD_SPECS.items(), key=lambda item: _GROUP_ORDER.index(item[1]["group"]))
)
FIELD_PATHS = tuple(FIELD_SPECS)
GROUPS = tuple(dict.fromkeys(spec["group"] for spec in FIELD_SPECS.values()))


def get_value(config, path):
    if path in ("disk.backface_center_depth_m", "disk.backface_transition_radius_m"):
        settings = config.get("disk", {})
        key = path.split(".", 1)[1]
        if key in settings:
            return settings[key]
        if key == "backface_center_depth_m":
            if settings.get("back_thickness_m") is not None:
                return settings["back_thickness_m"]
            return max(
                config["dimensions"]["outlet_width"],
                0.05 * config["dimensions"]["outlet_radius"],
            )
        return 0.5 * config["dimensions"]["outlet_radius"]
    if path == "construction.splitter_length_fraction":
        return config.get("construction", {}).get("splitter_length_fraction", 0.7)
    if path.startswith("sections.") and ".thickness." in path:
        from turbodash.geometry.blade_parametrization.thickness_models import (
            resolved_thickness,
        )

        _, index, _, parameter = path.split(".")
        thickness = config["sections"][int(index)]["thickness"]
        if parameter.endswith("_m") and thickness.get("specification") == "normalized":
            return thickness.get(parameter[:-2] + "_ratio", 0.0)
        return resolved_thickness(thickness)[parameter]
    if path.startswith("sections.") and ".camberline." in path:
        from turbodash.geometry.impeller.angles import resolved_camber

        _, index, _, parameter = path.split(".")
        return resolved_camber(config["sections"][int(index)]["camberline"])[parameter]
    if (
        path == "disk.nose_tip_radius_m"
        and config.get("disk", {}).get("nose_tip_radius_m") is None
    ):
        # Accepted app states resolve the exact value from disk metadata. This
        # fallback keeps raw historical geometry usable in standalone controls.
        from turbodash.geometry.impeller.nose import default_nose_tip_radius

        radius = max(abs(config["dimensions"]["inlet_hub_radius"]), 1e-6)
        length = config.get("disk", {}).get("nose_length_m") or 0.0
        return default_nose_tip_radius([0.0, radius], length)
    if path.startswith(("hub.", "shroud.")) and path.endswith("_tangent_length_m"):
        wall, parameter = path.split(".")
        if config[wall].get(parameter) is None:
            from .wall_handles import promote_config

            return promote_config(config)[wall][parameter]
    if path == "dimensions.hub_outlet_axial_position":
        dimensions = config["dimensions"]
        angle = math.radians(dimensions["outlet_flow_angle_deg"])
        return dimensions["axial_length"] + 0.5 * dimensions["outlet_width"] * math.sin(
            angle
        )
    value = config
    for key in path.split("."):
        value = value[int(key)] if isinstance(value, list) else value[key]
    if value is None and path in {
        "hub.inlet_angle_deg",
        "shroud.inlet_angle_deg",
        "hub.outlet_angle_deg",
        "shroud.outlet_angle_deg",
    }:
        end = "inlet" if ".inlet_" in path else "outlet"
        value = config["dimensions"][f"{end}_flow_angle_deg"]
    return value


def display_scale(config, path):
    if (
        config
        and path.startswith("sections.")
        and ".thickness." in path
        and path.endswith("_m")
    ):
        index = int(path.split(".")[1])
        if config["sections"][index]["thickness"].get("specification") == "normalized":
            return 1.0
    return FIELD_SPECS[path]["scale"]


def to_display(path, value, config=None):
    return None if value is None else value * display_scale(config, path)


def from_display(path, value):
    if path not in FIELD_SPECS:
        raise ValueError(f"Unknown impeller control: {path}")
    if (
        isinstance(value, bool)
        or not isinstance(value, (int, float))
        or not math.isfinite(value)
    ):
        raise ValueError(f"{FIELD_SPECS[path]['label']} needs a finite number.")
    value /= FIELD_SPECS[path]["scale"]
    if FIELD_SPECS[path]["kind"] == "int":
        if not value.is_integer():
            raise ValueError(f"{FIELD_SPECS[path]['label']} must be an integer.")
        return int(value)
    return value


def field_values(config):
    return [to_display(path, get_value(config, path), config) for path in FIELD_PATHS]


def slider_maximum(config, path, value):
    if path.startswith(("hub.", "shroud.")) and path.endswith("_tangent_length_m"):
        from .wall_handles import tangent_length_maximum

        maximum = 1000 * tangent_length_maximum(config)
        return max(maximum, value)
    return max(FIELD_SPECS[path]["max"], value)


def control_view(config):
    values = field_values(config)
    mode = config["rake"]["mode"]
    disabled = []
    for path in FIELD_PATHS:
        disabled.append(
            (
                path == "construction.splitter_length_fraction"
                and not config.get("construction", {}).get("splitters", False)
            )
            or (path == "rake.angle_deg" and mode == "free")
            or (path == "sections.-1.stacking_offset_deg" and mode == "trailing_edge")
            or (path == "disk.bore_radius_m" and config["disk"]["nose_length_m"] > 0)
            or (path == "disk.nose_length_m" and config["disk"]["bore_radius_m"] > 0)
            or (
                path == "disk.nose_tip_radius_m"
                and (
                    config["disk"]["bore_radius_m"] > 0
                    or config["disk"]["nose_length_m"] <= 0
                )
            )
        )
    return dict(
        numbers=values,
        sliders=values,
        disabled=disabled,
        minimums=[min(FIELD_SPECS[p]["min"], v) for p, v in zip(FIELD_PATHS, values)],
        maximums=[slider_maximum(config, p, v) for p, v in zip(FIELD_PATHS, values)],
    )


def field(path, config, *, section=None):
    spec = FIELD_SPECS[path]
    value = to_display(path, get_value(config, path), config)
    identifier = {"type": "impeller-number", "path": path}
    dimensional = (
        path.startswith("sections.") and ".thickness." in path and path.endswith("_m")
    )
    unit = "ratio" if dimensional and display_scale(config, path) == 1 else spec["unit"]
    label = spec["label"] + (f" [{unit}]" if unit else "")
    if section:
        label = section.title() + " " + label
    view = control_view(config)
    index = FIELD_PATHS.index(path)
    disabled = view["disabled"][index]
    return html.Div(
        [
            html.Div(
                [
                    html.Div(
                        html.Label(
                            label,
                            htmlFor=json.dumps(
                                identifier, sort_keys=True, separators=(",", ":")
                            ),
                            **{
                                "data-tooltip": spec["help"],
                                "data-field-label": spec["label"],
                                "data-field-unit": spec["unit"],
                            },
                        ),
                        className="td-blade-label",
                    ),
                    dcc.Input(
                        id=identifier,
                        type="number",
                        value=value,
                        step=1 if spec["kind"] == "int" else "any",
                        debounce=True,
                        disabled=disabled,
                        persistence=False,
                    ),
                ],
                className="td-blade-input-line",
            ),
            dcc.Slider(
                id={"type": "impeller-slider", "path": path},
                min=min(spec["min"], value),
                max=view["maximums"][index],
                value=value,
                step=spec["step"],
                marks=None,
                updatemode="mouseup",
                disabled=disabled,
                className="td-blade-slider",
                tooltip={"placement": "bottom", "always_visible": False},
            ),
        ],
        className="td-blade-field",
        **{"data-parameter": path},
    )


def group(name, config, *, opened=False):
    family = config.get("meridional_family", "smooth_bezier")
    children = [html.Summary(name)]
    for path in FIELD_PATHS:
        if FIELD_SPECS[path]["group"] != name:
            continue
        if path in ("hub.bow", "shroud.bow"):
            wall = path.split(".", 1)[0]
            children.append(
                html.Div(
                    field(path, config),
                    id=f"impeller-{wall}-bow-controls",
                    style={"display": "block" if family == "smooth_bezier" else "none"},
                )
            )
        else:
            angle_family = FIELD_SPECS[path].get("angle_family")
            if angle_family:
                from turbodash.geometry.impeller.angles import family_of

                selected = family_of(config["sections"][0]["camberline"])
                children.append(
                    html.Div(
                        field(path, config),
                        id="impeller-angle-field-" + path.replace(".", "-"),
                        style={
                            "display": "block" if selected == angle_family else "none"
                        },
                        **{"data-angle-family": angle_family},
                    )
                )
            else:
                children.append(field(path, config))
    options = {}
    if name in ("Hub wall", "Shroud wall"):
        wall = name.split()[0].lower()
        options = {
            "id": f"impeller-{wall}-wall-controls",
            "style": {"display": "none" if family == "ellipse" else "block"},
        }
    return html.Details(
        children,
        open=opened,
        className="td-row-settings td-blade-group",
        **options,
    )


def _label(text, help_text, **kwargs):
    return html.Label(text, **kwargs, **{"data-tooltip": help_text})


def disk_controls(config):
    return html.Div(
        [
            *[
                field(path, config)
                for path in FIELD_PATHS
                if FIELD_SPECS[path]["group"] == "Disk"
            ],
        ],
        className="impeller-nose-controls",
    )


def disk_settings(config):
    return html.Details(
        [
            html.Summary("Disk and shaft"),
            disk_controls(config),
            html.Div(
                [
                    html.Button(
                        "Clear saved refinements",
                        id="wall-clear",
                        type="button",
                    ),
                    html.Button(
                        "Apply wall edits",
                        id="wall-apply",
                        type="button",
                        style={"display": "none"},
                    ),
                    html.Div(
                        "",
                        id="wall-notice",
                        role="status",
                        className="td-blade-caption",
                    ),
                ],
                className="impeller-sidebar-wall-actions",
            ),
        ],
        id="impeller-disk-settings",
        open=False,
        className="td-row-settings td-blade-group impeller-disk-settings",
    )


def _inspector_field(path, config, *, section=None):
    """Keep the existing input transport while adding presentation wrappers."""
    value = field(path, config, section=section)
    thickness_families = FIELD_SPECS[path].get("thickness_families")
    if thickness_families:
        index = int(path.split(".")[1])
        selected = config["sections"][index]["thickness"].get("family", "denton")
        return html.Div(
            value,
            id="impeller-thickness-field-" + path.replace(".", "-"),
            style={"display": "block" if selected in thickness_families else "none"},
            **{"data-thickness-families": " ".join(thickness_families)},
        )
    family = FIELD_SPECS[path].get("angle_family")
    if family:
        index = int(path.split(".")[1])
        selected = config["sections"][index]["camberline"].get("family", "turning")
        return html.Div(
            value,
            id="impeller-angle-field-" + path.replace(".", "-"),
            style={"display": "block" if selected == family else "none"},
            **{"data-angle-family": family},
        )
    if path in ("hub.bow", "shroud.bow"):
        wall = path.split(".")[0]
        return html.Div(
            value,
            id=f"impeller-{wall}-bow-controls",
            style={
                "display": (
                    "block"
                    if config.get("meridional_family", "smooth_bezier")
                    == "smooth_bezier"
                    else "none"
                )
            },
        )
    return value


def _inspector_section(
    title, children, *, identifier=None, opened=True, advanced=False
):
    options = {"id": identifier} if identifier else {}
    return html.Details(
        [html.Summary(title), *children],
        open=opened,
        className="td-row-settings td-blade-group impeller-inspector-section"
        + (" impeller-inspector-advanced" if advanced else ""),
        **options,
    )


def _channel_selector(config):
    return html.Div(
        [
            _label(
                "Channel parametrization",
                "Choose one family for both walls. Elliptic arcs use channel dimensions; cubic Bézier uses four points; quintic Bézier adds zero endpoint curvature; the seven-point family also adds bow.",
                htmlFor="impeller-meridional-family",
            ),
            dcc.Dropdown(
                id="impeller-meridional-family",
                options=[
                    {"label": "Elliptic arcs", "value": "ellipse"},
                    {"label": "Cubic Bézier (4 points)", "value": "cubic_bezier"},
                    {"label": "Quintic Bézier (6 points)", "value": "quintic_bezier"},
                    {
                        "label": "Bézier + bow (7 points, custom)",
                        "value": "smooth_bezier",
                    },
                ],
                value=config.get("meridional_family", "smooth_bezier"),
                clearable=False,
                searchable=False,
            ),
        ],
        className="impeller-select-field impeller-family-selector",
    )


def _section_selector(identifier):
    return dcc.RadioItems(
        id=identifier,
        options=[
            {"label": "Hub", "value": "hub"},
            {"label": "Shroud", "value": "shroud"},
        ],
        value="hub",
        inline=True,
        className="impeller-segmented impeller-section-selector",
    )


def _section_fields(config, category, names):
    groups = []
    for section, index in (("hub", 0), ("shroud", -1)):
        fields = [
            _inspector_field(f"sections.{index}.{category}.{name}", config)
            for name in names
            if name != "shape_exponent"
        ]
        if "shape_exponent" in names:
            fields.append(
                _inspector_section(
                    "Overall thickness shaping",
                    [
                        _inspector_field(
                            f"sections.{index}.{category}.shape_exponent", config
                        )
                    ],
                    opened=False,
                    advanced=True,
                )
            )
        groups.append(
            html.Div(
                fields,
                className="impeller-section-fields",
                style={"display": "block" if section == "hub" else "none"},
                **{"data-control-section": section, "data-control-category": category},
            )
        )
    return groups


def _channel_panel(config):
    dimensions = _inspector_section(
        "Channel dimensions",
        [
            *[
                field("dimensions." + name, config)
                for name in (
                    "inlet_hub_radius",
                    "inlet_shroud_radius",
                    "outlet_radius",
                    "outlet_width",
                    "hub_outlet_axial_position",
                )
            ],
            _inspector_section(
                "Station directions",
                [
                    field("dimensions.inlet_flow_angle_deg", config),
                    field("dimensions.outlet_flow_angle_deg", config),
                ],
                opened=False,
                advanced=True,
            ),
        ],
    )
    walls = _inspector_section(
        "Wall shape",
        [
            _channel_selector(config),
            *[
                _inspector_section(
                    wall.title() + " wall",
                    [
                        *[
                            _inspector_field(f"{wall}.{name}", config)
                            for name in (
                                "inlet_angle_deg",
                                "inlet_tangent_length_m",
                                "outlet_angle_deg",
                                "outlet_tangent_length_m",
                                "bow",
                            )
                        ],
                    ],
                    identifier=f"impeller-{wall}-wall-controls",
                    opened=False,
                )
                for wall in ("hub", "shroud")
            ],
        ],
    )
    nose = _inspector_section(
        "Hub nose",
        [field("disk.nose_length_m", config), field("disk.nose_tip_radius_m", config)],
        identifier="impeller-nose-settings",
        opened=False,
    )
    footprint = _inspector_section(
        "Blade extent",
        [
            *[
                field("blade_edges." + name, config)
                for name in (
                    "leading_hub",
                    "leading_shroud",
                    "trailing_hub",
                    "trailing_shroud",
                )
            ],
            _inspector_section(
                "Spanwise edge bow",
                [
                    field("blade_edges.leading_bow", config),
                    field("blade_edges.trailing_bow", config),
                ],
                opened=False,
                advanced=True,
            ),
            html.Button(
                "Clear saved refinements",
                id="wall-clear",
                type="button",
                className="impeller-text-button",
            ),
        ],
        opened=False,
    )
    return [dimensions, walls, nose, footprint]


def _mixed_family(config, kind):
    group = "camberline" if kind == "angle" else "thickness"
    default = "turning" if kind == "angle" else "denton"
    choices = set()
    for section in config["sections"]:
        parameters = section[group]
        family = parameters.get("family", default)
        interpolation = (
            parameters.get("interpolation", "angle")
            if kind == "angle" and family == "turning"
            else None
        )
        choices.add((family, interpolation))
    return len(choices) > 1


def _family_advanced(config, kind):
    mixed = _mixed_family(config, kind)
    return _inspector_section(
        "Advanced parametrization",
        [
            html.Div(
                dcc.Checklist(
                    id=f"impeller-{kind}-mixed-families",
                    options=[
                        {
                            "label": "Use different parametrizations for hub and shroud",
                            "value": "independent",
                        }
                    ],
                    value=["independent"] if mixed else [],
                    labelStyle={
                        "display": "flex",
                        "alignItems": "center",
                        "gap": "8px",
                        "fontSize": "12px",
                        "color": "#000",
                    },
                    inputStyle={"margin": "0", "accentColor": "#176b89"},
                ),
                style={"padding": "10px"},
                title="Allow a separate parametrization at each section. Numerical inputs remain independent in either mode.",
            ),
            *(
                _section_fields(config, "thickness", ["trailing_edge_wedge_angle_deg"])
                if kind == "thickness"
                else []
            ),
        ],
        identifier=f"impeller-{kind}-family-advanced",
        opened=mixed,
        advanced=True,
    )


def _angle_selector(config):
    family = config["sections"][0]["camberline"].get("family", "turning")
    return [
        html.Div(
            [
                _label(
                    (
                        "Hub angle parametrization"
                        if _mixed_family(config, "angle")
                        else "Shared angle parametrization"
                    ),
                    "Choose the selected section's law in advanced mode, or one law shared by all sections. Numerical inputs remain independent.",
                    id="impeller-angle-family-label",
                    htmlFor="impeller-metal-angle-family",
                ),
                dcc.Dropdown(
                    id="impeller-metal-angle-family",
                    options=[
                        {
                            "label": "Turning location and concentration",
                            "value": "turning",
                        },
                        {
                            "label": "Free Bezier (five control points)",
                            "value": "quartic_bezier",
                        },
                    ],
                    value=family,
                    clearable=False,
                    searchable=False,
                ),
            ],
            className="impeller-select-field",
        ),
        html.Div(
            [
                _label(
                    (
                        "Hub turning interpolation"
                        if _mixed_family(config, "angle")
                        else "Shared turning interpolation"
                    ),
                    "Choose metal angle or its tangent as the turning-law interpolation. Shared mode applies the choice to all sections.",
                    id="impeller-angle-interpolation-label",
                    htmlFor="impeller-angle-interpolation",
                ),
                dcc.Dropdown(
                    id="impeller-angle-interpolation",
                    options=[
                        {"label": "Metal angle", "value": "angle"},
                        {"label": "Tangent of metal angle", "value": "slope"},
                    ],
                    value=config["sections"][0]["camberline"]["interpolation"],
                    disabled=family != "turning",
                    clearable=False,
                    searchable=False,
                ),
            ],
            id="impeller-turning-interpolation-controls",
            className="impeller-select-field",
            style={"display": "block" if family == "turning" else "none"},
        ),
    ]


def _placement_controls(config):
    return _inspector_section(
        "Spanwise placement",
        [
            html.Div(
                [
                    _label(
                        "Rake construction",
                        "Prescribe trailing edge rake, or prescribe leading edge stacking and let rake follow.",
                        htmlFor="impeller-rake-mode",
                    ),
                    dcc.Dropdown(
                        id="impeller-rake-mode",
                        options=[
                            {
                                "label": "Set trailing edge rake",
                                "value": "trailing_edge",
                            },
                            {"label": "Set leading edge stacking", "value": "free"},
                        ],
                        value=config["rake"]["mode"],
                        clearable=False,
                        searchable=False,
                    ),
                    html.Div(id="impeller-stacking-help", hidden=True),
                ],
                className="impeller-select-field",
            ),
            field("rake.angle_deg", config),
            field("sections.0.stacking_offset_deg", config, section="hub"),
            field("sections.-1.stacking_offset_deg", config, section="shroud"),
        ],
        opened=False,
        advanced=True,
    )


def _angles_panel(config):
    names = [
        path.rsplit(".", 1)[-1]
        for path in FIELD_PATHS
        if path.startswith("sections.0.camberline.")
    ]
    return [
        _section_selector("impeller-angle-section"),
        *_angle_selector(config),
        *_section_fields(config, "camberline", names),
        _family_advanced(config, "angle"),
        _placement_controls(config),
    ]


THICKNESS_DESCRIPTIONS = {
    "denton": "Modified Denton with independent shoulder thicknesses, edge rounding and fullness. Both rounded tips close to zero thickness.",
    "naca": "Modified NACA with leading edge radius, maximum thickness and its location, trailing edge thickness, and a rounded or cut-off trailing edge. Wedge angle is available in advanced controls.",
}


def _thickness_panel(config):
    selected = config["sections"][0]["thickness"].get("family", "denton")
    names = [
        path.rsplit(".", 1)[-1]
        for path in FIELD_PATHS
        if path.startswith("sections.0.thickness.")
        and not path.endswith(".trailing_edge_wedge_angle_deg")
    ]
    return [
        _section_selector("impeller-thickness-section"),
        html.Div(
            [
                _label(
                    (
                        "Hub thickness parametrization"
                        if _mixed_family(config, "thickness")
                        else "Shared thickness parametrization"
                    ),
                    "Choose the selected section's law in advanced mode, or one law shared by all sections. Numerical inputs remain independent.",
                    id="impeller-thickness-family-label",
                    htmlFor="impeller-thickness-family",
                ),
                dcc.Dropdown(
                    id="impeller-thickness-family",
                    options=[
                        {"label": "Modified NACA", "value": "naca"},
                        {"label": "Modified Denton", "value": "denton"},
                    ],
                    value=selected,
                    clearable=False,
                    searchable=False,
                ),
            ],
            className="impeller-select-field",
        ),
        html.Div(
            [
                _label(
                    "Trailing-edge shape",
                    "Choose a finite cut-off face or a rounded cap. The thickness input specifies normal body thickness for a cut-off end and cap-connection thickness for a rounded end.",
                    htmlFor="impeller-naca-trailing-edge-shape",
                ),
                dcc.Dropdown(
                    id="impeller-naca-trailing-edge-shape",
                    options=[
                        {"label": "Cut-off", "value": "cut_off"},
                        {"label": "Rounded", "value": "rounded"},
                    ],
                    value=config["sections"][0]["thickness"].get(
                        "trailing_edge_shape", "cut_off"
                    ),
                    clearable=False,
                    searchable=False,
                ),
            ],
            id="impeller-naca-trailing-edge-controls",
            className="impeller-select-field",
            style={"display": "block" if selected == "naca" else "none"},
        ),
        html.Div(
            [
                _label(
                    "Thickness specification",
                    "Millimetres preserve physical dimensions. Normalized ratios preserve thickness divided by the selected section's meridional blade length as the channel changes.",
                    htmlFor="impeller-thickness-specification",
                ),
                dcc.Dropdown(
                    id="impeller-thickness-specification",
                    options=[
                        {"label": "Millimetres", "value": "dimensional"},
                        {
                            "label": "Ratio to meridional blade length",
                            "value": "normalized",
                        },
                    ],
                    value=config["sections"][0]["thickness"].get(
                        "specification", "dimensional"
                    ),
                    clearable=False,
                    searchable=False,
                ),
            ],
            className="impeller-select-field",
        ),
        html.Div(id="impeller-thickness-description", hidden=True),
        *_section_fields(config, "thickness", names),
        _family_advanced(config, "thickness"),
    ]


def _row_panel(config):
    return [
        html.Div(
            [
                field("disk.back_thickness_m", config),
                field("disk.backface_center_depth_m", config),
                field("disk.backface_transition_radius_m", config),
                field("disk.bore_radius_m", config),
            ],
            id="impeller-disk-settings",
        )
    ]


def sidebar(config):
    """Single-column task inspector with independently selected blade sections."""
    tabs = (
        ("channel", "Meridional channel shape"),
        ("angles", "Angle distribution"),
        ("thickness", "Thickness distribution"),
        ("row", "Disk backface"),
    )
    top = html.Div(
        [
            html.Div(
                [
                    html.H2("Design controls"),
                ],
                className="impeller-sidebar-heading",
            ),
            html.Div(
                [
                    dcc.Upload(
                        id="impeller-yaml-upload",
                        children=html.Button("Load YAML", type="button"),
                        multiple=False,
                        accept=".yaml,.yml",
                    ),
                    html.Button(
                        "Save YAML", id="impeller-yaml-download-button", type="button"
                    ),
                    html.Button("Reset example", id="impeller-reset", type="button"),
                ],
                className="td-blade-actions impeller-file-actions",
            ),
            html.Div(
                [
                    field("blade_count", config),
                    dcc.Checklist(
                        id="impeller-include-splitters",
                        options=[
                            {"label": "Include splitter blades", "value": "enabled"}
                        ],
                        value=(
                            ["enabled"]
                            if config.get("construction", {}).get("splitters", False)
                            else []
                        ),
                        className="impeller-splitter-toggle",
                        labelStyle={"display": "flex"},
                    ),
                    html.Div(
                        field("construction.splitter_length_fraction", config),
                        id="impeller-splitter-length-controls",
                        style={
                            "display": (
                                "block"
                                if config.get("construction", {}).get(
                                    "splitters", False
                                )
                                else "none"
                            )
                        },
                    ),
                ],
                className="impeller-primary-field",
            ),
            html.Div(
                [
                    html.Div(
                        [
                            html.Button(
                                label,
                                id=f"impeller-inspector-tab-{name}",
                                type="button",
                                role="tab",
                                **{
                                    "data-inspector-tab": name,
                                    "aria-controls": f"impeller-inspector-{name}",
                                    "aria-selected": (
                                        "true" if name == "channel" else "false"
                                    ),
                                },
                                tabIndex=0 if name == "channel" else -1,
                            )
                            for name, label in tabs
                        ],
                        role="tablist",
                        **{
                            "aria-label": "Parameter category",
                            "aria-orientation": "vertical",
                        },
                        className="impeller-inspector-tabs",
                    ),
                    html.Button(
                        "Show sliders",
                        id="impeller-inspector-sliders",
                        type="button",
                        **{"aria-pressed": "false"},
                        className="impeller-inspector-sliders",
                    ),
                ],
                className="impeller-inspector-navigation",
            ),
        ],
        className="impeller-inspector-top",
    )
    panels = [
        html.Div(
            builder(config),
            id=f"impeller-inspector-{name}",
            className="impeller-inspector-panel",
            role="tabpanel",
            tabIndex=0,
            **{
                "data-inspector-panel": name,
                "aria-labelledby": f"impeller-inspector-tab-{name}",
            },
            style={"display": "block" if name == "channel" else "none"},
        )
        for name, builder in (
            ("channel", _channel_panel),
            ("angles", _angles_panel),
            ("thickness", _thickness_panel),
            ("row", _row_panel),
        )
    ]
    compatibility = html.Div(
        [
            dcc.RadioItems(
                id="impeller-section-choice",
                options=[
                    {"label": "Hub", "value": "hub"},
                    {"label": "Shroud", "value": "shroud"},
                ],
                value="hub",
            ),
            html.Div(id="impeller-wall-paired-controls"),
        ],
        className="impeller-inspector-compatibility",
        style={"display": "none"},
        **{"aria-hidden": "true"},
    )
    return html.Aside(
        [top, html.Div(panels, className="impeller-inspector-content"), compatibility],
        className="td-sidebar td-blade-modeller impeller-sidebar",
        **{"data-inspector-active": "channel"},
    )
