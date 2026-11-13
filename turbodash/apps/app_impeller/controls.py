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
    for name, label, low, high, step, unit, scale in (
        ("maximum_thickness_m", "Maximum thickness", 0.1, 15, 0.05, "mm", 1000),
        ("maximum_thickness_location", "Maximum location", 0.05, 0.95, 0.01, "", 1),
        (
            "leading_edge_thickness_m",
            "LE shoulder thickness",
            0.05,
            10,
            0.05,
            "mm",
            1000,
        ),
        (
            "trailing_edge_thickness_m",
            "TE shoulder thickness",
            0.05,
            10,
            0.05,
            "mm",
            1000,
        ),
        ("leading_edge_fraction", "LE rounding fraction", 0.01, 0.3, 0.005, "", 1),
        ("trailing_edge_fraction", "TE rounding fraction", 0.01, 0.3, 0.005, "", 1),
        ("leading_edge_rounding_exponent", "LE rounding exponent", 2, 8, 0.1, "", 1),
        ("trailing_edge_rounding_exponent", "TE rounding exponent", 2, 8, 0.1, "", 1),
        ("leading_edge_fullness", "LE shoulder fullness", -1, 1, 0.05, "", 1),
        ("trailing_edge_fullness", "TE shoulder fullness", -1, 1, 0.05, "", 1),
        ("shape_exponent", "Body shape exponent", 1, 6, 0.1, "", 1),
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
        "Rounded nose length",
        0,
        150,
        "Axial hub extension upstream of the blade roots. Zero uses a flat front; a rounded nose requires a solid centre.",
    ),
    (
        "back_thickness_m",
        "Disk back thickness",
        1,
        100,
        "Thickness behind the hub outlet. Included in the 3D view and the full STL.",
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
        "Hub nose and disk",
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
_field("rake.angle_deg", "Exit rake", "Stacking and row", -30, 30, 0.5, unit="°")
_field(
    "sections.0.stacking_offset_deg",
    "Hub LE azimuth",
    "Stacking and row",
    -60,
    60,
    0.5,
    unit="°",
    help="In trailing-edge mode this fixes the hub reference only; LE lean is an outcome.",
)
_field(
    "sections.-1.stacking_offset_deg",
    "Shroud LE azimuth",
    "Stacking and row",
    -60,
    60,
    0.5,
    unit="°",
    help="Used by free/preserved-LE modes. Trailing-edge stacking derives this position.",
)

_HELP = {
    "inlet_metal_angle_deg": "Blade camber-line angle at the leading edge, measured from the meridional direction toward circumferential rotation. Set independently at the hub and shroud.",
    "outlet_metal_angle_deg": "Blade camber-line angle at the trailing edge, measured from the meridional direction toward circumferential rotation. This sets the exit metal angle of the selected section.",
    "turning_location": "Position of half the prescribed turning, expressed as normalized conformal distance m′/m′total from the leading edge. Moving it downstream delays the change from inlet to outlet angle; this is not a fraction of physical meridional length.",
    "turning_concentration": "Concentrates the angle change around the half-turning location. Larger values produce a more localized transition; smaller values spread turning along the blade.",
    "maximum_thickness_m": "Target maximum full blade thickness in millimetres, measured approximately normal to the camber line. Hub and shroud thickness laws are independent.",
    "maximum_thickness_location": "Location of the maximum body thickness in normalized conformal distance m′/m′total, measured from the leading edge.",
    "leading_edge_thickness_m": "Full thickness at the leading-edge shoulder, where the rounded leading edge joins the blade body. This is not the thickness at the closed leading-edge point.",
    "trailing_edge_thickness_m": "Full thickness at the trailing-edge shoulder, where the blade body joins the rounded trailing edge. The final trailing-edge point is closed.",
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
            _spec["unit"] = "m′/m′total"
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
    "Blade footprint",
    "Hub angles",
    "Hub thickness",
    "Shroud angles",
    "Shroud thickness",
    "Stacking and row",
    "Hub nose and disk",
)
FIELD_SPECS = dict(
    sorted(FIELD_SPECS.items(), key=lambda item: _GROUP_ORDER.index(item[1]["group"]))
)
FIELD_PATHS = tuple(FIELD_SPECS)
GROUPS = tuple(dict.fromkeys(spec["group"] for spec in FIELD_SPECS.values()))


def get_value(config, path):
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


def to_display(path, value):
    return None if value is None else value * FIELD_SPECS[path]["scale"]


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
    return [to_display(path, get_value(config, path)) for path in FIELD_PATHS]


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
            (path == "rake.angle_deg" and mode == "free")
            or (path == "sections.-1.stacking_offset_deg" and mode == "trailing_edge")
            or (path == "disk.bore_radius_m" and config["disk"]["nose_length_m"] > 0)
            or (path == "disk.nose_length_m" and config["disk"]["bore_radius_m"] > 0)
        )
    return dict(
        numbers=values,
        sliders=values,
        disabled=disabled,
        minimums=[min(FIELD_SPECS[p]["min"], v) for p, v in zip(FIELD_PATHS, values)],
        maximums=[slider_maximum(config, p, v) for p, v in zip(FIELD_PATHS, values)],
    )


def field(path, config):
    spec = FIELD_SPECS[path]
    value = to_display(path, get_value(config, path))
    identifier = {"type": "impeller-number", "path": path}
    label = spec["label"] + (f" [{spec['unit']}]" if spec["unit"] else "")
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
                            **{"data-tooltip": spec["help"]},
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
                if FIELD_SPECS[path]["group"] == "Hub nose and disk"
            ],
        ],
        className="impeller-nose-controls",
    )


def disk_settings(config):
    return html.Details(
        [
            html.Summary("Hub nose and disk"),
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


def sidebar(config):
    return html.Aside(
        [
            html.Div(
                [
                    html.Div("GEOMETRY INPUTS", className="impeller-eyebrow"),
                    html.H2("Engineering controls"),
                    html.P(
                        "Release a slider or commit a value to update. Hover a label for help.",
                        className="td-blade-caption",
                    ),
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
            html.H3("Meridional channel", className="impeller-input-heading"),
            html.Div(
                [
                    _label(
                        "Channel parametrization",
                        "Choose one wall family for both hub and shroud. Elliptic arcs use meanline dimensions; cubic Bezier uses four points; the custom smooth family adds interior bow.",
                        htmlFor="impeller-meridional-family",
                    ),
                    dcc.Dropdown(
                        id="impeller-meridional-family",
                        options=[
                            {"label": "Elliptic arcs", "value": "ellipse"},
                            {
                                "label": "Cubic Bézier (4 points)",
                                "value": "cubic_bezier",
                            },
                            {
                                "label": "Smooth Bézier + bow (custom)",
                                "value": "smooth_bezier",
                            },
                        ],
                        value=config.get("meridional_family", "smooth_bezier"),
                        clearable=False,
                        searchable=False,
                    ),
                ],
                className="impeller-select-field impeller-family-selector",
            ),
            group("Channel dimensions", config, opened=True),
            group("Hub wall", config),
            group("Shroud wall", config),
            group("Blade footprint", config),
            html.H3("Blade section", className="impeller-input-heading"),
            dcc.RadioItems(
                id="impeller-section-choice",
                options=[
                    {"label": "Hub", "value": "hub"},
                    {"label": "Shroud", "value": "shroud"},
                ],
                value="hub",
                inline=True,
                className="impeller-segmented impeller-section-selector",
            ),
            html.Div(
                [
                    group("Hub angles", config, opened=True),
                    group("Hub thickness", config),
                ],
                id="impeller-hub-controls",
            ),
            html.Div(
                [
                    group("Shroud angles", config, opened=True),
                    group("Shroud thickness", config),
                ],
                id="impeller-shroud-controls",
                style={"display": "none"},
            ),
            html.Div(
                [
                    _label(
                        "Turning interpolation · both sections",
                        "Interpolate either the metal angle itself or its tangent between inlet and outlet. This choice applies to both hub and shroud angle laws.",
                        htmlFor="impeller-angle-interpolation",
                    ),
                    dcc.Dropdown(
                        id="impeller-angle-interpolation",
                        options=[
                            {"label": "Metal angle", "value": "angle"},
                            {"label": "Tangent of angle", "value": "slope"},
                        ],
                        value=config["sections"][0]["camberline"]["interpolation"],
                        clearable=False,
                        searchable=False,
                    ),
                ],
                className="impeller-select-field impeller-interpolation",
            ),
            html.Details(
                [
                    html.Summary("Stacking and blade row"),
                    html.Div(
                        [
                            _label(
                                "Rake construction",
                                "Prescribe trailing-edge rake and let leading-edge lean follow the turning laws, or prescribe leading-edge stacking and let exit rake be an outcome.",
                                htmlFor="impeller-rake-mode",
                            ),
                            dcc.Dropdown(
                                id="impeller-rake-mode",
                                options=[
                                    {
                                        "label": "Set rake; allow LE lean",
                                        "value": "trailing_edge",
                                    },
                                    {
                                        "label": "Free rake; set LE stacking",
                                        "value": "free",
                                    },
                                ],
                                value=config["rake"]["mode"],
                                clearable=False,
                                searchable=False,
                            ),
                            html.P(
                                "Zero rake aligns the trailing edges. Leading-edge lean follows the hub and shroud turning.",
                                id="impeller-stacking-help",
                                className="td-blade-caption",
                            ),
                        ],
                        className="impeller-select-field",
                    ),
                    *[
                        field(path, config)
                        for path in FIELD_PATHS
                        if FIELD_SPECS[path]["group"] == "Stacking and row"
                    ],
                ],
                className="td-row-settings td-blade-group",
            ),
            disk_settings(config),
            html.P(
                "Lengths are displayed in mm. Location controls retain their stated meridional or conformal fractions. Saved geometry uses metres.",
                className="td-blade-caption",
            ),
        ],
        className="td-sidebar td-blade-modeller impeller-sidebar",
    )
