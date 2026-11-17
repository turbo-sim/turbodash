"""Impeller mesh controls and views using the shared TurboDash renderer.

This module owns presentation and inspection only. Gmsh and the spanwise mesh
mapping run in the independent mesh worker. Changing a viewing control reads
the saved artifact and never starts mesh generation.
"""

from __future__ import annotations

import json
from pathlib import Path

from dash import ClientsideFunction, Input, Output, State, dcc, html
from dash.exceptions import PreventUpdate

from turbodash.apps.shared.components.mesh_inspection import _inspection_controls_panel
from turbodash.meshing.turbomoc import inspect_mesh
from turbodash.visualization import vtk
from turbodash.visualization.vtk_assets import register_vtk_assets

from .mesh_scenes import empty_scene, saved_scenes as mesh_scenes
from turbodash.meshing.deformation import METHODS, DEFAULT_METHOD

SETTINGS = (
    (
        "target_size_mm",
        "Target core element size [mm]",
        None,
        1e-08,
        None,
        "Desired core spacing in the dimensional midspan reference chart. Blank uses a size based "
        "on the actual midspan chord and blade pitch. Boundary spacing, inflation growth and stack "
        "thickness are derived from this size and the blade geometry.",
    ),
    (
        "first_height_mm",
        "First inflation layer height [mm]",
        None,
        1e-08,
        None,
        "First blade-normal height in the dimensional midspan reference chart. Blank uses target "
        "core size divided by 125. This does not prescribe a physical three-dimensional wall-normal "
        "height.",
    ),
    (
        "inflation_growth",
        "Maximum inflation growth ratio",
        1.2,
        1.001,
        3,
        "Upper growth ratio between inflation layers. Curvature can reduce effective growth to "
        "improve the match between the blade boundary and the core mesh.",
    ),
    (
        "span_layers",
        "Minimum total spanwise cell layers",
        25,
        2,
        2000,
        "Minimum cell-layer count. Additional layers are derived to preserve physical first heights "
        "and maximum growth. Bounding stations equal cell layers plus one.",
    ),
    (
        "span_stretch",
        "Spanwise stretching",
        1.5,
        0,
        8,
        "Clustering of spanwise stations near the hub and shroud. Zero gives uniform spacing in the "
        "span parameter.",
    ),
    (
        "profile_points",
        "Blade boundary samples",
        601,
        101,
        3001,
        "Samples used to represent the rounded blade boundary for Gmsh. This does not change the "
        "geometry parametrization.",
    ),
    (
        "inlet_chords",
        "Inlet extension / chord",
        None,
        1e-06,
        10,
        "Length of the inlet flow-domain extension in conformal chord units. Blank uses the mesh "
        "adapter default.",
    ),
    (
        "interspace_length_mm",
        "Interspace radial length [mm]",
        None,
        0,
        None,
        "Radial distance from the common channel outlet to the start of the constant-width vaneless "
        "diffuser. Hub and shroud share the same interface radius. Blank uses the dimension-based "
        "default.",
    ),
    (
        "pinch_ratio",
        "Pinched width / outlet width",
        1.0,
        1e-06,
        1.0,
        "Channel width at the end of the interspace divided by the original outlet width. One keeps "
        "the width unchanged; smaller values pinch the channel smoothly over the interspace.",
    ),
    (
        "diffuser_length_mm",
        "Vaneless diffuser radial length [mm]",
        None,
        0,
        None,
        "Radial length of the constant-width vaneless diffuser after the interspace. Both walls end "
        "at the same outlet radius, independent of their blade chord lengths.",
    ),
    (
        "surface_size_factor",
        "Blade surface size / core size",
        0.25,
        1e-06,
        None,
        "Target tangential spacing along the blade as a fraction of target core size; local "
        "curvature can refine it further.",
    ),
    (
        "clearance_fraction",
        "Inflation passage allowance",
        0.45,
        1e-06,
        1.0,
        "Fraction of sampled passage clearance available to the inflation stack. It derives a stack "
        "thickness, while leaving the source geometry unchanged.",
    ),
    (
        "outer_normal_aspect_limit",
        "Outer inflation normal aspect target",
        1.5,
        1e-06,
        None,
        "Target ratio between tangential spacing and the last inflation height. This guides "
        "automatic stack matching; it is not a bound on every generated cell.",
    ),
    (
        "curvature_elements",
        "Elements per full curvature circle",
        None,
        0,
        1000,
        "Desired mesh elements per full circle of local curvature. Larger values request finer "
        "resolution around curved edges. Blank derives a value from target size and blade "
        "curvature; zero disables Gmsh curvature sizing. Blade boundary samples are separate CAD samples.",
    ),
    (
        "smoothing_steps",
        "Smoothing steps",
        5,
        0,
        100,
        "Number of Gmsh smoothing steps applied to the reference mesh, using the same control as "
        "the meshing kernel.",
    ),
    (
        "recombination_algorithm",
        "Recombination algorithm",
        1,
        0,
        3,
        "Gmsh recombination method: 0 simple, 1 Blossom, 2 simple full-quad, 3 Blossom full-quad. "
        "The kernel uses Blossom (1).",
    ),
)
SETTINGS = tuple(spec for spec in SETTINGS if spec[0] != "span_stretch") + tuple(
    (f"endwall_{side}_{name}", label, default, low, high, description)
    for side, title in (("hub", "Hub"), ("shroud", "Shroud"))
    for name, label, default, low, high, description in (
        (
            "first_height_mm",
            f"{title} first-layer height [mm]",
            None,
            1e-8,
            None,
            "Full physical first-layer thickness projected on the endwall normal. Blank uses one two-hundredth of the narrowest sampled column length.",
        ),
        (
            "growth",
            f"{title} maximum growth ratio",
            1.2,
            1.001,
            None,
            "Maximum adjacent layer-size change. Automatic matching may use smaller growth, including at the join to the core.",
        ),
        (
            "layers",
            f"{title} inflation cell layers",
            10,
            2,
            2000,
            "Explicit number of growing endwall layers; total spanwise count includes these and the core.",
        ),
        (
            "thickness_mm",
            f"{title} inflation stack thickness [mm]",
            None,
            1e-8,
            None,
            "Total extent along the local physical mesh column. The first layer uses a normal height; the full stack follows that column.",
        ),
    )
)
SETTINGS += (
    (
        "cutoff_resolution",
        "Elements across cut-off trailing edge",
        8,
        0,
        64,
        "Minimum elements along the straight trailing-edge cap. Zero disables the "
        "local treatment. Rounded edges use curvature sizing.",
    ),
)
OPTION_KEYS = tuple(item[0] for item in SETTINGS) + (
    "inflation_enabled",
    "recombine",
    "algorithm",
    "pinch_side",
    "core_quality_optimization",
    "endwall_linked",
    "endwall_hub_mode",
    "endwall_shroud_mode",
    "deformation_method",
)


def options_from_values(values):
    """Keep blank size/extension fields as genuine backend defaults."""
    result = {
        key: value
        for key, value in zip(OPTION_KEYS, values)
        if value is not None and value != ""
    }
    for key in ("inflation_enabled", "recombine", "core_quality_optimization"):
        result[key] = "enabled" in (result.get(key) or [])
    if result.get("algorithm") == "auto":
        result.pop("algorithm")
    result["spanwise_distribution"] = "endwall"
    result["endwall_linked"] = "enabled" in (
        result.get("endwall_linked", ["enabled"]) or []
    )
    for side in ("hub", "shroud"):
        result.setdefault(f"endwall_{side}_mode", "auto")
    return result


def _field(spec):
    key, label, value, minimum, maximum, description = spec
    integer = (
        key
        in {
            "span_layers",
            "profile_points",
            "curvature_elements",
            "smoothing_steps",
            "recombination_algorithm",
        }
        or key.endswith("_layers")
        or key == "cutoff_resolution"
    )
    return html.Div(
        [
            html.Label(
                label,
                htmlFor=f"impeller-mesh-{key}",
                title=description,
                **{"data-tooltip": description},
            ),
            dcc.Input(
                id=f"impeller-mesh-{key}",
                type="number",
                value=value,
                min=minimum,
                max=maximum,
                step=1 if integer else "any",
                debounce=True,
                placeholder="Automatic" if value is None else None,
            ),
        ],
        id=f"impeller-mesh-field-{key}",
        className="impeller-mesh-field",
    )


def _select(key, label, options, value, description):
    return html.Div(
        [
            html.Label(
                label,
                htmlFor=f"impeller-mesh-{key}",
                title=description,
                **{"data-tooltip": description},
            ),
            dcc.Dropdown(
                id=f"impeller-mesh-{key}", options=options, value=value, clearable=False
            ),
        ],
        className="impeller-mesh-field",
        title=description,
    )


def _fields(keys):
    settings = {spec[0]: spec for spec in SETTINGS}
    return [_field(settings[key]) for key in keys]


MESH_SECTIONS = (
    ("reference", "2D options"),
    ("spanwise", "3D options"),
)


def _group(title, children):
    return html.Details(
        [html.Summary(title), html.Div(children, className="impeller-mesh-group-body")],
        open=True,
        className="impeller-mesh-control-group",
    )


def _check(key, label, enabled=True):
    return dcc.Checklist(
        id=f"impeller-mesh-{key}",
        options=[{"label": label, "value": "enabled"}],
        value=["enabled"] if enabled else [],
        className="impeller-mesh-check",
    )


def _advanced(section, children):
    return html.Div(
        [
            html.Button(
                "Show advanced options",
                id=f"impeller-mesh-{section}-advanced-toggle",
                type="button",
                n_clicks=0,
                className="impeller-mesh-advanced-toggle",
                **{
                    "aria-expanded": "false",
                    "aria-controls": f"impeller-mesh-{section}-advanced",
                },
            ),
            html.Div(
                children,
                id=f"impeller-mesh-{section}-advanced",
                hidden=True,
                className="impeller-mesh-advanced-options",
            ),
        ]
    )


def build_sidebar(config=None):
    """Keep every mesh input mounted in the task-based left inspector."""
    reference_advanced = [
        _group(
            "Blade boundary resolution",
            _fields(
                (
                    "surface_size_factor",
                    "profile_points",
                    "cutoff_resolution",
                    "curvature_elements",
                )
            ),
        ),
        _group(
            "Inflation-to-core transition",
            _fields(
                (
                    "clearance_fraction",
                    "outer_normal_aspect_limit",
                )
            ),
        ),
        _group(
            "Reference mesh generation",
            [
                _select(
                    "algorithm",
                    "2D mesh algorithm",
                    [
                        {"label": "Automatic (Gmsh)", "value": "auto"},
                        {"label": "Delaunay (5)", "value": 5},
                        {"label": "Frontal-Delaunay (6)", "value": 6},
                        {"label": "Frontal-Delaunay for quads (8)", "value": 8},
                    ],
                    "auto",
                    "Automatic selects a suitable core algorithm; measured-quality comparison can improve that choice when enabled. An explicit selection fixes the Gmsh algorithm. Recombination is controlled separately.",
                ),
                _check(
                    "core_quality_optimization",
                    "Controlled generation and potential-assisted improvement",
                ),
                *_fields(("smoothing_steps",)),
                _check("recombine", "Recombine triangles into quadrilaterals"),
                *_fields(("recombination_algorithm",)),
            ],
        ),
        _group("Inlet", _fields(("inlet_chords",))),
        _group(
            "Interspace and pinch",
            [
                *_fields(("interspace_length_mm", "pinch_ratio")),
                _select(
                    "pinch_side",
                    "Pinch wall",
                    [
                        {"label": "Shroud moves; hub fixed", "value": "shroud"},
                        {"label": "Both walls symmetrically", "value": "symmetric"},
                        {"label": "Hub moves; shroud fixed", "value": "hub"},
                    ],
                    "shroud",
                    "Choose which wall moves during the pinch. Both walls share the same radial interspace and diffuser lengths.",
                ),
            ],
        ),
        _group("Vaneless diffuser", _fields(("diffuser_length_mm",))),
    ]
    spanwise_advanced = [
        _group(
            "Spanwise deformation",
            [
                _select(
                    "deformation_method",
                    "Deformation method",
                    [
                        {
                            "label": item.label
                            + (" (recommended)" if key == DEFAULT_METHOD else ""),
                            "value": key,
                            "title": item.description,
                        }
                        for key, item in METHODS.items()
                    ],
                    DEFAULT_METHOD,
                    METHODS[DEFAULT_METHOD].description
                    + " All choices use the same meridional correspondence. Hover over a method for its tradeoffs.",
                ),
            ],
        ),
        _group(
            "Endwall inflation extent",
            [
                html.Div(
                    [
                        _select(
                            f"endwall_{side}_mode",
                            title + " inflation extent",
                            [
                                {"label": "Automatic core matching", "value": "auto"},
                                {"label": "Specify layer count", "value": "layers"},
                                {
                                    "label": "Specify stack thickness",
                                    "value": "thickness",
                                },
                            ],
                            "auto",
                            "Choose one definition. The other quantities are derived and reported after meshing.",
                        ),
                        *_fields(
                            (f"endwall_{side}_layers", f"endwall_{side}_thickness_mm")
                        ),
                    ],
                    id=f"impeller-mesh-{side}-extent",
                )
                for side, title in (("hub", "Hub"), ("shroud", "Shroud"))
            ],
        ),
    ]
    panels = [
        [
            _group("Core resolution", _fields(("target_size_mm",))),
            _group(
                "Blade and splitter inflation",
                [
                    _check("inflation_enabled", "Generate wall inflation layers"),
                    *_fields(("first_height_mm", "inflation_growth")),
                ],
            ),
            _advanced("reference", reference_advanced),
        ],
        [
            _group("Spanwise resolution", _fields(("span_layers",))),
            _group(
                "Hub and shroud inflation",
                [
                    _check("endwall_linked", "Use the same settings at hub and shroud"),
                    *_fields(("endwall_hub_first_height_mm", "endwall_hub_growth")),
                    html.Div(
                        _fields(
                            ("endwall_shroud_first_height_mm", "endwall_shroud_growth")
                        ),
                        id="impeller-mesh-shroud-settings",
                        style={"display": "none"},
                    ),
                ],
            ),
            _advanced("spanwise", spanwise_advanced),
        ],
    ]
    return html.Aside(
        [
            html.Div(
                [
                    html.H2("Meshing controls"),
                    dcc.RadioItems(
                        id="impeller-mesh-section",
                        value="reference",
                        options=[
                            {"label": label, "value": key}
                            for key, label in MESH_SECTIONS
                        ],
                        className="impeller-mesh-section-tabs",
                    ),
                ],
                className="impeller-mesh-sidebar-top",
            ),
            html.Div(
                [
                    html.Div(
                        children,
                        id=f"impeller-mesh-section-{key}",
                        style={} if index == 0 else {"display": "none"},
                        className="impeller-mesh-control-panel",
                        **{"role": "region", "aria-label": label},
                    )
                    for index, ((key, label), children) in enumerate(
                        zip(MESH_SECTIONS, panels)
                    )
                ],
                className="impeller-mesh-sidebar-content",
            ),
            html.Div(
                [
                    html.Div(
                        [
                            html.Button(
                                "Generate mesh",
                                id="impeller-mesh-generate",
                                n_clicks=0,
                                className="impeller-primary-button",
                            ),
                            html.Button(
                                "Cancel",
                                id="impeller-mesh-cancel",
                                n_clicks=0,
                                disabled=True,
                            ),
                            html.Button(
                                "Download CGNS mesh ZIP",
                                id="impeller-mesh-download-button",
                                n_clicks=0,
                                disabled=True,
                            ),
                        ],
                        className="impeller-mesh-actions",
                    ),
                    html.Div(
                        "Ready to generate a midspan reference mesh and 3D passage.",
                        id="impeller-mesh-status-text",
                        role="status",
                    ),
                    html.Progress(id="impeller-mesh-progress", value=0, max=100),
                    html.Div(
                        id="impeller-mesh-download-error",
                        role="alert",
                        className="impeller-error",
                    ),
                ],
                className="impeller-mesh-sidebar-footer",
            ),
        ],
        id="impeller-meshing-controls",
        className="td-sidebar td-blade-modeller impeller-sidebar impeller-mesh-settings",
        style={"display": "none"},
    )


def build_layout(config=None, *, include_controls=True):
    """Return a persistent mesh pane; hiding the tab keeps its VTK camera."""
    return html.Div(
        [
            dcc.Store(id="impeller-mesh-job"),
            dcc.Store(id="impeller-mesh-request"),
            dcc.Store(id="impeller-mesh-status"),
            dcc.Store(id="impeller-mesh-current", data=False),
            dcc.Store(id="impeller-mesh-plot-result"),
            dcc.Store(id="impeller-mesh-plot-key"),
            dcc.Store(id="impeller-mesh-inspection-result"),
            dcc.Store(id="impeller-mesh-profile-data", data=empty_scene()),
            dcc.Store(id="impeller-mesh-meridional-data", data=empty_scene()),
            dcc.Store(id="impeller-mesh-render-status"),
            dcc.Interval(id="impeller-mesh-poll", interval=600, disabled=True),
            dcc.Download(id="impeller-mesh-download"),
            *([build_sidebar(config)] if include_controls else []),
            html.Details(
                [
                    html.Summary("Mesh statistics"),
                    html.Pre(
                        id="impeller-mesh-summary", className="impeller-mesh-summary"
                    ),
                ],
                className="impeller-mesh-results td-plot-group",
            ),
            html.Div(
                id="impeller-mesh-plot-message",
                role="status",
                className="impeller-mesh-view-message",
            ),
            html.Div(
                [
                    html.Section(
                        [
                            html.Div(
                                [
                                    html.H2("Meridional mesh"),
                                    html.Button(
                                        "Fit",
                                        id="impeller-mesh-meridional-fit",
                                        type="button",
                                    ),
                                ],
                                className="impeller-plot-heading",
                            ),
                            html.Div(
                                id="impeller-mesh-meridional",
                                className="impeller-native-mesh-plot",
                                style={"height": "440px"},
                            ),
                        ],
                        className="td-plot-group",
                    ),
                    html.Section(
                        [
                            html.Div(
                                [
                                    html.H2("Midspan blade-to-blade mesh"),
                                    html.Button(
                                        "Fit",
                                        id="impeller-mesh-profile-fit",
                                        type="button",
                                    ),
                                    dcc.Dropdown(
                                        id="impeller-mesh-coordinate",
                                        options=[
                                            {
                                                "label": "Conformal distance",
                                                "value": "m_prime",
                                            },
                                            {
                                                "label": "Meridional distance [mm]",
                                                "value": "m",
                                            },
                                            {
                                                "label": "Normalized conformal distance",
                                                "value": "m_prime_normalized",
                                            },
                                            {
                                                "label": "Normalized meridional distance",
                                                "value": "m_normalized",
                                            },
                                        ],
                                        value="m_prime_normalized",
                                        clearable=False,
                                        searchable=False,
                                        className="impeller-mesh-coordinate-selector",
                                    ),
                                ],
                                className="impeller-plot-heading",
                            ),
                            html.Div(
                                id="impeller-mesh-profile",
                                className="impeller-native-mesh-plot",
                                style={"height": "440px"},
                            ),
                        ],
                        className="td-plot-group",
                    ),
                ],
                className="impeller-mesh-plot-grid",
            ),
            html.Section(
                [
                    html.Div(
                        [html.H2("3D passage mesh")], className="impeller-plot-heading"
                    ),
                    vtk.vtk_panel(
                        "mesh",
                        message="Generate a mesh to inspect its surfaces and cells.",
                        extra_controls=_inspection_controls_panel(
                            workbench=True, neighbor_expansion=True
                        ),
                    ),
                ],
                className="td-plot-group impeller-mesh-viewer",
            ),
        ],
        className="impeller-meshing",
    )


def reference_available(status):
    status = status or {}
    manifest = status.get("manifest", {})
    return bool(
        status.get("reference_available")
        or manifest.get("reference_summary")
        or manifest.get("stage") in {"reference", "volume"}
        or status.get("state") == "complete"
    )


def volume_available(status):
    status = status or {}
    return status.get("state") == "complete" and status.get("manifest", {}).get(
        "stage"
    ) in {None, "volume"}


def reference_message(status):
    """Describe the retained reference separately from the volume outcome."""
    if not reference_available(status) or volume_available(status):
        return ""
    if (status or {}).get("state") == "failed":
        return "2D reference mesh retained. 3D generation failed: " + status.get(
            "message", "Mesh validation failed."
        )
    return "2D reference mesh is ready. The 3D volume is still being generated."


def summary_text(status):
    """Summarize actual artifact counts and quality without CFD claims."""
    manifest = (status or {}).get("manifest", {})
    summary = (status or {}).get("summary") or manifest.get("summary", {})
    reference = manifest.get("reference_summary", {})
    counts = []
    cutoff = reference.get("core_transition", {}).get("cutoff_transition")
    if cutoff:
        if "by_wall" in cutoff:
            for name, cap in cutoff["by_wall"].items():
                counts.append(
                    f"{name.replace('_', ' ').title()} cap elements: {cap['cap_elements']}"
                )
        elif "features" in cutoff:
            for name, cap in cutoff["features"].items():
                counts.append(
                    f"{name.replace('_', ' ').title()} cap elements: {cap['cap_elements']}"
                )
        else:
            counts.append(f"Trailing-edge cap elements: {cutoff['cap_elements']}")
    deformation = manifest.get("deformation", {})
    if deformation.get("method"):
        counts.append("Spanwise deformation: " + deformation["method"])
    endwall = summary.get("endwall_inflation", {})
    if endwall:
        counts.append(f"Spanwise cell layers: {endwall['total_layers']:,}")
        for side in ("hub", "shroud"):
            height = endwall.get(
                "first_cell_normal_height_mm", endwall["first_normal_height_mm"]
            )[side]
            counts.append(
                f"{side.title()} first normal height: {height['min']:.4g}–{height['max']:.4g} mm"
            )
            region = endwall.get("regions", {}).get(side)
            if region:
                layers, stack = region["layers"], region["stack_path_thickness_mm"]
                counts.append(
                    f"{side.title()} inflation: {layers['min']:.0f}–{layers['max']:.0f} layers, {stack['min']:.4g}–{stack['max']:.4g} mm along columns"
                )
        counts.append(
            f"Maximum measured spanwise edge ratio: {endwall['maximum_mesh_edge_height_ratio']:.4g}"
        )
    for key, label in (
        ("section_nodes", "2D nodes"),
        ("section_cells", "2D cells"),
        ("volume_nodes", "3D nodes"),
        ("cells", "3D cells"),
    ):
        value = (
            reference.get(key, summary.get(key))
            if key.startswith("section_")
            else summary.get(key)
        )
        if value is not None:
            if isinstance(value, dict):
                value = sum(value.values())
            counts.append(f"{label}: {value:,}")
    if "quadrilateral_fraction" in reference:
        counts.append(
            f"2D quadrilaterals: {100 * reference['quadrilateral_fraction']:.1f}%"
        )
    boundary_counts = reference.get("boundary_counts", {})
    blade_samples = sum(
        value
        for name, value in boundary_counts.items()
        if "blade" in name or "splitter" in name
    )
    if blade_samples:
        counts.append(f"Blade boundary elements: {blade_samples:,}")
    resolved = manifest.get("metadata", {}).get("resolved_controls", {})
    requested = resolved.get("inputs", {})
    for key, label in (
        ("target_size", "Target core size"),
        ("first_height", "First inflation height"),
    ):
        if key in requested:
            counts.append(f"{label}: {requested[key]:.4g} mm")
    if "effective_growth_ratio" in resolved:
        counts.append(
            f"Effective inflation growth: {resolved['effective_growth_ratio']:.4g}"
        )
    nominal = resolved.get("nominal_profile", {})
    if "stack_thickness" in nominal:
        counts.append(f"Derived inflation stack: {nominal['stack_thickness']:.4g} mm")
    inflation = reference.get("inflation_profile", {})
    if inflation.get("enabled"):
        counts.append(f"Inflation layers: {inflation.get('layers', 0)}")
    quality = summary.get("quality", {})
    if "min_sicn" in quality:
        counts.append(
            f"Minimum signed inverse condition number: {quality['min_sicn']:.4g}"
        )
    for key, label in (
        ("max_skewness", "Maximum skewness"),
        ("min_orthogonality", "Minimum orthogonality"),
        ("max_aspect_ratio", "Maximum aspect ratio"),
    ):
        if key in quality:
            counts.append(f"{label}: {quality[key]:.4g}")
    metrics = manifest.get("report", {}).get("metrics", {})
    for key, side, label in (
        ("skewness", "max", "Maximum skewness"),
        ("orthogonality", "min", "Minimum orthogonality"),
        ("aspect_ratio", "max", "Maximum edge aspect ratio"),
        ("neighbor_volume_ratio", "max", "Maximum neighbor volume ratio"),
    ):
        if side in metrics.get(key, {}):
            counts.append(f"{label}: {metrics[key][side]:.4g}")
    if "elapsed_s" in manifest:
        counts.append(f"Generation: {manifest['elapsed_s']:.2f} s")
    return "   ·   ".join(counts)


def register_inspection_callbacks(app, resolve_directory):
    """Register shared VTK controls plus read-only saved-artifact inspection."""
    register_vtk_assets(app)
    vtk.register_vtk_callbacks(app, panes=("mesh",))

    @app.callback(
        Output("impeller-mesh-shroud-settings", "style"),
        Output("impeller-mesh-shroud-extent", "style"),
        *[
            Output(f"impeller-mesh-field-endwall_{side}_{field}", "style")
            for side in ("hub", "shroud")
            for field in ("layers", "thickness_mm")
        ],
        Input("impeller-mesh-endwall_linked", "value"),
        Input("impeller-mesh-endwall_hub_mode", "value"),
        Input("impeller-mesh-endwall_shroud_mode", "value"),
    )
    def endwall_visibility(linked, hub, shroud):
        display = {"display": "none"} if "enabled" in (linked or []) else {}
        return (
            display,
            display,
            *[
                {} if mode == desired else {"display": "none"}
                for mode in (hub, shroud)
                for desired in ("layers", "thickness")
            ],
        )

    app.clientside_callback(
        ClientsideFunction(
            namespace="impellerMeshViews", function_name="renderMeshPlots"
        ),
        Output("impeller-mesh-render-status", "data"),
        Input("impeller-mesh-profile-data", "data"),
        Input("impeller-mesh-meridional-data", "data"),
    )
    option_states = [State(f"impeller-mesh-{key}", "value") for key in OPTION_KEYS]
    option_inputs = [Input(f"impeller-mesh-{key}", "value") for key in OPTION_KEYS]

    def identity(handle, accepted, revision, values):
        return {
            "job_id": (handle or {}).get("id"),
            "job_fingerprint": (handle or {}).get("fingerprint"),
            "geometry_fingerprint": (handle or {}).get("geometry_fingerprint"),
            "revision": revision,
            "option_values": list(values),
        }

    app.clientside_callback(
        ClientsideFunction(namespace="impellerMeshViews", function_name="plots"),
        Output("impeller-mesh-profile-data", "data"),
        Output("impeller-mesh-meridional-data", "data"),
        Output("impeller-mesh-plot-message", "children"),
        Output("impeller-mesh-summary", "children"),
        Input("impeller-mesh-plot-result", "data"),
        Input("impeller-mesh-job", "data"),
        Input("impeller-mesh-current", "data"),
        Input("impeller-accepted", "data"),
        Input("impeller-revision", "data"),
        Input("impeller-mesh-coordinate", "value"),
        *option_inputs,
        State("impeller-mesh-profile-data", "data"),
        State("impeller-mesh-meridional-data", "data"),
        State("impeller-mesh-plot-message", "children"),
        State("impeller-mesh-summary", "children"),
    )
    app.clientside_callback(
        ClientsideFunction(namespace="impellerMeshViews", function_name="inspection"),
        Output("mesh-vtk-data", "data"),
        Output("mesh_inspection_message", "children"),
        Input("impeller-mesh-inspection-result", "data"),
        Input("impeller-mesh-job", "data"),
        Input("impeller-mesh-current", "data"),
        Input("impeller-accepted", "data"),
        Input("impeller-revision", "data"),
        Input("mesh_view", "value"),
        Input("mesh_metric", "value"),
        Input("mesh_axis", "value"),
        Input("mesh_fraction", "value"),
        Input("mesh_layer", "value"),
        Input("mesh_worst_count", "value"),
        Input("mesh_threshold", "value"),
        *option_inputs,
        State("mesh-vtk-data", "data"),
        State("mesh_inspection_message", "children"),
    )

    @app.callback(
        Output("impeller-mesh-plot-result", "data"),
        Output("impeller-mesh-plot-key", "data"),
        Input("impeller-mesh-job", "data"),
        Input("impeller-mesh-status", "data"),
        Input("impeller-mesh-current", "data"),
        Input("impeller-mesh-coordinate", "value"),
        Input("impeller-accepted", "data"),
        State("impeller-revision", "data"),
        State("impeller-mesh-plot-key", "data"),
        *option_states,
    )
    def show_mesh(
        handle,
        status,
        current,
        coordinate,
        accepted,
        revision,
        previous_key=None,
        *values,
    ):
        if not handle:
            # The client already clears unavailable/stale plots on acceptance.
            raise PreventUpdate
        packet = identity(handle, accepted, revision, values) | {
            "coordinate": coordinate
        }
        # A job's published reference topology is immutable. Polling volume
        # progress must not copy/serialize it again while only fractions change.
        # Keep this small signature in the browser, never the previous scene.
        key = {
            **packet,
            "accepted_fingerprint": (accepted or {}).get("fingerprint"),
            "current": bool(current),
            "reference_available": reference_available(status),
            "state": (status or {}).get("state"),
            "message": reference_message(status),
            "summary": summary_text(status),
        }
        if key == previous_key:
            raise PreventUpdate
        if not handle or not reference_available(status) or not current:
            return packet, key
        try:
            profile, meridional = mesh_scenes(resolve_directory(handle), coordinate)
            return (
                packet
                | {
                    "profile": profile,
                    "meridional": meridional,
                    "message": " ".join(
                        filter(
                            None, (reference_message(status), meridional.get("error"))
                        )
                    ),
                    "summary": summary_text(status),
                },
                key,
            )
        except Exception as error:
            message = f"Could not display the saved 2D mesh: {error}"
            return (
                packet
                | {
                    "profile": empty_scene(),
                    "meridional": empty_scene(),
                    "message": message,
                    "summary": summary_text(status),
                },
                previous_key,
            )

    @app.callback(
        Output("mesh_axis", "disabled"),
        Output("mesh_fraction", "disabled"),
        Output("mesh_layer", "disabled"),
        Output("mesh_worst_count", "disabled"),
        Output("mesh_threshold", "disabled"),
        Output("mesh_metric", "disabled"),
        Input("mesh_view", "value"),
        Input("impeller-mesh-status", "data"),
        Input("impeller-mesh-current", "data"),
    )
    def enable_inspection(mode, status, current):
        if not current or not volume_available(status):
            return (True,) * 6
        return (
            mode != "slice",
            mode != "slice",
            mode != "layer",
            mode != "worst",
            mode != "threshold",
            mode == "surface",
        )

    @app.callback(
        Output("mesh_threshold", "min"),
        Output("mesh_threshold", "max"),
        Output("mesh_threshold", "value"),
        Input("mesh_metric", "value"),
    )
    def threshold_range(metric):
        return (
            (1, None, 10)
            if metric in ("aspect_ratio", "neighbor_volume_ratio")
            else (0, 1, 0.2 if metric == "orthogonality" else 0.8)
        )

    @app.callback(
        Output("mesh_layer", "max"),
        Input("impeller-mesh-job", "data"),
        Input("impeller-mesh-status", "data"),
        Input("impeller-mesh-current", "data"),
    )
    def layer_limit(handle, status, current):
        if handle and current and volume_available(status):
            try:
                from turbodash.meshing.kernel.meshing.inspection import inspection_info

                return inspection_info(resolve_directory(handle))["layer_count"]
            except (OSError, ValueError):
                return None
        return None

    @app.callback(
        Output("impeller-mesh-inspection-result", "data"),
        Input("impeller-mesh-job", "data"),
        Input("impeller-mesh-status", "data"),
        Input("impeller-mesh-current", "data"),
        Input("mesh_view", "value"),
        Input("mesh_metric", "value"),
        Input("mesh_axis", "value"),
        Input("mesh_fraction", "value"),
        Input("mesh_layer", "value"),
        Input("mesh_worst_count", "value"),
        Input("mesh_threshold", "value"),
        Input("impeller-accepted", "data"),
        State("impeller-revision", "data"),
        *option_states,
    )
    def inspect(
        handle,
        status,
        current,
        mode,
        metric,
        axis,
        fraction,
        layer,
        count,
        threshold,
        accepted,
        revision,
        *values,
    ):
        if not handle:
            # Accepted/revision also drive the client-side stale-view guard.
            raise PreventUpdate
        packet = identity(handle, accepted, revision, values) | {
            "inspection_options": [
                mode,
                metric,
                axis,
                fraction,
                layer,
                count,
                threshold,
            ]
        }
        if not handle or not volume_available(status) or not current:
            if handle and current and reference_available(status):
                message = reference_message(status)
                return packet | {"viewer": vtk.empty_data(message), "message": message}
            return packet
        try:
            directory = resolve_directory(handle)
            options = {"metric": metric}
            if mode == "slice":
                options.update(axis=axis, fraction=float(fraction) / 100)
            elif mode == "layer":
                options["layer"] = layer
            elif mode == "worst":
                options["n"] = count
            elif mode == "threshold":
                options["threshold"] = threshold
            payload = inspect_mesh(directory, mode=mode, **options)
            context = (
                inspect_mesh(directory, mode="surface") if mode != "surface" else None
            )
            metadata = json.loads(
                (Path(directory) / "geometry_metadata.json").read_text(encoding="utf-8")
            )
            # A two-wall passage has substantially more real boundary cells
            # than the turbine viewer's budget. Keep the complete dataset and
            # bound display copies; never decimate saved mesh connectivity.
            data = vtk.mesh_data(
                payload, geometry=context, metadata=metadata, triangle_limit=1_000_000
            )
            for row in data["rows"]:
                row["label"] = "Impeller passage"
            details = payload.get("details", [])
            table = (
                html.Table(
                    [
                        html.Thead(
                            html.Tr(
                                [
                                    html.Th("Cell ID"),
                                    html.Th(payload.get("metric_label", "Quality")),
                                ]
                            )
                        ),
                        html.Tbody(
                            [
                                html.Tr(
                                    [
                                        html.Td(item["cell_id"]),
                                        html.Td(f"{item['value']:.5g}"),
                                    ]
                                )
                                for item in details[:10]
                            ]
                        ),
                    ],
                    className="impeller-mesh-cell-table",
                )
                if details
                else None
            )
            selected = (
                f"Selected cells: {payload['selected_count']}. "
                if "selected_count" in payload
                else ""
            )
            return packet | {
                "viewer": data,
                "message": html.Div(
                    [html.P(selected + payload.get("note", "")), table]
                ),
            }
        except Exception as error:
            message = f"Could not inspect the saved mesh: {error}"
            return packet | {"viewer": vtk.empty_data(message), "message": message}
