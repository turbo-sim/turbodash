"""Impeller mesh controls and views using the shared TurboMoC renderer.

This module owns presentation and inspection only. Gmsh and the spanwise mesh
mapping run in the independent mesh worker. Changing a viewing control reads
the saved artifact and never starts mesh generation.
"""

from __future__ import annotations

from functools import lru_cache
import json
from pathlib import Path

import numpy as np
import plotly.graph_objects as go
from dash import ClientsideFunction, Input, Output, State, dcc, html
from dash.exceptions import PreventUpdate

from turbodash.apps.shared.components.meshing import _inspection_controls_panel
from turbodash.meshing.turbomoc import inspect_mesh
from turbodash.visualization import vtk
from turbodash.visualization.vtk_assets import register_vtk_assets

from .plots import GRAPH_CONFIG

SETTINGS = (
    (
        "blade_size_mm",
        "Blade element size [mm]",
        None,
        1e-6,
        None,
        "Target element size along the blade in reference-chart millimetres (Rref times m′ and θ). The physical spacing changes with local radius. Blank uses a size based on the channel dimensions.",
    ),
    (
        "domain_size_mm",
        "Passage element size [mm]",
        None,
        1e-6,
        None,
        "Target size away from the blade in reference-chart millimetres. It must be at least the blade element size. Blank uses the dimension-based default.",
    ),
    (
        "span_layers",
        "Spanwise layers",
        25,
        2,
        200,
        "Number of volume-cell layers between hub and shroud. The same 2D topology is deformed at every span station.",
    ),
    (
        "span_stretch",
        "Spanwise stretching",
        1.5,
        0,
        8,
        "Clustering of spanwise stations near the hub and shroud. Zero gives uniform spacing in the span parameter.",
    ),
    (
        "profile_points",
        "Blade boundary samples",
        601,
        101,
        3001,
        "Samples used to represent the rounded blade boundary for Gmsh. This does not change the geometry parametrization.",
    ),
    (
        "inlet_chords",
        "Inlet extension / chord",
        None,
        1e-6,
        10,
        "Length of the inlet flow-domain extension in conformal chord units. Blank uses the mesh adapter default.",
    ),
    (
        "interspace_length_mm",
        "Interspace radial length [mm]",
        None,
        0,
        None,
        "Radial distance from the common channel outlet to the start of the constant-width vaneless diffuser. Hub and shroud share the same interface radius. Blank uses the dimension-based default.",
    ),
    (
        "pinch_ratio",
        "Pinched width / outlet width",
        1.0,
        1e-6,
        1.0,
        "Channel width at the end of the interspace divided by the original outlet width. One keeps the width unchanged; smaller values pinch the channel smoothly over the interspace.",
    ),
    (
        "diffuser_length_mm",
        "Vaneless diffuser radial length [mm]",
        None,
        0,
        None,
        "Radial length of the constant-width vaneless diffuser after the interspace. Both walls end at the same outlet radius, independent of their blade chord lengths.",
    ),
    (
        "first_height_mm",
        "First inflation layer [mm]",
        None,
        1e-8,
        None,
        "Height of the first blade-normal layer in midspan reference-chart millimetres. Blank uses the dimension-based default. This is not a prescribed 3D wall-normal height.",
    ),
    (
        "inflation_thickness_mm",
        "Inflation thickness [mm]",
        None,
        1e-8,
        None,
        "Total thickness of the blade inflation stack in reference-chart millimetres; it must be at least the first-layer height.",
    ),
    (
        "inflation_growth",
        "Inflation growth ratio",
        1.2,
        1.001,
        3,
        "Ratio between successive inflation-layer heights. Used only when blade inflation is enabled.",
    ),
    (
        "curvature_elements",
        "Elements per full curvature circle",
        30,
        0,
        1000,
        "Gmsh curvature-based refinement control shared with TurboMoC. Larger values resolve curved boundaries more finely; zero disables this sizing constraint.",
    ),
    (
        "smoothing_steps",
        "Smoothing steps",
        5,
        0,
        100,
        "Number of Gmsh smoothing steps applied to the reference mesh, using the same control as TurboMoC.",
    ),
    (
        "recombination_algorithm",
        "Recombination algorithm",
        1,
        0,
        3,
        "Gmsh recombination method: 0 simple, 1 Blossom, 2 simple full-quad, 3 Blossom full-quad. TurboMoC uses Blossom (1).",
    ),
)
OPTION_KEYS = tuple(item[0] for item in SETTINGS) + (
    "inflation_enabled",
    "recombine",
    "algorithm",
    "pinch_side",
)


def options_from_values(values):
    """Keep blank size/extension fields as genuine backend defaults."""
    result = {
        key: value
        for key, value in zip(OPTION_KEYS, values)
        if value is not None and value != ""
    }
    for key in ("inflation_enabled", "recombine"):
        result[key] = "enabled" in (result.get(key) or [])
    if result.get("algorithm") == "auto":
        result.pop("algorithm")
    return result


def _field(spec):
    key, label, value, minimum, maximum, description = spec
    integer = key in {
        "span_layers",
        "profile_points",
        "curvature_elements",
        "smoothing_steps",
        "recombination_algorithm",
    }
    return html.Div(
        [
            html.Label(
                label, htmlFor=f"impeller-mesh-{key}", **{"data-tooltip": description}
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
        className="impeller-mesh-field",
    )


def _plot_fonts(figure):
    """Use the workbench font consistently in mesh inspection charts."""
    font = {"family": "Segoe UI, Arial, sans-serif", "size": 15, "color": "#000"}
    figure.update_layout(font=font, legend={"font": font})
    figure.update_xaxes(title_font={**font, "size": 18}, tickfont=font, automargin=True)
    figure.update_yaxes(title_font={**font, "size": 18}, tickfont=font, automargin=True)
    figure.update_annotations(font=font)
    return figure


def empty_figure(message="Generate a mesh to show the saved mesh cells."):
    """Retain the 2D WebGL context while a job is pending or stale."""
    figure = go.Figure(go.Scattergl(x=[], y=[], mode="lines", showlegend=False))
    figure.update_layout(
        template="plotly_white",
        height=440,
        margin={"l": 60, "r": 20, "t": 20, "b": 55},
        annotations=[
            {
                "text": message,
                "showarrow": False,
                "xref": "paper",
                "yref": "paper",
                "x": 0.5,
                "y": 0.5,
            }
        ],
        xaxis={"visible": False},
        yaxis={"visible": False},
    )
    return _plot_fonts(figure)


def _select(key, label, options, value, description):
    return html.Div(
        [
            html.Label(
                label, htmlFor=f"impeller-mesh-{key}", **{"data-tooltip": description}
            ),
            dcc.Dropdown(
                id=f"impeller-mesh-{key}", options=options, value=value, clearable=False
            ),
        ],
        className="impeller-mesh-field",
    )


def _fields(keys):
    settings = {spec[0]: spec for spec in SETTINGS}
    return [_field(settings[key]) for key in keys]


def build_layout(config=None):
    """Return a persistent mesh pane; hiding the tab keeps its VTK camera."""
    return html.Div(
        [
            dcc.Store(id="impeller-mesh-job"),
            dcc.Store(id="impeller-mesh-request"),
            dcc.Store(id="impeller-mesh-status"),
            dcc.Store(id="impeller-mesh-current", data=False),
            dcc.Store(id="impeller-mesh-plot-result"),
            dcc.Store(id="impeller-mesh-inspection-result"),
            dcc.Interval(id="impeller-mesh-poll", interval=600, disabled=True),
            dcc.Download(id="impeller-mesh-download"),
            html.Section(
                [
                    html.Div(
                        [
                            html.Div(
                                [
                                    html.Div(
                                        "PASSAGE MESH", className="impeller-eyebrow"
                                    ),
                                    html.H1("Mesh the impeller passage"),
                                    html.P(
                                        "Build the 2D mesh at midspan, then deform and sweep it between the actual hub and shroud blade sections.",
                                        className="impeller-subtitle",
                                    ),
                                ]
                            ),
                        ],
                        className="impeller-heading",
                    ),
                    html.Div(
                        [_field(spec) for spec in SETTINGS[:4]],
                        className="impeller-mesh-fields",
                    ),
                    html.Section(
                        [
                            html.H3("Interspace and vaneless diffuser"),
                            html.Div(
                                [
                                    *_fields(
                                        (
                                            "interspace_length_mm",
                                            "pinch_ratio",
                                            "diffuser_length_mm",
                                        )
                                    ),
                                    _select(
                                        "pinch_side",
                                        "Pinch wall",
                                        [
                                            {
                                                "label": "Shroud moves; hub fixed",
                                                "value": "shroud",
                                            },
                                            {
                                                "label": "Both walls symmetrically",
                                                "value": "symmetric",
                                            },
                                            {
                                                "label": "Hub moves; shroud fixed",
                                                "value": "hub",
                                            },
                                        ],
                                        "shroud",
                                        "Choose which wall moves during the pinch. By default, the shroud approaches the fixed hub. Both walls share the same radial interspace and diffuser lengths.",
                                    ),
                                ],
                                className="impeller-mesh-fields",
                            ),
                        ],
                        className="impeller-mesh-setting-group",
                    ),
                    html.Section(
                        [
                            html.H3("Blade inflation"),
                            dcc.Checklist(
                                id="impeller-mesh-inflation_enabled",
                                options=[
                                    {
                                        "label": "Blade inflation layers",
                                        "value": "enabled",
                                    }
                                ],
                                value=["enabled"],
                            ),
                            html.Div(
                                _fields(
                                    (
                                        "first_height_mm",
                                        "inflation_thickness_mm",
                                        "inflation_growth",
                                    )
                                ),
                                className="impeller-mesh-fields",
                            ),
                        ],
                        className="impeller-mesh-setting-group",
                    ),
                    html.Details(
                        [
                            html.Summary("Reference mesh algorithm and sampling"),
                            html.Div(
                                [
                                    *_fields(
                                        (
                                            "profile_points",
                                            "inlet_chords",
                                            "curvature_elements",
                                            "smoothing_steps",
                                            "recombination_algorithm",
                                        )
                                    ),
                                    _select(
                                        "algorithm",
                                        "2D mesh algorithm",
                                        [
                                            {
                                                "label": "Automatic (TurboMoC)",
                                                "value": "auto",
                                            },
                                            {
                                                "label": "Frontal-Delaunay (6)",
                                                "value": 6,
                                            },
                                            {
                                                "label": "Frontal-Delaunay for quads (8)",
                                                "value": 8,
                                            },
                                        ],
                                        "auto",
                                        "Automatic selects TurboMoC's Frontal-Delaunay algorithm with inflation and its quad-oriented algorithm without inflation. Recombination is controlled separately.",
                                    ),
                                ],
                                className="impeller-mesh-fields",
                            ),
                            dcc.Checklist(
                                id="impeller-mesh-recombine",
                                options=[
                                    {
                                        "label": "Recombine triangles into quadrilaterals",
                                        "value": "enabled",
                                    }
                                ],
                                value=["enabled"],
                            ),
                        ],
                        className="impeller-mesh-advanced",
                    ),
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
                                "Download mesh ZIP",
                                id="impeller-mesh-download-button",
                                n_clicks=0,
                                disabled=True,
                            ),
                            html.Div(
                                "Ready to generate a midspan reference mesh and 3D passage.",
                                id="impeller-mesh-status-text",
                                role="status",
                            ),
                        ],
                        className="impeller-mesh-actions",
                    ),
                    html.Progress(id="impeller-mesh-progress", value=0, max=100),
                    html.Div(
                        id="impeller-mesh-download-error",
                        role="alert",
                        className="impeller-error",
                    ),
                    html.Pre(
                        id="impeller-mesh-summary", className="impeller-mesh-summary"
                    ),
                ],
                className="td-plot-group impeller-mesh-settings",
            ),
            html.Div(
                id="impeller-mesh-plot-message",
                role="status",
                className="td-blade-caption",
            ),
            html.Div(
                [
                    html.Section(
                        [
                            html.Div(
                                [html.H2("Meridional mesh")],
                                className="impeller-plot-heading",
                            ),
                            dcc.Graph(
                                id="impeller-mesh-meridional",
                                figure=empty_figure(),
                                config=GRAPH_CONFIG,
                                responsive=True,
                                style={"height": "440px"},
                            ),
                            html.P(
                                "Projection of the reference mesh stations through the prescribed channel and span layers. Available before the 3D volume is generated. Axial z and radius r are in millimetres.",
                                className="td-blade-caption impeller-plot-caption",
                            ),
                        ],
                        className="td-plot-group",
                    ),
                    html.Section(
                        [
                            html.Div(
                                [
                                    html.H2("Midspan blade-to-blade mesh"),
                                    dcc.RadioItems(
                                        id="impeller-mesh-coordinate",
                                        options=[
                                            {"label": "m′", "value": "m_prime"},
                                            {"label": "m [mm]", "value": "m"},
                                            {
                                                "label": "m′/m′tot",
                                                "value": "m_prime_normalized",
                                            },
                                            {
                                                "label": "m/mtot",
                                                "value": "m_normalized",
                                            },
                                        ],
                                        value="m_prime_normalized",
                                        inline=True,
                                        className="impeller-segmented impeller-coordinate-selector",
                                    ),
                                ],
                                className="impeller-plot-heading",
                            ),
                            dcc.Graph(
                                id="impeller-mesh-profile",
                                figure=empty_figure(),
                                config=GRAPH_CONFIG,
                                responsive=True,
                                style={"height": "440px"},
                            ),
                            html.P(
                                "Actual 2D mesh edges at 50% span in the conformal m′–θ plane. The leading edge defines m′ = 0; inlet and outlet extensions are included.",
                                className="td-blade-caption impeller-plot-caption",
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
                        extra_controls=_inspection_controls_panel(workbench=True),
                    ),
                ],
                className="td-plot-group impeller-mesh-viewer",
            ),
        ],
        className="impeller-meshing",
    )


@lru_cache(maxsize=2)
def _saved_figures(directory, signature):
    """Reuse TurboMoC edge extraction and meridional projection without Gmsh."""
    from turbodash.geometry.impeller.meshing import load_section
    from turbo_moc.app.plots import section_mesh_figure, meridional_figure

    directory = Path(directory)
    section, design = load_section(directory)
    configuration = json.loads(
        (directory / "mesh_configuration.json").read_text(encoding="utf-8")
    )
    reference = section_mesh_figure(section, design, edge_width=0.55)
    prime_chord = float(design.meridional_channel.prime_chord(0.5))
    section_mapping = design.geometry.mapping.section(0.5)
    meridional_chord = float(section_mapping.physical_distance(1.0)) * 1000
    physical_coordinates = []
    # TurboMoC's chart is (clockwise theta, negative mprime). Keep the
    # impeller app's mathematical theta and downstream-positive convention.
    for trace in reference.data:
        clockwise, negative_prime = np.asarray(trace.x, dtype=float), np.asarray(
            trace.y, dtype=float
        )
        trace.x, trace.y = -negative_prime, -clockwise
        prime = np.asarray(trace.x)
        finite = np.isfinite(prime)
        physical = np.full(prime.shape, np.nan)
        if hasattr(design.meridional_channel, "physical_distance_from_prime"):
            physical[finite] = design.meridional_channel.physical_distance_from_prime(
                prime[finite], 0.5
            )
        else:
            physical[finite] = 1000 * section_mapping.physical_distance(
                section_mapping.u_from_prime(prime[finite])
            )
        physical_coordinates.append(physical)
        if trace.name == "cell edges":
            trace.line.color = "#698a99"
    reference.update_layout(
        height=440,
        margin={"l": 60, "r": 20, "t": 20, "b": 55},
        xaxis_title="Conformal distance m′ [−]",
        yaxis_title="θ [rad]",
        meta={
            "coordinate_kind": "m_prime",
            "span_fraction": 0.5,
            "prime_chord": prime_chord,
            "section_nodes": len(section["xy"]),
            "section_cells": sum(len(cells) for cells in section["cells"].values()),
        },
    )
    reference.update_xaxes(visible=True, tickformat=".3g", autorange=True)
    reference.update_yaxes(visible=True, tickformat=".3g", autorange=True)
    try:
        meridional, grid = meridional_figure(
            design, configuration["mesh"]["numerics"], section, edge_width=0.55
        )
    except Exception as error:
        # A bad spanwise channel cannot erase the successfully generated
        # midspan reference. Each view reports its own available stage.
        meridional, grid = (
            empty_figure(f"Meridional projection unavailable: {error}"),
            {},
        )
    meridional.update_layout(
        height=440,
        margin={"l": 60, "r": 20, "t": 20, "b": 55},
        xaxis_title="Axial z [mm]",
        yaxis_title="Radius r [mm]",
        meta={
            key: grid.get(key)
            for key in (
                "basis",
                "coordinate_basis",
                "span_layers",
                "streamwise_stations",
            )
        },
    )
    for trace in meridional.data:
        if trace.name in {"Hub", "Shroud"}:
            trace.line.update(
                color="#176b89" if trace.name == "Hub" else "#d16b27",
                width=1.8,
                dash="solid",
            )
    if grid and hasattr(design.meridional_channel, "domain_interfaces"):
        interfaces = design.meridional_channel.domain_interfaces()
        for trace in meridional.data:
            trace.showlegend = trace.name in {"Hub", "Shroud"}
        for interface, color in zip(interfaces, ("#6c7d88", "#937448", "#4f846c")):
            points = np.asarray(interface["points"], dtype=float)
            meridional.add_trace(
                go.Scatter(
                    x=points[:, 0],
                    y=points[:, 1],
                    mode="lines+markers",
                    name=interface["name"],
                    line={"color": color, "width": 2},
                    marker={"size": 4},
                    hovertemplate=interface["name"]
                    + "<br>z=%{x:.4g} mm<br>r=%{y:.4g} mm<extra></extra>",
                    showlegend=True,
                )
            )
        meridional.update_layout(
            meta={**meridional.layout.meta, "domain_interfaces": interfaces},
            showlegend=True,
            legend={
                "orientation": "h",
                "x": 0,
                "y": 1.12,
                "yanchor": "bottom",
                "font": {"size": 10},
            },
            margin={"l": 60, "r": 20, "t": 65, "b": 55},
        )
    return (
        reference.to_dict(),
        meridional.to_dict(),
        physical_coordinates,
        meridional_chord,
    )


def mesh_figures(directory, coordinate="m_prime_normalized"):
    """Return independent figures, with the normalized conformal default."""
    directory = Path(directory).resolve()
    # The reference mesh is usable before volume generation and survives a
    # later deformation failure. Its plots must not depend on volume files.
    signature = (directory / "reference_mesh.npz").stat().st_mtime_ns
    raw, meridional, physical, meridional_chord = _saved_figures(
        str(directory), signature
    )
    reference = go.Figure(raw)
    labels = {
        "m_prime": "Conformal distance m′ [−]",
        "m": "Meridional distance m [mm]",
        "m_prime_normalized": "Normalized conformal distance m′/m′tot [−]",
        "m_normalized": "Normalized meridional distance m/mtot [−]",
    }
    coordinate = coordinate if coordinate in labels else "m_prime_normalized"
    for index, trace in enumerate(reference.data):
        if coordinate == "m_prime_normalized":
            trace.x = (
                np.asarray(trace.x, dtype=float) / reference.layout.meta["prime_chord"]
            )
        elif coordinate in {"m", "m_normalized"}:
            trace.x = physical[index] / (
                meridional_chord if coordinate == "m_normalized" else 1.0
            )
    reference.update_xaxes(title_text=labels[coordinate])
    reference.update_yaxes(scaleanchor="x" if coordinate == "m_prime" else None)
    reference.update_layout(
        uirevision=f"{directory.name}-{coordinate}",
        meta={**reference.layout.meta, "coordinate_kind": coordinate},
    )
    return _plot_fonts(reference), _plot_fonts(go.Figure(meridional))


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
    option_states = [State(f"impeller-mesh-{key}", "value") for key in OPTION_KEYS]
    option_inputs = [Input(f"impeller-mesh-{key}", "value") for key in OPTION_KEYS]

    def identity(handle, accepted, revision, values):
        return {
            "job_fingerprint": (handle or {}).get("fingerprint"),
            "geometry_fingerprint": (handle or {}).get("geometry_fingerprint"),
            "revision": revision,
            "option_values": list(values),
        }

    app.clientside_callback(
        ClientsideFunction(namespace="impellerMeshViews", function_name="plots"),
        Output("impeller-mesh-profile", "figure"),
        Output("impeller-mesh-meridional", "figure"),
        Output("impeller-mesh-plot-message", "children"),
        Output("impeller-mesh-summary", "children"),
        Input("impeller-mesh-plot-result", "data"),
        Input("impeller-mesh-job", "data"),
        Input("impeller-mesh-current", "data"),
        Input("impeller-accepted", "data"),
        Input("impeller-revision", "data"),
        Input("impeller-mesh-coordinate", "value"),
        *option_inputs,
        State("impeller-mesh-profile", "figure"),
        State("impeller-mesh-meridional", "figure"),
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
        Input("impeller-mesh-job", "data"),
        Input("impeller-mesh-status", "data"),
        Input("impeller-mesh-current", "data"),
        Input("impeller-mesh-coordinate", "value"),
        Input("impeller-accepted", "data"),
        State("impeller-revision", "data"),
        *option_states,
    )
    def show_mesh(handle, status, current, coordinate, accepted, revision, *values):
        if not handle:
            # The client already clears unavailable/stale plots on acceptance.
            raise PreventUpdate
        packet = identity(handle, accepted, revision, values) | {
            "coordinate": coordinate
        }
        if not handle or not reference_available(status) or not current:
            return packet
        try:
            profile, meridional = mesh_figures(resolve_directory(handle), coordinate)
            return packet | {
                "profile": profile,
                "meridional": meridional,
                "message": reference_message(status),
                "summary": summary_text(status),
            }
        except Exception as error:
            message = f"Could not display the saved 2D mesh: {error}"
            return packet | {
                "profile": empty_figure(message),
                "meridional": empty_figure(message),
                "message": message,
                "summary": summary_text(status),
            }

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
            if metric == "aspect_ratio"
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
                from turbo_moc.meshing.inspection import inspection_info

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
            data = vtk.mesh_data(payload, geometry=context, metadata=metadata)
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
