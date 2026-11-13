"""Meridional editing, blade sections and a persistent assembly preview."""

from dash import dcc, html

from .controls import sidebar, disk_controls
from .plots import GRAPH_CONFIG


def _plot(identifier, title, figure, caption, coordinate_id):
    return html.Section(
        [
            html.Div(
                [
                    html.H2(title),
                    *(
                        [
                            dcc.RadioItems(
                                id="impeller-profile-section",
                                options=[
                                    {"label": "Hub", "value": "hub"},
                                    {"label": "Shroud", "value": "shroud"},
                                ],
                                value="hub",
                                inline=True,
                                className="impeller-segmented impeller-profile-section-selector",
                            )
                        ]
                        if "profile" in identifier
                        else []
                    ),
                    dcc.RadioItems(
                        id=coordinate_id,
                        options=[
                            {"label": "m′ = ∫ dm/r", "value": "m_prime"},
                            {"label": "m [mm]", "value": "m"},
                            {"label": "m′/m′tot", "value": "m_prime_normalized"},
                            {"label": "m/mtot", "value": "m_normalized"},
                        ],
                        value="m_prime_normalized",
                        inline=True,
                        className="impeller-segmented impeller-coordinate-selector",
                    ),
                ],
                className="impeller-plot-heading",
            ),
            dcc.Graph(
                id=identifier,
                figure=figure,
                config=GRAPH_CONFIG,
                responsive=True,
                style={"height": "420px" if "profile" in identifier else "335px"},
            ),
            html.P(caption, className="td-blade-caption impeller-plot-caption"),
        ],
        className="td-plot-group impeller-distribution-panel",
    )


def build_layout(
    config,
    initial_figures,
    wall_layout,
    viewer_layout,
    *,
    stores=None,
    meshing_layout=None
):
    return html.Div(
        [
            *(stores or []),
            dcc.Download(id="impeller-yaml-download"),
            dcc.Download(id="impeller-stl-download"),
            html.Div(id="impeller-tooltip", role="tooltip", style={"display": "none"}),
            html.Header(
                [
                    html.Div(
                        [
                            html.Span("◒", className="impeller-brand-mark"),
                            html.Strong("Turbodash"),
                            html.Span("/", className="impeller-brand-divider"),
                            html.Span("Impeller geometry"),
                        ],
                        className="impeller-brand",
                    ),
                    html.Div(
                        [
                            html.Span(
                                "GEOMETRY WORKBENCH", className="impeller-header-tag"
                            ),
                            html.A(
                                "Theory & workflow",
                                href="/_impeller/docs",
                                target="_blank",
                                className="impeller-doc-link",
                            ),
                        ],
                        className="impeller-header-actions",
                    ),
                ],
                className="impeller-header",
            ),
            html.Div(
                [
                    sidebar(config),
                    html.Main(
                        [
                            html.Div(
                                [
                                    html.Div(
                                        [
                                            html.Div(
                                                "CENTRIFUGAL IMPELLER",
                                                className="impeller-eyebrow",
                                            ),
                                            html.H1("Shape the channel and blade"),
                                            html.P(
                                                "Meridional geometry, independent hub and shroud profiles, and prescribed rake.",
                                                className="impeller-subtitle",
                                            ),
                                        ]
                                    ),
                                    html.Div(
                                        "Ready",
                                        id="impeller-status",
                                        role="status",
                                        className="impeller-status",
                                    ),
                                ],
                                className="impeller-heading",
                            ),
                            html.Div(
                                id="impeller-error",
                                role="alert",
                                className="impeller-error",
                            ),
                            html.Div(
                                id="impeller-metrics", className="impeller-metrics"
                            ),
                            dcc.Tabs(
                                id="impeller-workbench-tab",
                                value="geometry",
                                children=[
                                    dcc.Tab(label="Geometry", value="geometry"),
                                    dcc.Tab(label="Meshing", value="meshing"),
                                ],
                                className="impeller-workbench-tabs",
                            ),
                            html.Div(
                                [
                                    html.Section(
                                        [
                                            html.Div(
                                                [
                                                    html.H2("Meridional channel"),
                                                    html.P(
                                                        "Drag interior hub or shroud control points. Valid changes update the blade automatically after release. Axes: axial z [mm], radius r [mm].",
                                                        className="td-blade-caption",
                                                    ),
                                                ],
                                                className="impeller-section-heading",
                                            ),
                                            html.Div(
                                                [
                                                    html.Div(
                                                        wall_layout,
                                                        id="impeller-wall-editor",
                                                    ),
                                                    html.Details(
                                                        [
                                                            html.Summary(
                                                                "Hub nose and disk"
                                                            ),
                                                            disk_controls(config),
                                                        ],
                                                        id="impeller-disk-settings",
                                                        className="impeller-channel-disk-settings",
                                                    ),
                                                ],
                                                className="impeller-channel-workspace",
                                            ),
                                            html.Div(
                                                [
                                                    html.Span(
                                                        [
                                                            html.I(
                                                                style={
                                                                    "backgroundColor": color
                                                                }
                                                            ),
                                                            name,
                                                        ]
                                                    )
                                                    for name, color in (
                                                        ("Hub", "#176b89"),
                                                        ("Shroud", "#d16b27"),
                                                        ("Hub nose", "#c88a2c"),
                                                        ("Disk", "#87949f"),
                                                        ("Leading edge", "#32946a"),
                                                        ("Trailing edge", "#a8598d"),
                                                    )
                                                ],
                                                className="impeller-channel-legend",
                                            ),
                                            html.Div(
                                                [
                                                    html.Button(
                                                        "Apply wall edits",
                                                        id="wall-apply",
                                                        type="button",
                                                        style={"display": "none"},
                                                    ),
                                                    html.Button(
                                                        "Clear wall refinements",
                                                        id="wall-clear",
                                                        type="button",
                                                    ),
                                                    html.Div(
                                                        "Wall changes apply automatically.",
                                                        id="wall-notice",
                                                        role="status",
                                                        className="td-blade-caption",
                                                    ),
                                                ],
                                                className="impeller-wall-toolbar",
                                            ),
                                            html.P(
                                                "Hub and shroud walls with their control points, hub nose, and blade leading/trailing edges. Footprint stations locate the blade within the full channel.",
                                                className="td-blade-caption impeller-plot-caption",
                                            ),
                                        ],
                                        className="td-plot-group impeller-wall-panel",
                                        id="impeller-channel-panel",
                                    ),
                                    _plot(
                                        "impeller-profile-plot",
                                        "Blade profiles · three adjacent blades",
                                        initial_figures["profiles"],
                                        "Select the hub or shroud profile. Adjacent blades differ by 2π / blade count in θ. Distances start at that section’s reference leading edge; normalized coordinates divide by its LE-to-TE total.",
                                        "impeller-profile-coordinate",
                                    ),
                                    _plot(
                                        "impeller-angle-plot",
                                        "Metal-angle distribution · hub and shroud",
                                        initial_figures["angles"],
                                        "m′ is the integral of dm/r from each leading edge; m is physical meridional distance in mm. β is the blade metal angle from the meridional direction.",
                                        "impeller-angle-coordinate",
                                    ),
                                    _plot(
                                        "impeller-thickness-plot",
                                        "Thickness distribution · hub and shroud",
                                        initial_figures["thickness"],
                                        "Full target thickness of each blade section. Actual or normalized m′ / m coordinates change only the display, retaining the same thickness law.",
                                        "impeller-thickness-coordinate",
                                    ),
                                ],
                                className="impeller-engineering-grid",
                                id="impeller-engineering-grid",
                            ),
                            html.Section(
                                [
                                    html.Div(
                                        [
                                            html.H2("Resulting impeller geometry"),
                                            html.P(
                                                "Inspect the blade sides and sharp tip-cap boundary. Camera and display settings remain in place as geometry updates.",
                                                className="td-blade-caption",
                                            ),
                                        ],
                                        className="impeller-section-heading",
                                    ),
                                    viewer_layout,
                                    html.Div(
                                        [
                                            html.Button(
                                                "Download full STL",
                                                id="impeller-stl-download-button",
                                                disabled=True,
                                                type="button",
                                                className="impeller-primary",
                                            ),
                                            html.Div(
                                                "Full disk and blade row, fused into one solid. STL coordinates are millimetres.",
                                                id="impeller-stl-status",
                                                role="status",
                                                className="td-blade-caption",
                                            ),
                                        ],
                                        className="impeller-wall-toolbar impeller-export-toolbar",
                                    ),
                                ],
                                className="td-plot-group impeller-assembly-panel",
                                id="impeller-assembly-panel",
                            ),
                            html.Div(
                                meshing_layout,
                                id="impeller-meshing-pane",
                                style={"display": "none"},
                            ),
                            html.Footer(
                                "Turbodash · geometry exploration · display sampling does not alter full-resolution exports",
                                className="impeller-footer",
                            ),
                        ],
                        className="td-workspace-main impeller-main",
                    ),
                ],
                className="td-workspace impeller-workspace",
            ),
        ],
        className="impeller-app",
    )
