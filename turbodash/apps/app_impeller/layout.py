"""Meridional editing, blade sections and a persistent assembly preview."""

from dash import dcc, html

from .controls import sidebar


def _plot(identifier, title, figure, coordinate_id, *, blade_count=1):
    kind = identifier.removeprefix("impeller-").removesuffix("-plot")
    actions = [html.Button("Fit", id=f"impeller-{kind}-fit", type="button")]
    if kind in ("angle", "thickness"):
        actions.extend(
            [
                html.Button(
                    "Undo", id=f"impeller-{kind}-undo", type="button", disabled=True
                ),
                html.Button(
                    "Redo", id=f"impeller-{kind}-redo", type="button", disabled=True
                ),
            ]
        )
    if kind == "profile":
        selectors = [
            html.Div(
                [
                    html.Div(
                        [
                            html.Label(
                                "Spanwise location", htmlFor="impeller-profile-span"
                            ),
                            html.Output("0.00", id="impeller-profile-span-value"),
                        ],
                        className="impeller-blade-slider-label",
                    ),
                    dcc.Slider(
                        id="impeller-profile-span",
                        min=0,
                        max=1,
                        step=0.01,
                        value=0,
                        marks=None,
                        updatemode="drag",
                    ),
                ],
                className="impeller-blade-slider impeller-span-slider",
                title="Spanwise location: zero at the hub, one at the shroud.",
            ),
            dcc.RadioItems(
                id="impeller-profile-section",
                options=[
                    {"label": "Hub", "value": "hub"},
                    {"label": "Shroud", "value": "shroud"},
                ],
                value="hub",
                style={"display": "none"},
            ),
            dcc.Dropdown(
                id="impeller-profile-view",
                value="conformal",
                clearable=False,
                searchable=False,
                options=[
                    {
                        "label": "Conformal distance / Angular position",
                        "value": "conformal",
                    },
                    {
                        "label": "Meridional distance / Local circumferential position",
                        "value": "local_circumference",
                    },
                    {"label": "X-Y projection", "value": "xy"},
                    {"label": "Y-Z projection", "value": "yz"},
                    {"label": "Z-X projection", "value": "zx"},
                ],
                className="impeller-view-selector",
            ),
            html.Div(
                [
                    html.Div(
                        [
                            html.Label(
                                "Displayed blades", htmlFor="impeller-profile-blades"
                            ),
                            html.Output(
                                f"{min(3, blade_count)} of {blade_count}",
                                id="impeller-profile-blades-value",
                            ),
                        ],
                        className="impeller-blade-slider-label",
                    ),
                    dcc.Slider(
                        id="impeller-profile-blades",
                        min=1,
                        max=blade_count,
                        step=1,
                        value=min(3, blade_count),
                        marks=None,
                        updatemode="drag",
                        tooltip={"placement": "bottom", "always_visible": False},
                    ),
                ],
                className="impeller-blade-slider",
            ),
            dcc.RadioItems(
                id=coordinate_id,
                options=[
                    {
                        "label": "Conformal distance fraction",
                        "value": "m_prime_normalized",
                    }
                ],
                value="m_prime_normalized",
                style={"display": "none"},
            ),
        ]
    else:
        selectors = [
            dcc.Dropdown(
                id=coordinate_id,
                value="m_prime_normalized",
                clearable=False,
                searchable=False,
                options=[
                    {"label": "Conformal distance", "value": "m_prime"},
                    {"label": "Meridional distance [mm]", "value": "m"},
                    {
                        "label": "Conformal distance fraction",
                        "value": "m_prime_normalized",
                    },
                    {"label": "Meridional distance fraction", "value": "m_normalized"},
                ],
                className="impeller-coordinate-selector",
            )
        ]
    return html.Section(
        [
            dcc.Store(id=f"impeller-{kind}-data", data=figure),
            html.Div(
                [
                    html.H2(title),
                    html.Div(actions + selectors, className="impeller-plot-controls"),
                ],
                className="impeller-plot-heading",
            ),
            html.Div(
                id=identifier,
                className="impeller-three-plot",
                style={"height": "420px" if kind == "profile" else "335px"},
            ),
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
    meshing_layout=None,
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
                                        html.Div(
                                            html.Div(
                                                wall_layout,
                                                id="impeller-wall-editor",
                                            ),
                                            className="impeller-channel-workspace",
                                        ),
                                        className="td-plot-group impeller-wall-panel",
                                        id="impeller-channel-panel",
                                    ),
                                    _plot(
                                        "impeller-profile-plot",
                                        "Blade view",
                                        initial_figures["profiles"],
                                        "impeller-profile-coordinate",
                                        blade_count=config["blade_count"]
                                        * (
                                            2
                                            if config.get("construction", {}).get(
                                                "splitters"
                                            )
                                            else 1
                                        ),
                                    ),
                                    _plot(
                                        "impeller-angle-plot",
                                        "Metal-angle distribution · hub and shroud",
                                        initial_figures["angles"],
                                        "impeller-angle-coordinate",
                                    ),
                                    _plot(
                                        "impeller-thickness-plot",
                                        "Thickness distribution · hub and shroud",
                                        initial_figures["thickness"],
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
                                                "",
                                                id="impeller-stl-status",
                                                role="status",
                                                className="impeller-operation-status",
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
                        ],
                        className="td-workspace-main impeller-main",
                    ),
                ],
                className="td-workspace impeller-workspace",
            ),
        ],
        className="impeller-app",
    )
