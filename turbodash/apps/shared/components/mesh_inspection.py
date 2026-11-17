"""Pure Dash controls shared by the native mesh inspection views."""

import dash_bootstrap_components as dbc
from dash import dcc, html


def _hint(text, target):
    """Small help control available to pointer and keyboard users."""
    return html.Span(
        [
            html.Button(
                "i",
                id=target,
                type="button",
                className="td-mesh-help",
                style={
                    "border": "none",
                    "background": "transparent",
                    "color": "inherit",
                    "fontSize": "0.8em",
                    "marginLeft": "0.4rem",
                },
                **{"aria-label": text},
            ),
            dbc.Tooltip(text, target=target, trigger="hover focus"),
        ]
    )


def _inspection_controls_panel(*, workbench=False, neighbor_expansion=False):
    return html.Details(
        [
            html.Summary("Mesh inspection"),
            dbc.Row(
                [
                    dbc.Col(
                        [
                            dbc.Label("View"),
                            dcc.Dropdown(
                                id="mesh_view",
                                options=[
                                    {"label": "Boundary surfaces", "value": "surface"},
                                    {"label": "Slice", "value": "slice"},
                                    {"label": "Spanwise layer", "value": "layer"},
                                    {"label": "Worst quality cells", "value": "worst"},
                                    {
                                        "label": "Quality threshold",
                                        "value": "threshold",
                                    },
                                ],
                                value="surface",
                                clearable=False,
                            ),
                        ],
                        width=12,
                    ),
                    dbc.Col(
                        [
                            dbc.Label("Quality metric"),
                            dcc.Dropdown(
                                id="mesh_metric",
                                options=[
                                    {"label": "Skewness", "value": "skewness"},
                                    {
                                        "label": "Orthogonality",
                                        "value": "orthogonality",
                                    },
                                    {"label": "Aspect ratio", "value": "aspect_ratio"},
                                    *([{"label": "Neighbor volume ratio", "value": "neighbor_volume_ratio"}]
                                      if neighbor_expansion else []),
                                ],
                                value="skewness",
                                clearable=False,
                            ),
                        ],
                        width=12,
                    ),
                ],
                className="mb-3",
            ),
            dbc.Row(
                [
                    dbc.Col(
                        [
                            dbc.Label("Slice axis"),
                            dcc.Dropdown(
                                id="mesh_axis",
                                options=["X", "Y", "Z"],
                                value="Z",
                                clearable=False,
                            ),
                        ],
                        width=12 if workbench else 6,
                    ),
                    dbc.Col(
                        [
                            dbc.Label("Spanwise layer"),
                            dbc.Input(
                                id="mesh_layer",
                                type="number",
                                min=1,
                                step=1,
                                value=1,
                                debounce=True,
                            ),
                        ],
                        width=12 if workbench else 6,
                    ),
                    dbc.Col(
                        [
                            dbc.Label("Worst-cell count"),
                            dbc.Input(
                                id="mesh_worst_count",
                                type="number",
                                min=1,
                                max=500,
                                step=1,
                                value=20,
                                debounce=True,
                            ),
                        ],
                        width=12 if workbench else 6,
                    ),
                    dbc.Col(
                        [
                            dbc.Label("Threshold"),
                            dbc.Input(
                                id="mesh_threshold",
                                type="number",
                                value=0.8,
                                step="any",
                                debounce=True,
                            ),
                        ],
                        width=12 if workbench else 6,
                    ),
                ],
                className="mb-3",
            ),
            dbc.Label("Slice position [% of extent]"),
            (
                dbc.Input(
                    id="mesh_fraction",
                    type="number",
                    min=0,
                    max=100,
                    step="any",
                    value=50,
                    debounce=True,
                )
                if workbench
                else dcc.Slider(
                    id="mesh_fraction",
                    min=0,
                    max=100,
                    step=1,
                    value=50,
                    marks={0: "0%", 50: "50%", 100: "100%"},
                    tooltip={"placement": "bottom"},
                )
            ),
            (
                _hint(
                    "High skewness and aspect ratio, or low orthogonality, indicate poorer cells. Inspection changes do not regenerate the mesh.",
                    "mesh-inspection-help",
                )
                if workbench
                else html.P(
                    "High skewness and aspect ratio, or low orthogonality, indicate poorer cells. Inspection changes do not regenerate the mesh.",
                    className="small text-muted mt-3",
                )
            ),
            html.Div(id="mesh_inspection_message", className="small", role="status"),
        ],
        open=False,
        className="td-row-settings",
    )
