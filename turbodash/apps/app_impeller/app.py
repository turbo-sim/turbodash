"""Interactive impeller geometry using Turbodash's kernels and shared editors.

Importing the module starts no server. create_app() creates an independent
Dash instance; all design state lives in that browser's stores.
"""

import argparse
from pathlib import Path

from dash import ALL, ClientsideFunction, Dash, Input, Output, State, ctx, dcc
from dash.exceptions import PreventUpdate
from flask import Response, send_file

from turbodash.apps.shared.assets import register_app_assets
from turbodash.apps.shared.paths import SHARED_ASSETS_DIRECTORY
from . import (
    controls,
    layout,
    model,
    viewer,
    walls,
    meshing,
    meshing_view,
    angle_handles,
    thickness_controls,
    thickness_handles,
    profile_view,
)

HERE = Path(__file__).resolve().parent


def create_app(initial_config=None):
    initial = model.evaluate(
        model.default_config() if initial_config is None else initial_config,
        0,
        include_viewer=False,
    )
    if not initial["valid"]:
        raise ValueError(f"Invalid initial impeller: {initial['error']}")
    config = initial["config"]
    app = Dash(
        __name__,
        title="Turbodash · Impeller",
        update_title=None,
        assets_folder=str(HERE / "assets"),
    )
    register_app_assets(app, SHARED_ASSETS_DIRECTORY, "impeller-shared")
    from turbodash.visualization.vtk_assets import register_vtk_assets

    register_vtk_assets(app)
    viewer.register(app)
    angle_handles.register(app)
    thickness_controls.register(app)
    thickness_handles.register(app)
    profile_view.register(app)
    wall_layout = walls.register(
        app, config, overlay=initial["meridional"], native=False
    )
    stores = [
        dcc.Store(id="draft-config", data=config),
        dcc.Store(id="impeller-baseline", data=config),
        dcc.Store(id="impeller-revision", data=0),
        dcc.Store(id="impeller-wall-revision", data=0),
        dcc.Store(
            id="impeller-plot-data",
            data={
                "plots": initial["plots"],
                "meridional": initial["meridional"],
                "revision": initial["revision"],
                "fingerprint": initial["fingerprint"],
            },
        ),
        dcc.Store(id="impeller-wall-ack"),
        dcc.Store(id="impeller-wall-retry"),
        dcc.Store(id="impeller-plot-view-status"),
        dcc.Store(id="impeller-section-view-status"),
        dcc.Store(id="impeller-fields", data=controls.FIELD_SPECS),
        dcc.Store(id="impeller-family-ui-ready"),
        dcc.Store(id="impeller-metal-angle-ui-ready"),
        dcc.Store(id="impeller-thickness-ui-ready"),
        dcc.Store(id="impeller-thickness-mode-ready"),
        dcc.Store(id="impeller-thickness-edge-ready"),
        dcc.Store(id="impeller-geometry-render-status"),
        dcc.Store(id="impeller-geometry-view-status"),
        dcc.Store(id="impeller-profile-span-view-status"),
        dcc.Store(id="impeller-splitter-ui-status"),
        dcc.Store(id="impeller-evaluation", data=initial),
        dcc.Store(id="impeller-accepted"),
        dcc.Store(id="impeller-config-replacement"),
        dcc.Store(id="impeller-viewer-data"),
        dcc.Store(id="impeller-preview-request"),
        dcc.Store(id="impeller-preview-evaluation"),
        dcc.Store(id="wall-commit"),
        dcc.Store(id="impeller-stl-request"),
        dcc.Store(id="impeller-stl-result"),
        dcc.Store(id="impeller-turbogrid-request"),
        dcc.Store(id="impeller-turbogrid-result"),
    ]
    app.layout = layout.build_layout(
        config,
        wall_layout,
        viewer.viewer_layout(app),
        stores=stores,
        meshing_layout=meshing_view.build_layout(config, include_controls=False),
        meshing_controls=meshing_view.build_sidebar(config),
    )
    meshing.register(app)
    numbers = {"type": "impeller-number", "path": ALL}
    sliders = {"type": "impeller-slider", "path": ALL}
    app.clientside_callback(
        ClientsideFunction(namespace="impeller", function_name="edit"),
        Output("draft-config", "data"),
        Output("impeller-revision", "data"),
        Output("impeller-wall-revision", "data"),
        Output("impeller-status", "children", allow_duplicate=True),
        Output("impeller-error", "children", allow_duplicate=True),
        Output("impeller-yaml-download-button", "disabled", allow_duplicate=True),
        Output("impeller-stl-download-button", "disabled", allow_duplicate=True),
        Output("impeller-stl-status", "children", allow_duplicate=True),
        Input(numbers, "value"),
        Input(sliders, "value"),
        Input("impeller-rake-mode", "value"),
        Input("impeller-angle-interpolation", "value"),
        Input("impeller-reset", "n_clicks"),
        Input("impeller-config-replacement", "data"),
        State("draft-config", "data"),
        State("impeller-revision", "data"),
        State("impeller-baseline", "data"),
        State("impeller-fields", "data"),
        State(numbers, "id"),
        State(sliders, "id"),
        State("impeller-wall-revision", "data"),
        prevent_initial_call=True,
    )

    app.clientside_callback(
        ClientsideFunction(namespace="impeller", function_name="selectFamily"),
        Output("impeller-family-ui-ready", "data"),
        Input("impeller-meridional-family", "value"),
        prevent_initial_call=True,
    )

    app.clientside_callback(
        ClientsideFunction(
            namespace="impeller", function_name="selectMetalAngleFamily"
        ),
        Output("impeller-metal-angle-ui-ready", "data"),
        Input("impeller-metal-angle-family", "value"),
        prevent_initial_call=True,
    )

    app.clientside_callback(
        ClientsideFunction(namespace="impeller", function_name="selectThicknessFamily"),
        Output("impeller-thickness-ui-ready", "data"),
        Input("impeller-thickness-family", "value"),
        prevent_initial_call=True,
    )

    app.clientside_callback(
        ClientsideFunction(
            namespace="impeller", function_name="selectThicknessSpecification"
        ),
        Output("impeller-thickness-mode-ready", "data"),
        Input("impeller-thickness-specification", "value"),
        prevent_initial_call=True,
    )

    app.clientside_callback(
        ClientsideFunction(
            namespace="impeller", function_name="selectTrailingEdgeShape"
        ),
        Output("impeller-thickness-edge-ready", "data"),
        Input("impeller-naca-trailing-edge-shape", "value"),
        prevent_initial_call=True,
    )

    app.clientside_callback(
        ClientsideFunction(namespace="impeller", function_name="renderGeometryPlots"),
        Output("impeller-geometry-render-status", "data"),
        Input("impeller-plot-data", "data"),
    )
    app.clientside_callback(
        ClientsideFunction(namespace="impeller", function_name="geometryViewOptions"),
        Output("impeller-geometry-view-status", "data"),
        Input("impeller-profile-view", "value"),
        Input("impeller-profile-blades", "value"),
    )

    app.clientside_callback(
        ClientsideFunction(namespace="impeller", function_name="profileSpanOptions"),
        Output("impeller-profile-span-view-status", "data"),
        Input("impeller-profile-span", "value"),
    )

    app.clientside_callback(
        ClientsideFunction(namespace="impeller", function_name="selectSplitters"),
        Output("impeller-splitter-ui-status", "data"),
        Input("impeller-include-splitters", "value"),
        prevent_initial_call=True,
    )

    app.clientside_callback(
        """function(config, value) {
            if (!config) return Array(5).fill(window.dash_clientside.no_update);
            const total = Math.max(1, Math.round(config.blade_count || 1))
              * (config.construction?.splitters ? 2 : 1);
            const shown = Math.min(total, Math.max(1, Math.round(value || 1)));
            return [total, shown, total === 1, shown + ' of ' + total, String(total)];
        }""",
        Output("impeller-profile-blades", "max"),
        Output("impeller-profile-blades", "value"),
        Output("impeller-profile-blades", "disabled"),
        Output("impeller-profile-blades-value", "children"),
        Output("impeller-exit-blade-count", "children"),
        Input("draft-config", "data"),
        State("impeller-profile-blades", "value"),
    )
    app.clientside_callback(
        "function(value, total) { return value + ' of ' + total; }",
        Output("impeller-profile-blades-value", "children", allow_duplicate=True),
        Input("impeller-profile-blades", "value"),
        State("impeller-profile-blades", "max"),
        prevent_initial_call=True,
    )

    @app.callback(
        Output("impeller-evaluation", "data"),
        Input("impeller-revision", "data"),
        State("draft-config", "data"),
        State("impeller-profile-span", "value"),
        prevent_initial_call=True,
    )
    def evaluate(revision, draft, profile_span):
        return model.evaluate(
            draft, revision, include_viewer=False, scene_span=profile_span or 0.0
        )

    app.clientside_callback(
        ClientsideFunction(namespace="impeller", function_name="accept"),
        Output("impeller-plot-data", "data"),
        Output("impeller-accepted", "data"),
        Output("impeller-status", "children"),
        Output("impeller-error", "children"),
        Output("impeller-yaml-download-button", "disabled"),
        Output("impeller-stl-download-button", "disabled"),
        Output("impeller-stl-status", "children"),
        Input("impeller-evaluation", "data"),
        State("impeller-revision", "data"),
        State("impeller-fields", "data"),
    )

    app.clientside_callback(
        ClientsideFunction(namespace="impeller", function_name="coordinates"),
        Output("impeller-plot-view-status", "data"),
        Input("impeller-angle-coordinate", "value"),
        Input("impeller-thickness-coordinate", "value"),
    )
    app.clientside_callback(
        ClientsideFunction(namespace="impeller", function_name="selectSection"),
        Output("impeller-section-view-status", "data"),
        Input("impeller-angle-section", "value"),
        Input("impeller-thickness-section", "value"),
    )

    app.clientside_callback(
        ClientsideFunction(namespace="impeller", function_name="requestPreview"),
        Output("impeller-preview-request", "data"),
        Input("impeller-accepted", "data"),
    )

    @app.callback(
        Output("impeller-preview-evaluation", "data"),
        Input("impeller-preview-request", "data"),
        prevent_initial_call=True,
    )
    def preview(request):
        if not request:
            raise PreventUpdate
        return model.preview(request["config"], request["revision"])

    app.clientside_callback(
        ClientsideFunction(namespace="impeller", function_name="acceptPreview"),
        Output("impeller-viewer-data", "data"),
        Input("impeller-preview-evaluation", "data"),
        State("impeller-accepted", "data"),
    )

    @app.callback(
        Output("impeller-config-replacement", "data"),
        Input("impeller-yaml-upload", "contents"),
        Input("wall-commit", "data"),
        Input("wall-clear", "n_clicks"),
        State("draft-config", "data"),
        State("impeller-revision", "data"),
        prevent_initial_call=True,
    )
    def replace(contents, commit, clear, draft, revision):
        native = {}
        if ctx.triggered_id == "wall-commit" and commit and commit.get("automatic"):
            native = {
                "native_wall_commit": True,
                "native_session": commit.get("native_session"),
                "serial": commit.get("serial"),
                "source_wall_key": commit.get("source_wall_key"),
                "base_wall_identity": commit.get("identity"),
            }
        try:
            if ctx.triggered_id == "impeller-yaml-upload":
                if not contents:
                    raise PreventUpdate
                candidate = model.uploaded_config(contents)
                notice = (
                    "Validated YAML loaded. Hub and shroud controls are synchronized."
                )
            else:
                candidate = walls.apply_commit(
                    draft, commit, clear=ctx.triggered_id == "wall-clear"
                )
                candidate = model.validate_config(candidate).config
                notice = (
                    "Wall refinements cleared."
                    if ctx.triggered_id == "wall-clear"
                    else "Wall changes updated the blade automatically."
                )
            return {
                **native,
                "base_revision": revision,
                "config": candidate,
                "reset_family_selections": ctx.triggered_id == "impeller-yaml-upload",
                "wall_identity": walls.identity(candidate),
                "notice": notice,
                "force_wall_refresh": (
                    ctx.triggered_id in {"impeller-yaml-upload", "wall-clear"}
                    or bool(
                        commit
                        and (commit.get("parameter_edit") or commit.get("wall_restore"))
                    )
                ),
            }
        except (ValueError, TypeError, KeyError, IndexError, OverflowError) as error:
            return {**native, "base_revision": revision, "error": str(error)}

    @app.callback(
        Output("impeller-yaml-download", "data"),
        Input("impeller-yaml-download-button", "n_clicks"),
        State("impeller-accepted", "data"),
        State("impeller-revision", "data"),
        prevent_initial_call=True,
    )
    def download(clicks, accepted, revision):
        if not clicks:
            raise PreventUpdate
        try:
            text = model.downloadable_yaml(accepted, revision)
        except ValueError:
            raise PreventUpdate
        return dcc.send_string(text, "impeller_geometry.yaml")

    app.clientside_callback(
        ClientsideFunction(namespace="impeller", function_name="requestStl"),
        Output("impeller-stl-request", "data"),
        Input("impeller-stl-download-button", "n_clicks"),
        State("impeller-accepted", "data"),
        State("impeller-revision", "data"),
        prevent_initial_call=True,
    )

    @app.callback(
        Output("impeller-stl-result", "data"),
        Input("impeller-stl-request", "data"),
        prevent_initial_call=True,
    )
    def export_stl(request):
        if not request:
            raise PreventUpdate
        return model.stl_export_packet(request)

    app.clientside_callback(
        ClientsideFunction(namespace="impeller", function_name="completeStl"),
        Output("impeller-stl-download", "data"),
        Input("impeller-stl-result", "data"),
        State("impeller-accepted", "data"),
        State("impeller-revision", "data"),
        prevent_initial_call=True,
    )

    app.clientside_callback(
        ClientsideFunction(namespace="impellerTurboGrid", function_name="disabled"),
        Output("impeller-turbogrid-download-button", "disabled"),
        Input("impeller-accepted", "data"),
        Input("impeller-revision", "data"),
    )
    app.clientside_callback(
        ClientsideFunction(namespace="impellerTurboGrid", function_name="request"),
        Output("impeller-turbogrid-request", "data"),
        Input("impeller-turbogrid-download-button", "n_clicks"),
        State("impeller-accepted", "data"),
        State("impeller-revision", "data"),
        prevent_initial_call=True,
    )

    @app.callback(
        Output("impeller-turbogrid-result", "data"),
        Input("impeller-turbogrid-request", "data"),
        prevent_initial_call=True,
    )
    def export_turbogrid(request):
        if not request:
            raise PreventUpdate
        return model.turbogrid_export_packet(request)

    app.clientside_callback(
        ClientsideFunction(namespace="impellerTurboGrid", function_name="complete"),
        Output("impeller-turbogrid-download", "data"),
        Input("impeller-turbogrid-result", "data"),
        State("impeller-accepted", "data"),
        State("impeller-revision", "data"),
        prevent_initial_call=True,
    )

    @app.server.get("/_impeller/docs")
    def documentation():
        return Response(
            """<!doctype html><html><head><meta charset="utf-8"><title>Impeller documentation</title>
<style>body{font:16px/1.6 'Segoe UI',sans-serif;max-width:760px;margin:60px auto;padding:0 24px;color:#233541}a{color:#176b89}li{margin:18px 0}</style></head><body>
<h1>Impeller geometry</h1><p>The geometry is defined by the meridional channel, the metal-angle distribution and the thickness distribution, then combined on curved stream surfaces.</p>
<ul><li><a href="/_impeller/docs/README.md">Documentation overview (Markdown)</a></li>
<li><a href="/_impeller/docs/hub_shroud_parametrization.md">Hub, shroud and nose parametrization (Markdown)</a></li>
<li><a href="/_impeller/docs/angle_distributions.md">Metal-angle distributions (Markdown)</a></li>
<li><a href="/_impeller/docs/thickness_parametrizations.md">Blade thickness parametrizations (Markdown)</a></li>
<li><a href="/_impeller/docs/blade_construction.md">Construction of the 3D blades (Markdown)</a></li>
<li><a href="/_impeller/docs/disk_backface_parametrization.md">Disk backface parametrization (Markdown)</a></li>
<li><a href="/_impeller/docs/meshing.md">Passage mesh controls (Markdown)</a></li>
<li><a href="/_impeller/docs/potential_assisted_meshing.md">Controlled generation and potential-assisted meshing (Markdown)</a></li>
<li><a href="/_impeller/docs/endwall_inflation.md">Physical endwall inflation (Markdown)</a></li>
<li><a href="/_impeller/docs/cutoff_trailing_edge_meshing.md">Cut-off trailing-edge meshing with images (Markdown)</a></li>
<li><a href="/_impeller/README.md">Workflow and controls (Markdown)</a></li></ul>
<p>Select a design menu, hub or shroud section, and its parametrization. Type descriptive inputs or drag linked handles in the Three.js plots. Peak thickness uses left-drag; maximum location uses right-drag or Alt-left-drag. Thickness can be specified in millimetres or ratios to meridional blade length. Python previews the edited curve during dragging; the rest of the geometry rebuilds after release. The blade view offers coordinate charts, Cartesian projections and a displayed-blade count.</p></body></html>""",
            mimetype="text/html",
        )

    @app.server.get("/_impeller/docs/<filename>")
    def document(filename):
        from flask import abort

        if filename not in {
            "README.md",
            "hub_shroud_parametrization.md",
            "thickness_parametrizations.md",
            "angle_distributions.md",
            "blade_construction.md",
            "disk_backface_parametrization.md",
            "meshing.md",
            "endwall_inflation.md",
            "cutoff_trailing_edge_meshing.md",
            "potential_assisted_meshing.md",
        }:
            abort(404)
        path = model.DEFAULT_CASE.parents[1] / "docs" / filename
        if not path.is_file():
            abort(404)
        return send_file(path, mimetype="text/plain; charset=utf-8")

    @app.server.get("/_impeller/README.md")
    def workflow_document():
        return send_file(
            model.DEFAULT_CASE.parents[1] / "README.md",
            mimetype="text/plain; charset=utf-8",
        )

    @app.server.get("/_impeller/parametrization_figures/<filename>")
    def documentation_figure(filename):
        from flask import abort

        if filename != Path(filename).name or Path(filename).suffix not in {
            ".svg",
            ".json",
        }:
            abort(404)
        path = model.DEFAULT_CASE.parents[1] / "parametrization_figures" / filename
        if not path.is_file():
            abort(404)
        return send_file(path)

    return app


def cli(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path)
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8052)
    parser.add_argument("--open-browser", action="store_true")
    args = parser.parse_args(argv)
    app = create_app(model.default_config(args.config))
    if args.open_browser:
        import os
        from turbodash.apps.shared.cli import run_app

        os.environ["HOST"], os.environ["PORT"] = args.host, str(args.port)
        return run_app(app, open_browser=True)
    return app.run(host=args.host, port=args.port, debug=False)


if __name__ == "__main__":
    cli()
