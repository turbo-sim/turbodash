"""Explicit background meshing and stale-result guards for the impeller app."""

from dash import ClientsideFunction, Input, Output, State, ctx, dcc, no_update
from dash.exceptions import PreventUpdate

from turbodash.apps.shared import mesh_jobs
from turbodash.geometry.impeller.config import config_fingerprint, normalize_config


def current_geometry(accepted, revision):
    if not accepted or accepted.get("revision") != revision:
        raise ValueError("Wait for the current geometry to be valid before meshing.")
    # JavaScript serializes 1.0 as 1; restore canonical numeric types first.
    config = normalize_config(accepted["config"])
    if config_fingerprint(config) != accepted.get("fingerprint"):
        raise ValueError(
            "The geometry snapshot is inconsistent. Update the design first."
        )
    return config


def mesh_identity(accepted, revision, options):
    from turbodash.geometry.impeller.meshing import resolve_options

    config = current_geometry(accepted, revision)
    return mesh_jobs.impeller_fingerprint(config, resolve_options(config, options))


def advance(trigger, accepted, revision, options, handle, *, jobs=mesh_jobs):
    """Keep running jobs observable, but never present an older mesh as current."""
    reason = ""
    try:
        config = current_geometry(accepted, revision)
        identity = mesh_identity(accepted, revision, options)
    except (ValueError, KeyError, TypeError, ImportError) as error:
        config, identity, reason = None, None, str(error)

    try:
        if trigger == "generate":
            if reason:
                return handle, {"state": "failed", "message": reason}, True, False
            if handle:
                try:
                    old_status = jobs.job_status(handle)
                except (ValueError, OSError):
                    old_status = {}
                if old_status.get("state") == "running":
                    return (
                        handle,
                        old_status,
                        False,
                        handle.get("fingerprint") == identity,
                    )
            handle = jobs.start_impeller_job(config, options)
            status = {
                "state": "running",
                "message": "Starting midspan mesh worker...",
                "fraction": 0.0,
            }
        elif handle:
            status = (
                jobs.cancel_job(handle)
                if trigger == "cancel"
                else jobs.job_status(handle)
            )
            if trigger == "cancel" and status.get("state") == "running":
                status = {**status, "message": "Cancelling mesh worker..."}
        else:
            return (
                None,
                {
                    "state": "idle",
                    "message": reason
                    or "Select Generate mesh to mesh the current impeller.",
                },
                True,
                False,
            )
        current = identity is not None and handle.get("fingerprint") == identity
        if not current:
            status = {
                **status,
                "stale_reason": reason
                or "Geometry or mesh settings changed. Generate a new mesh.",
            }
        return handle, status, status.get("state") != "running", current
    except (ValueError, OSError, ImportError, RuntimeError) as error:
        return handle, {"state": "failed", "message": str(error)}, True, False


def completed_directory(handle):
    status = mesh_jobs.job_status(handle)
    if status.get("state") != "complete" and not status.get("reference_available"):
        raise ValueError("Wait for the validated 2D reference mesh before inspection.")
    return mesh_jobs.job_directory(handle)


def managed_updates(
    trigger, accepted, revision, options, handle, status, poll_disabled, current,
    *, jobs=mesh_jobs,
):
    """Publish only changed mesh state, leaving an unused mesh pane idle.

    The browser derives geometry availability directly from accepted/revision.
    An ordinary edit with no job therefore needs no mesh identity calculation
    or empty-result publication. Existing jobs still use the full stale-result
    and worker lifecycle handling.
    """
    previous = handle, status, poll_disabled, current
    if trigger == "edit" and not handle:
        # No stored status uses the browser's identical default idle message.
        # Clear a previous submission error once, then retain the idle state.
        idle = None if status is None else {
            "state": "idle",
            "message": "Select Generate mesh to mesh the current impeller.",
        }
        updated = None, idle, True, False
    else:
        updated = advance(trigger, accepted, revision, options, handle, jobs=jobs)
    return tuple(
        no_update if value == old else value
        for value, old in zip(updated, previous)
    )


def register(app):
    from . import meshing_view

    # Download results are checked again in the browser after ZIP creation.
    app.layout.children.extend(
        [
            dcc.Store(id="impeller-mesh-download-request"),
            dcc.Store(id="impeller-mesh-download-result"),
        ]
    )
    meshing_view.register_inspection_callbacks(app, completed_directory)
    option_inputs = [
        Input(f"impeller-mesh-{key}", "value") for key in meshing_view.OPTION_KEYS
    ]

    app.clientside_callback(
        ClientsideFunction(namespace="impellerMeshing", function_name="tab"),
        Output("impeller-engineering-grid", "style"),
        Output("impeller-assembly-panel", "style"),
        Output("impeller-meshing-pane", "style"),
        Output("impeller-geometry-controls", "style"),
        Output("impeller-meshing-controls", "style"),
        Output("impeller-workbench-title", "children"),
        Input("impeller-workbench-tab", "value"),
    )
    app.clientside_callback(
        ClientsideFunction(namespace="impellerMeshing", function_name="section"),
        *[
            Output(f"impeller-mesh-section-{key}", "style")
            for key, _label in meshing_view.MESH_SECTIONS
        ],
        Input("impeller-mesh-section", "value"),
    )
    for section, _label in meshing_view.MESH_SECTIONS:
        app.clientside_callback(
            ClientsideFunction(namespace="impellerMeshing", function_name="advanced"),
            Output(f"impeller-mesh-{section}-advanced", "hidden"),
            Output(f"impeller-mesh-{section}-advanced-toggle", "children"),
            Output(f"impeller-mesh-{section}-advanced-toggle", "aria-expanded"),
            Input(f"impeller-mesh-{section}-advanced-toggle", "n_clicks"),
        )
    app.clientside_callback(
        ClientsideFunction(namespace="impellerMeshing", function_name="request"),
        Output("impeller-mesh-request", "data"),
        Input("impeller-mesh-generate", "n_clicks"),
        State("impeller-accepted", "data"),
        State("impeller-revision", "data"),
        prevent_initial_call=True,
    )

    @app.callback(
        Output("impeller-mesh-job", "data"),
        Output("impeller-mesh-status", "data"),
        Output("impeller-mesh-poll", "disabled"),
        Output("impeller-mesh-current", "data"),
        Input("impeller-mesh-request", "data"),
        Input("impeller-mesh-cancel", "n_clicks"),
        Input("impeller-mesh-poll", "n_intervals"),
        Input("impeller-accepted", "data"),
        Input("impeller-revision", "data"),
        *option_inputs,
        State("impeller-mesh-job", "data"),
        State("impeller-mesh-status", "data"),
        State("impeller-mesh-poll", "disabled"),
        State("impeller-mesh-current", "data"),
        prevent_initial_call=True,
    )
    def manage(request, cancel, ticks, accepted, revision, *values):
        options = meshing_view.options_from_values(values[:-4])
        trigger = {
            "impeller-mesh-request": "generate",
            "impeller-mesh-cancel": "cancel",
            "impeller-mesh-poll": "poll",
        }.get(ctx.triggered_id, "edit")
        if trigger == "generate" and (
            not request
            or request.get("revision") != revision
            or request.get("fingerprint") != (accepted or {}).get("fingerprint")
        ):
            trigger = "edit"
        return managed_updates(
            trigger, accepted, revision, options, *values[-4:]
        )

    app.clientside_callback(
        ClientsideFunction(namespace="impellerMeshing", function_name="status"),
        Output("impeller-mesh-status-text", "children"),
        Output("impeller-mesh-progress", "value"),
        Output("impeller-mesh-generate", "disabled"),
        Output("impeller-mesh-cancel", "disabled"),
        Output("impeller-mesh-download-button", "disabled"),
        Output("impeller-mesh-download-button", "children"),
        Input("impeller-mesh-status", "data"),
        Input("impeller-mesh-current", "data"),
        Input("impeller-accepted", "data"),
        Input("impeller-revision", "data"),
    )

    app.clientside_callback(
        ClientsideFunction(
            namespace="impellerMeshing", function_name="requestDownload"
        ),
        Output("impeller-mesh-download-request", "data"),
        Input("impeller-mesh-download-button", "n_clicks"),
        State("impeller-mesh-job", "data"),
        State("impeller-accepted", "data"),
        State("impeller-revision", "data"),
        *[State(f"impeller-mesh-{key}", "value") for key in meshing_view.OPTION_KEYS],
        prevent_initial_call=True,
    )

    @app.callback(
        Output("impeller-mesh-download-result", "data"),
        Input("impeller-mesh-download-request", "data"),
        prevent_initial_call=True,
    )
    def download(request):
        if not request:
            raise PreventUpdate
        handle, accepted, revision = (
            request["handle"],
            request["accepted"],
            request["revision"],
        )
        try:
            identity = mesh_identity(
                accepted,
                revision,
                meshing_view.options_from_values(request["option_values"]),
            )
            if handle.get("fingerprint") != identity:
                raise PreventUpdate
            status = mesh_jobs.job_status(handle)
            reference_only = status.get("state") != "complete"
            contents = mesh_jobs.mesh_archive(handle, reference_only=reference_only)
        except (ValueError, OSError):
            raise PreventUpdate
        return {
            "download": dcc.send_bytes(
                contents,
                f"impeller_mesh_{'2d_' if reference_only else ''}{identity[:12]}.zip",
            ),
            "identity": identity,
            "geometry_fingerprint": accepted["fingerprint"],
            "revision": revision,
            "option_values": request["option_values"],
        }

    app.clientside_callback(
        ClientsideFunction(
            namespace="impellerMeshing", function_name="completeDownload"
        ),
        Output("impeller-mesh-download", "data"),
        Input("impeller-mesh-download-result", "data"),
        State("impeller-mesh-job", "data"),
        State("impeller-accepted", "data"),
        State("impeller-revision", "data"),
        *[State(f"impeller-mesh-{key}", "value") for key in meshing_view.OPTION_KEYS],
        prevent_initial_call=True,
    )
