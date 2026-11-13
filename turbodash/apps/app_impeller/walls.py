"""Impeller configuration policy for the shared native wall editor.

Wall previews sample Python polynomials without arclength or feasibility work.
Nose previews reuse the accepted hub extension and the authoritative Python cap.
The app rebuilds blade and disk geometry only when editing finishes.
"""

from copy import deepcopy

import numpy as np
from flask import jsonify, request
from dash import html

from turbodash.apps.shared.wall_editor import WallEditor, nurbspy_api
from turbodash.geometry.impeller import (
    MeanlineDimensions,
    MeridionalChannel,
    WallShape,
    normalize_config,
)

from . import controls, wall_handles


class _ChannelModel:
    normalize_config = staticmethod(wall_handles.promote_config)

    @staticmethod
    def build_geometry(config):
        config = wall_handles.promote_config(config)
        channel = MeridionalChannel(
            MeanlineDimensions(**config["dimensions"]),
            WallShape(**config["hub"]),
            WallShape(**config["shroud"]),
            control_point_displacements=config["control_point_displacements"],
            family=config.get("meridional_family", "smooth_bezier"),
        )
        return config, channel, None, None


WALL_IDENTITY_FIELDS = (
    "dimensions",
    "hub",
    "shroud",
    "control_point_displacements",
    "disk",
    "meridional_family",
)


class _ImpellerWallEditor(WallEditor):
    def make_scene(self, config, previous_state=None, overlay=None):
        scene = super().make_scene(config, previous_state, overlay)
        scene["meridional_family"] = config.get("meridional_family", "smooth_bezier")
        scene["parameter_handles"] = wall_handles.descriptors(config)
        scene["wall_control_points"] = wall_handles.control_points(config)
        scene["control_values"], scene["control_limits"] = _preview_controls(
            config, nose_tip_radius_m=(overlay or {}).get("nose_tip_radius_m")
        )
        return scene


_editor = _ImpellerWallEditor(
    _ChannelModel,
    height=440,
    width=560,
    identity_fields=WALL_IDENTITY_FIELDS,
    auto_commit=True,
)
identity = _editor.identity
make_scene = _editor.make_scene
config_from_state = _editor.config_from_state
evaluate_edit = _editor.evaluate_edit


def _filled_patch(points, name="Impeller disk"):
    """Triangulate a display polygon without screening editable geometry."""
    vertices = np.asarray(points, dtype=float)
    if len(vertices) > 1 and np.array_equal(vertices[0], vertices[-1]):
        vertices = vertices[:-1]
    faces = []
    if len(vertices) >= 3:
        scale = max(1.0, float(np.max(np.abs(vertices))))
        tolerance = np.finfo(float).eps * scale**2 * 32
        area = np.sum(
            vertices[:, 0] * np.roll(vertices[:, 1], -1)
            - vertices[:, 1] * np.roll(vertices[:, 0], -1)
        )
        orientation = 1.0 if area >= 0 else -1.0
        remaining = list(range(len(vertices)))

        def cross(a, b):
            return a[..., 0] * b[..., 1] - a[..., 1] * b[..., 0]

        while len(remaining) > 3:
            found = False
            for local, middle in enumerate(remaining):
                first, last = (
                    remaining[local - 1],
                    remaining[(local + 1) % len(remaining)],
                )
                a, b, c = vertices[[first, middle, last]]
                if orientation * cross(b - a, c - a) <= tolerance:
                    continue
                others = [i for i in remaining if i not in (first, middle, last)]
                q = vertices[others]
                inside = (
                    (orientation * cross(b - a, q - a) >= -tolerance)
                    & (orientation * cross(c - b, q - b) >= -tolerance)
                    & (orientation * cross(a - c, q - c) >= -tolerance)
                )
                if np.any(inside):
                    continue
                faces.append([first, middle, last])
                remaining.pop(local)
                found = True
                break
            if not found:
                # Folded or collapsed exploratory outlines still get a finite
                # display fill; triangulation never rejects the design.
                faces.extend(
                    [remaining[0], remaining[i], remaining[i + 1]]
                    for i in range(1, len(remaining) - 1)
                )
                remaining = []
                break
        if len(remaining) == 3:
            faces.append(remaining)
    return {
        "name": name,
        "vertices": vertices.tolist(),
        "faces": faces,
        "points": vertices.tolist(),
        "closed": True,
        "color": "#808080",
        "opacity": 0.2,
    }


def overlay_data(geometry, disk, revision):
    """Read-only meridional context from the already accepted geometry, in mm."""
    spans = np.linspace(0.0, 1.0, 33)
    lines = []

    def add(name, color, points):
        values = np.asarray(points, dtype=float)
        if values.ndim == 2 and len(values) > 1:
            lines.append(
                {"name": name, "color": color, "points": (1000.0 * values).tolist()}
            )

    add("Inlet station", "#a8b6bf", geometry.channel.point(0.0, np.array([0.0, 1.0])))
    add("Outlet station", "#a8b6bf", geometry.channel.point(1.0, np.array([0.0, 1.0])))
    add("Leading edge", "#32946a", geometry.mapping.point(0.0, spans))
    add("Trailing edge", "#a8598d", geometry.mapping.point(1.0, spans))
    if getattr(geometry, "splitter", None) is not None:
        add(
            "Splitter leading edge",
            "#d18b20",
            np.array(
                [
                    geometry.splitter.mapping.section(float(span)).point(0.0)
                    for span in spans
                ]
            ),
        )
    nose = getattr(disk, "nose_profile_zr", None)
    if nose is not None:
        add("Hub nose", "#c88a2c", nose)
    continuation = disk.metadata.get("hub_continuation_profile_zr_m")
    if continuation is not None and disk.metadata.get("hub_continuation_active", True):
        add("Hub continuation", "#8b6b3c", continuation)
    patches = [_filled_patch(1000.0 * np.asarray(disk.profile_zr))]
    nose_scene = wall_handles.nose_scene(geometry.config, disk)
    backface_scene = wall_handles.backface_scene(geometry.config, disk)
    add("Disk backface", "#70577e", np.asarray(backface_scene["curve"]) / 1000)
    return {
        "revision": revision,
        "fingerprint": geometry.fingerprint,
        "wall_identity": identity(geometry.config),
        "wall_curves": {
            name: (
                1000 * getattr(geometry.channel, name).point(np.linspace(0, 1, 161))
            ).tolist()
            for name in ("hub", "shroud")
        },
        "parameter_handles": wall_handles.descriptors(
            geometry.config, channel=geometry.channel
        ),
        "wall_control_points": wall_handles.control_points(
            geometry.config, channel=geometry.channel
        ),
        "lines": lines,
        "patches": patches,
        "nose_tip_radius_m": disk.metadata["nose_tip_radius_m"],
        **{
            key: value
            for key, value in backface_scene.items()
            if key not in ("curve", "profile")
        },
        **{
            key: value
            for key, value in nose_scene.items()
            if key not in ("curve", "continuation")
        },
    }


def apply_commit(config, commit=None, *, clear=False):
    """Validate a snapshot against the current draft's wall configuration.

    This returns a candidate and does not publish state. The parent app remains
    the sole writer of accepted geometry. Unrelated blade edits are
    preserved from the current draft instead of the editor's older host config.
    """
    if clear:
        candidate = deepcopy(config)
        candidate["control_point_displacements"] = {}
        return _ChannelModel.build_geometry(candidate)[0]
    if not isinstance(commit, dict):
        raise ValueError("Wait for the wall editor to load before applying edits.")
    if commit.get("error"):
        raise ValueError(str(commit["error"]))
    if commit.get("identity") != identity(config):
        raise ValueError(
            "Engineering inputs changed. Wait for the refreshed editor and apply again."
        )
    if "parameter_edit" in commit:
        edit = commit["parameter_edit"]
        if not isinstance(edit, dict):
            raise ValueError(
                "The engineering handle edit is missing its parameter request."
            )
        return wall_handles.edit(
            config,
            edit.get("name"),
            edit.get("index"),
            edit.get("position"),
            mode=edit.get("mode", "reach"),
            angle_deg=edit.get("angle_deg"),
            nose_handle=edit.get("nose_handle"),
            parameter_delta=edit.get("parameter_delta"),
        )
    if "wall_restore" in commit:
        snapshot = commit["wall_restore"]
        required = set(WALL_IDENTITY_FIELDS) - {"disk", "meridional_family"}
        if (
            not isinstance(snapshot, dict)
            or not required.issubset(snapshot)
            or not set(snapshot).issubset(WALL_IDENTITY_FIELDS)
        ):
            raise ValueError(
                "Wall history needs exactly the four wall groups and optional disk/family settings."
            )
        if any(
            not isinstance(value, dict)
            for key, value in snapshot.items()
            if key != "meridional_family"
        ):
            raise ValueError("Wall history configuration groups must be mappings.")
        candidate = deepcopy(config)
        candidate.pop("meridional_family", None)
        candidate.update(deepcopy(snapshot))
        return _ChannelModel.build_geometry(candidate)[0]
    if not isinstance(commit.get("state"), dict):
        raise ValueError("The wall editor snapshot is missing its geometry state.")
    return config_from_state(config, commit["state"])


def _preview_controls(config, *, nose_tip_radius_m=None):
    """Return display values and limits without constructing any geometry."""
    values, limits = {}, {}
    for path in controls.FIELD_PATHS:
        if not path.startswith(("dimensions.", "hub.", "shroud.", "disk.")):
            continue
        if path.split(".", 1)[0] not in config:
            continue
        native = (
            nose_tip_radius_m
            if path == "disk.nose_tip_radius_m" and nose_tip_radius_m is not None
            else controls.get_value(config, path)
        )
        value = controls.to_display(path, native)
        values[path] = value
        if value is None:
            continue
        spec = controls.FIELD_SPECS[path]
        maximum = controls.slider_maximum(config, path, value)
        if maximum > 1e12:
            # A perpendicular chord projection makes physical reach per unit
            # proportion zero. Use a useful finite slider exploration range.
            maximum = max(spec["max"], value)
        limits[path] = {"min": min(spec["min"], value), "max": maximum}
    return values, limits


def register(app, config, overlay=None, *, native=True):
    """Return native editor layout and register its local preview transport.

    Host layout must provide draft-config, impeller-wall-revision, wall-commit,
    wall-notice, wall-apply and wall-clear. The wall revision changes only for
    channel/disk inputs and explicit refresh actions, so unrelated edits retain drags.
    The host owns wall-commit/wall-clear application callbacks.
    """
    prefix = app.config.routes_pathname_prefix.rstrip("/")

    @app.server.route(prefix + "/_impeller_walls/parameter", methods=["POST"])
    def parameter_preview():
        try:
            payload = request.get_json()
            source = payload["config"]
            if payload.get("identity") != identity(source):
                raise ValueError(
                    "Engineering inputs changed. Wait for the refreshed editor."
                )
            nose_scene, nose, backface_scene = None, None, None
            if payload.get("name") == "backface":
                if payload.get("mode", "reach") != "reach":
                    raise ValueError(
                        "Backface handles change one physical dimension at a time."
                    )
                context = payload.get("backface_context")
                if (
                    context is None
                    and overlay
                    and overlay.get("wall_identity") == identity(source)
                ):
                    context = overlay.get("backface_context")
                candidate, backface_scene = wall_handles.backface_preview(
                    source,
                    payload.get("position"),
                    index=payload.get("index"),
                    context=context,
                )
                values, limits = _preview_controls(candidate)
                source_values, source_limits = _preview_controls(source)
                paths = {
                    "disk.back_thickness_m",
                    "disk.backface_center_depth_m",
                    "disk.backface_transition_radius_m",
                }
                return jsonify(
                    config=candidate,
                    identity=identity(candidate),
                    backface_context=backface_scene["backface_context"],
                    backface_handles=backface_scene["backface_handles"],
                    backface_control_points=backface_scene["backface_control_points"],
                    curves={"backface": backface_scene["curve"]},
                    patches=[_filled_patch(backface_scene["profile"])],
                    control_values={path: values[path] for path in paths},
                    control_limits={path: limits[path] for path in paths},
                    source_control_values={path: source_values[path] for path in paths},
                    source_control_limits={path: source_limits[path] for path in paths},
                )
            if payload.get("name") == "nose":
                if (
                    isinstance(payload.get("index"), bool)
                    or not isinstance(payload.get("index"), int)
                    or payload.get("index") not in (0, 1)
                    or payload.get("mode", "reach") != "reach"
                ):
                    raise ValueError(
                        "Select an axial nose length or tip radius handle."
                    )
                context = payload.get("nose_handle")
                if (
                    context is None
                    and overlay
                    and overlay.get("wall_identity") == identity(source)
                ):
                    context = overlay.get("nose_handle")
                candidate, nose_scene, nose = wall_handles.nose_preview(
                    source,
                    payload.get("position"),
                    index=payload["index"],
                    context=context,
                    parameter_delta=payload.get("parameter_delta"),
                )
                source = wall_handles.promote_config(source)
            else:
                source, source_channel, _, _ = _ChannelModel.build_geometry(source)
                candidate = wall_handles.edit(
                    source,
                    payload.get("name"),
                    payload.get("index"),
                    payload.get("position"),
                    mode=payload.get("mode", "reach"),
                    angle_deg=payload.get("angle_deg"),
                    channel=source_channel,
                )
            candidate, channel, _, _ = _ChannelModel.build_geometry(candidate)
            samples = np.linspace(0.0, 1.0, 121)
            values, limits = _preview_controls(candidate)
            source_values, source_limits = _preview_controls(
                source,
                nose_tip_radius_m=(
                    (context or {}).get("nose_tip_radius_m")
                    if payload.get("name") == "nose"
                    else None
                ),
            )
            packet = {
                "config": candidate,
                "identity": identity(candidate),
                "parameter_handles": wall_handles.descriptors(
                    candidate, channel=channel
                ),
                "wall_control_points": wall_handles.control_points(
                    candidate, channel=channel
                ),
                "control_values": values,
                "control_limits": limits,
                "source_control_values": source_values,
                "source_control_limits": source_limits,
                "curves": {
                    name: (getattr(channel, name).point(samples) * 1000).tolist()
                    for name in ("hub", "shroud")
                },
            }
            if nose_scene is not None:
                packet.update(
                    {
                        key: value
                        for key, value in nose_scene.items()
                        if key not in ("curve", "continuation")
                    }
                )
                packet["curves"]["nose"] = nose
                packet["curves"]["hub_continuation"] = nose_scene["continuation"]
            if not payload.get("preview_only"):
                packet["scene"] = make_scene(
                    candidate, previous_state=payload.get("state")
                )
            response = jsonify(packet)
            response.headers["Cache-Control"] = "no-store"
            return response
        except (ValueError, TypeError, KeyError, IndexError, OverflowError) as error:
            return jsonify(error=str(error)), 400

    if not native:
        return html.Div(
            [
                html.Div(
                    [
                        html.H2("Meridional channel shape"),
                        html.Div(
                            [
                                html.Button(
                                    "Fit", id="impeller-wall-fit", type="button"
                                ),
                                html.Button(
                                    "Undo",
                                    id="impeller-wall-undo",
                                    type="button",
                                    disabled=True,
                                ),
                                html.Button(
                                    "Redo",
                                    id="impeller-wall-redo",
                                    type="button",
                                    disabled=True,
                                ),
                            ],
                            className="impeller-plot-actions",
                        ),
                    ],
                    className="impeller-plot-heading",
                ),
                html.Div(
                    id="impeller-meridional-plot",
                    className="impeller-three-plot",
                    style={"height": "440px"},
                ),
                html.Div(id="wall-notice", role="status", style={"display": "none"}),
                html.Button("Apply", id="wall-apply", style={"display": "none"}),
            ],
            className="impeller-meridional-three-host",
        )

    return _editor.register(
        app,
        config,
        base="/_impeller_walls",
        manage_commit=False,
        refresh_trigger="impeller-wall-revision",
        overlay=overlay,
        overlay_store="impeller-channel-overlay",
        ack_store="impeller-wall-ack",
        retry_store="impeller-wall-retry",
    )
