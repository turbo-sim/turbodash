"""Impeller configuration policy for the shared native wall editor.

Wall previews sample Python polynomials without arclength or feasibility work.
Nose previews reuse the accepted hub extension and the authoritative Python cap.
The app rebuilds blade and disk geometry only when editing finishes.
"""

from copy import deepcopy

import numpy as np
from flask import jsonify, request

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
        scene["control_values"], scene["control_limits"] = _preview_controls(config)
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
    nose = getattr(disk, "nose_profile_zr", None)
    if nose is not None:
        add("Hub nose", "#c88a2c", nose)
    patches = [
        {
            "name": "Impeller disk",
            "color": "#87949f",
            "opacity": 0.18,
            "closed": True,
            "points": (1000.0 * np.asarray(disk.profile_zr)).tolist(),
        }
    ]
    return {
        "revision": revision,
        "fingerprint": geometry.fingerprint,
        "wall_identity": identity(geometry.config),
        "lines": lines,
        "patches": patches,
        "nose_handle": wall_handles.nose_descriptor(geometry.config, disk),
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


def _preview_controls(config):
    """Return display values and limits without constructing any geometry."""
    values, limits = {}, {}
    for path in controls.FIELD_PATHS:
        if not path.startswith(("dimensions.", "hub.", "shroud.", "disk.")):
            continue
        if path.split(".", 1)[0] not in config:
            continue
        value = controls.to_display(path, controls.get_value(config, path))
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


def register(app, config, overlay=None):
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
            nose_handle, nose = None, None
            if payload.get("name") == "nose":
                if (
                    isinstance(payload.get("index"), bool)
                    or payload.get("index") != 0
                    or payload.get("mode", "reach") != "reach"
                ):
                    raise ValueError("Select the axial nose length handle.")
                context = payload.get("nose_handle")
                if (
                    context is None
                    and overlay
                    and overlay.get("wall_identity") == identity(source)
                ):
                    context = overlay.get("nose_handle")
                candidate, nose_handle, nose = wall_handles.nose_preview(
                    source, payload.get("position"), context=context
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
            source_values, source_limits = _preview_controls(source)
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
            if nose_handle is not None:
                packet["nose_handle"] = nose_handle
                packet["curves"]["nose"] = nose
            if not payload.get("preview_only"):
                packet["scene"] = make_scene(
                    candidate, previous_state=payload.get("state")
                )
            response = jsonify(packet)
            response.headers["Cache-Control"] = "no-store"
            return response
        except (ValueError, TypeError, KeyError, IndexError, OverflowError) as error:
            return jsonify(error=str(error)), 400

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
