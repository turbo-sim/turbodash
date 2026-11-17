"""Validated, UI-independent operations for the impeller workbench."""

import base64
import binascii
from collections import OrderedDict
from copy import deepcopy
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import RLock

import yaml

from turbodash.geometry.impeller import build_impeller, load_config, normalize_config
from turbodash.geometry.impeller.config import config_fingerprint
from turbodash.geometry.impeller.disk import build_disk
from turbodash.geometry.impeller.printing import export_printable_stl

DEFAULT_CASE = (
    Path(__file__).resolve().parents[3]
    / "development"
    / "impeller"
    / "examples"
    / "reversible_impeller_zero_rake.yaml"
)


def default_config(path=None):
    use_default = path is None
    path = Path(path) if path is not None else DEFAULT_CASE
    if not path.is_file():
        raise ValueError(
            "Supply --config with an impeller YAML, or run from the Turbodash checkout containing development/impeller/examples."
        )
    from .wall_handles import promote_config

    config = load_config(path)
    if use_default:
        config["sections"][-1]["thickness"]["maximum_thickness_m"] = (
            0.8 * config["sections"][0]["thickness"]["maximum_thickness_m"]
        )
        config["meridional_family"] = "cubic_bezier"
        diameter = 2 * config["dimensions"]["outlet_radius"]
        config.setdefault("disk", {}).update(
            nose_length_m=0.09,
            nose_tip_radius_m=0.28,
            bore_radius_m=0.0,
            back_thickness_m=0.015 * diameter,
            backface_center_depth_m=0.055 * diameter,
            backface_transition_radius_m=0.5 * config["dimensions"]["outlet_radius"],
        )
        for section in config["sections"]:
            section["camberline"]["family"] = "turning"
        from .thickness_controls import select_family, select_trailing_edge_shape

        config = select_family(config, "naca", "all")
        config = select_trailing_edge_shape(config, "rounded")
    return promote_config(shared_section_families(config))


def shared_section_families(config):
    """Use the hub's angle and thickness families throughout the app design.

    Section dimensions and shaping values stay independent. The hub also
    supplies the shared turning interpolation when reading older mixed files.
    """
    from . import angle_handles, thickness_controls
    from turbodash.geometry.impeller.angles import family_of as angle_family
    from turbodash.geometry.blade_parametrization.thickness_models import (
        family_of as thickness_family,
    )

    config = normalize_config(config)
    hub = config["sections"][0]
    family = angle_family(hub["camberline"])
    interpolation = hub["camberline"].get("interpolation", "angle")
    if any(
        angle_family(section["camberline"]) != family
        or (
            family == "turning"
            and section["camberline"].get("interpolation", "angle") != interpolation
        )
        for section in config["sections"]
    ):
        config = angle_handles.select_family(config, family, "all")
    family = thickness_family(hub["thickness"])
    if any(
        thickness_family(section["thickness"]) != family
        for section in config["sections"]
    ):
        config = thickness_controls.select_family(config, family, "all")
    if family == "naca":
        edge = hub["thickness"].get("trailing_edge_shape", "cut_off")
        if any(
            section["thickness"].get("trailing_edge_shape", "cut_off") != edge
            for section in config["sections"]
        ):
            config = thickness_controls.select_trailing_edge_shape(config, edge)
    return config


_completed_geometry = OrderedDict()
_completed_geometry_lock = RLock()


def _completed_key(config):
    # JSON.stringify spells integral floats as integers, including provenance
    # metadata that configuration normalization intentionally preserves. A view
    # request must find the initial Python result after that browser roundtrip.
    def canonical(value):
        if isinstance(value, dict):
            return {key: canonical(item) for key, item in value.items()}
        if isinstance(value, (list, tuple)):
            return [canonical(item) for item in value]
        if isinstance(value, float) and value.is_integer():
            return int(value)
        return value

    return json.dumps(
        canonical(config), sort_keys=True, separators=(",", ":"), allow_nan=False
    )


def clear_completed_geometry_cache():
    """Release the bounded app cache of fully evaluated blade/disk results."""
    with _completed_geometry_lock:
        _completed_geometry.clear()


def validate_config(config):
    """Build one Python result per design and return an isolated snapshot.

    Release validation, engineering plots, and the independent 3-D payload use
    the same completed calculation. Private templates never escape this cache.
    Raw meridional drag previews do not call this function.
    """
    from .wall_handles import promote_config

    config = promote_config(shared_section_families(config))
    key = _completed_key(config)
    with _completed_geometry_lock:
        geometry = _completed_geometry.get(key)
        if geometry is None:
            geometry = _build_config(config)
            _completed_geometry[key] = geometry
            # Automatic disk dimensions resolve into explicit saved inputs.
            _completed_geometry[_completed_key(geometry.config)] = geometry
            while len(_completed_geometry) > 8:
                _completed_geometry.popitem(last=False)
        _completed_geometry.move_to_end(key)
    return deepcopy(geometry)


def cached_geometry(config, fingerprint=None):
    """Return an accepted geometry snapshot without starting a calculation.

    View-only requests must use an already completed blade and disk. A stale
    or evicted design asks the client to wait for normal geometry acceptance.
    """
    from .wall_handles import promote_config

    key = _completed_key(promote_config(shared_section_families(config)))
    with _completed_geometry_lock:
        geometry = _completed_geometry.get(key)
        if geometry is None:
            raise ValueError("Wait for the current geometry before changing span.")
        if fingerprint is not None and fingerprint != geometry.fingerprint:
            raise ValueError(
                "The displayed geometry changed; wait for its current span."
            )
        _completed_geometry.move_to_end(key)
        return deepcopy(geometry)


def _build_config(config):
    """Evaluate a cache miss, including the bounded display disk."""
    from .wall_handles import validate_tangent_reaches

    validate_tangent_reaches(config)
    for key, maximum in (
        ("streamwise_points", 641),
        ("spanwise_points", 65),
        ("integration_points", 10001),
    ):
        if config["numerics"][key] > maximum:
            raise ValueError(
                f"Interactive {key} must be <= {maximum}; use the scripts for larger studies."
            )
    if config["blade_count"] > 120:
        raise ValueError("The interactive viewer supports up to 120 main blades.")
    geometry = build_impeller(config)
    disk_config = config.get("disk")
    resolve_disk = disk_config is None or any(
        disk_config.get(key) is None
        for key in ("bore_radius_m", "back_thickness_m", "nose_length_m")
    )
    disk = build_disk(
        geometry,
        stream_samples=101 if not resolve_disk else 41,
        angular_samples=16,
        nose_samples=81,
        include_root_stations=resolve_disk,
        validate_geometry=False,
    )
    if resolve_disk:
        # Retain the established migration for automatic body dimensions.
        # An omitted nose radius stays automatic until an explicit nose edit;
        # its exact current value is supplied separately in display metadata.
        config["disk"] = dict(config.get("disk", {}))
        config["disk"].update(
            {
                key: disk.metadata.get(key, 0.0)
                for key in ("bore_radius_m", "back_thickness_m", "nose_length_m")
            }
        )
        # These display-body settings do not change the already built blade.
        geometry.config = config
        geometry.fingerprint = config_fingerprint(config)
        if geometry.splitter is not None:
            geometry.splitter.config = config
            geometry.splitter.fingerprint = geometry.fingerprint
    # Keep one display disk for figures and the independent 3-D preview; this
    # app-only attachment never changes the accepted configuration or exports.
    geometry._app_disk = disk
    return geometry


def uploaded_config(contents):
    """Parse and fully validate a local YAML before replacing any app state."""
    try:
        encoded = contents.split(",", 1)[1]
        if len(encoded) > 1_400_000:
            raise ValueError("Choose a YAML file smaller than 1 MB.")
        text = base64.b64decode(encoded, validate=True).decode("utf-8-sig")
        return validate_config(yaml.safe_load(text)).config
    except (IndexError, AttributeError, binascii.Error, UnicodeError) as error:
        raise ValueError("Could not read the uploaded YAML file.") from error
    except yaml.YAMLError as error:
        raise ValueError(f"Invalid YAML: {error}") from error


def evaluate(config, revision, *, include_viewer=True, scene_span=0.0):
    """Return native engineering scenes, optionally with a display preview.

    The interactive app omits the 3-D payload so engineering curves can be
    accepted first. Its independent display request reuses the completed
    geometry. Other callers can include the bounded display in this packet;
    display-mesh failures leave its valid 2-D scenes available. Raw pointer
    previews bypass both full-release calculations.
    """
    from . import plots, viewer, walls

    try:
        geometry = validate_config(config)
        packet = {
            "valid": True,
            "revision": revision,
            "config": geometry.config,
            "fingerprint": geometry.fingerprint,
            "plots": plots.build_scenes(geometry, display_points=601, span=scene_span),
            "meridional": walls.overlay_data(geometry, geometry._app_disk, revision),
            "warnings": geometry.diagnostics["warnings"],
        }
        if include_viewer:
            try:
                packet["viewer"] = viewer.payload(geometry, disk=geometry._app_disk)
            except (ValueError, TypeError, KeyError, IndexError, OverflowError) as error:
                packet["viewer_error"] = str(error)
        return packet
    except (ValueError, TypeError, KeyError, IndexError, OverflowError) as error:
        return {"valid": False, "revision": revision, "error": str(error)}


def preview(config, revision):
    """Build only the bounded display payload for the matching accepted input."""
    from . import viewer

    try:
        geometry = validate_config(config)
        return {
            "valid": True,
            "revision": revision,
            "fingerprint": geometry.fingerprint,
            "viewer": viewer.payload(geometry, disk=geometry._app_disk),
        }
    except (ValueError, TypeError, KeyError, IndexError, OverflowError) as error:
        return {"valid": False, "revision": revision, "error": str(error)}


def downloadable_yaml(accepted, revision):
    """Never label the previous valid configuration as an invalid/new draft."""
    if not accepted or accepted.get("revision") != revision:
        raise ValueError("Wait for a valid current geometry before saving YAML.")
    return yaml.safe_dump(shared_section_families(accepted["config"]), sort_keys=False)


def downloadable_stl(accepted, revision):
    """Export exactly one accepted design, with full sampling and mm units."""
    if not accepted or accepted.get("revision") != revision:
        raise ValueError("Wait for a valid current geometry before exporting STL.")
    config = normalize_config(accepted["config"])
    fingerprint = config_fingerprint(config)
    if fingerprint != accepted.get("fingerprint"):
        raise ValueError("The accepted geometry changed; rebuild before exporting STL.")
    geometry = validate_config(config)
    if geometry.fingerprint != fingerprint:
        raise ValueError("Resolve the disk controls before exporting STL.")
    filename = f"impeller_{fingerprint[:12]}_mm.stl"
    with TemporaryDirectory(prefix="turbodash-impeller-stl-") as directory:
        destination = Path(directory) / filename
        record = export_printable_stl(geometry, destination)
        content = base64.b64encode(destination.read_bytes()).decode("ascii")
    return {
        "download": {
            "content": content,
            "filename": filename,
            "type": "model/stl",
            "base64": True,
        },
        "dimensions_mm": record["dimensions_mm"],
    }


def stl_export_packet(request):
    """Always finish the browser's export transaction, including failures."""
    packet = {
        "request_id": request.get("request_id"),
        "revision": request.get("revision"),
        "fingerprint": request.get("fingerprint"),
    }
    try:
        return {
            **packet,
            "valid": True,
            **downloadable_stl(request, packet["revision"]),
        }
    except (
        ValueError,
        TypeError,
        KeyError,
        IndexError,
        OverflowError,
        ImportError,
        OSError,
        RuntimeError,
    ) as error:
        return {**packet, "valid": False, "error": str(error)}


def turbogrid_export_packet(request):
    """Export the accepted geometry and return its identity with every result."""
    from turbodash.io.turbogrid_impeller import export_impeller_turbogrid_zip

    packet = {
        name: request.get(name) for name in ("request_id", "revision", "fingerprint")
    }
    try:
        config = normalize_config(request["config"])
        if config_fingerprint(config) != packet["fingerprint"]:
            raise ValueError(
                "The accepted geometry changed; rebuild before exporting TurboGrid."
            )
        geometry = validate_config(config)
        if geometry.fingerprint != packet["fingerprint"]:
            raise ValueError("Resolve the geometry controls before exporting TurboGrid.")
        archive = export_impeller_turbogrid_zip(geometry)
        return {
            **packet,
            "valid": True,
            "download": {
                "content": base64.b64encode(archive).decode("ascii"),
                "filename": f"impeller_turbogrid_{geometry.fingerprint[:12]}.zip",
                "type": "application/zip",
                "base64": True,
            },
        }
    except (
        ValueError,
        TypeError,
        KeyError,
        IndexError,
        OverflowError,
        OSError,
        RuntimeError,
    ) as error:
        return {**packet, "valid": False, "error": str(error)}
