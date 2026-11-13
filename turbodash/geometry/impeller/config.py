"""Portable, SI-valued inputs for the explicit shrouded impeller model."""

from collections.abc import Mapping
from copy import deepcopy
from dataclasses import asdict
import hashlib
import json
from numbers import Integral, Real
from pathlib import Path

import numpy as np
import yaml

from ..blade_parametrization.parameters import (
    DEFAULTS,
    FIELD_SPECS,
    _validate_value,
)
from ..blade_parametrization.thickness import fullness_coefficients
from ..blade_parametrization.thickness_models import (
    family_of as thickness_family_of,
    resolved_thickness,
    EXTRA_FIELDS as THICKNESS_EXTRA_FIELDS,
)
from .angles import CAMBER_FIELDS, EXTRA_FIELDS, family_of, normalize_camber
from .meridional import (
    BladeEdges,
    MeanlineDimensions,
    WallShape,
    normalize_displacements,
)

_LENGTH_KEYS = (
    "maximum_thickness",
    "leading_edge_thickness",
    "trailing_edge_thickness",
)
_THICKNESS_DEFAULTS = {
    key: value
    for key, value in DEFAULTS["thickness"].items()
    if not key.endswith("_ratio")
}
_THICKNESS_DEFAULTS.update(
    leading_edge_fraction=0.08,
    trailing_edge_fraction=0.08,
    trailing_edge_rounding_exponent=3.0,
)
_NUMERICS = dict(streamwise_points=161, spanwise_points=17, integration_points=2001)


def _mapping(value, name, allowed):
    if not isinstance(value, Mapping):
        raise ValueError(f"{name} must be a mapping.")
    unknown = set(value) - set(allowed)
    if unknown:
        raise ValueError(f"Unknown {name} fields: {sorted(map(str, unknown))}.")
    return deepcopy(dict(value))


def _number(value, name):
    if isinstance(value, bool) or not isinstance(value, Real) or not np.isfinite(value):
        raise ValueError(f"{name} must be a finite real number.")
    return 0.0 if value == 0 else float(value)


def _physical_fields(values, group):
    """Canonical float scalars survive JSON's integer and signed-zero spelling."""
    return {
        key: None if value is None else _number(value, f"{group}.{key}")
        for key, value in values.items()
    }


def _section_thickness(section, length_m):
    """Convert validated, interpolated physical controls to scalar-law ratios.

    Scalar domains were checked at the configuration boundary and remain valid
    under span interpolation. The maintained thickness kernel still checks its
    coupled fullness denominator at every evaluated span. Signed body
    thickness remains editable in the impeller's exploratory shape model.
    """
    thickness = (
        dict(section["thickness"])
        if thickness_family_of(section["thickness"]) == "denton"
        and section["thickness"].get("specification", "dimensional") == "dimensional"
        else resolved_thickness(section["thickness"], length_m)
    )
    for name in _LENGTH_KEYS:
        thickness[name + "_ratio"] = thickness.pop(name + "_m") / length_m
    return thickness


def section_parameters(section, length_m=1.0):
    """Adapt physical thickness controls to the maintained section scalar laws.

    The law's ratios are multiplied by length_m by the caller. Only its scalar
    camber/thickness kernels are used; its axial/radial mapping is not reused.
    """
    # ParameterState is an editable-source/provenance abstraction: constructing
    # it resolves and validates once, and resolve_parameters resolves it again.
    # Here only two scalar-law groups are inputs; the other groups are fixed
    # maintained defaults. Validate each supplied field once using that same
    # validator, retaining canonical scalar types and coupled fullness checks.
    values = {group: dict(fields) for group, fields in DEFAULTS.items()}
    for group, fields in (
        ("camberline", section["camberline"]),
        (
            "thickness",
            (
                _section_thickness(section, length_m)
                if thickness_family_of(section["thickness"]) == "denton"
                else {}
            ),
        ),
    ):
        for key, value in fields.items():
            if (group == "camberline" and key in EXTRA_FIELDS) or (
                group == "thickness"
                and key in THICKNESS_EXTRA_FIELDS
                and key not in DEFAULTS["thickness"]
            ):
                continue
            path = f"{group}.{key}"
            if path not in FIELD_SPECS:
                raise ValueError(f"Unknown parameter: {path}.")
            if group == "thickness" and key in {
                "maximum_thickness_ratio",
                "leading_edge_thickness_ratio",
                "trailing_edge_thickness_ratio",
            }:
                # Signed and zero thickness amplitudes define finite normal
                # offsets. They are editable in the impeller without changing
                # the stricter generic turbine parameter model.
                values[group][key] = _number(value, path)
            else:
                values[group][key] = _validate_value(path, value)
    if thickness_family_of(section["thickness"]) == "denton":
        fullness_coefficients(values["thickness"])
    return values


def normalize_config(data):
    """Resolve defaults and reject unknown or unsupported controls without mutation."""
    allowed = {
        "schema_version",
        "name",
        "source",
        "dimensions",
        "hub",
        "shroud",
        "control_point_displacements",
        "meridional_family",
        "blade_edges",
        "blade_count",
        "sections",
        "inlet_interpolation",
        "construction",
        "numerics",
        "rake",
        "disk",
    }
    data = _mapping(data, "configuration", allowed)
    if (
        type(data.get("schema_version", 1)) is not int
        or data.get("schema_version", 1) != 1
    ):
        raise ValueError("Impeller schema_version must be 1.")
    result = {
        "schema_version": 1,
        "name": data.get("name", "Shrouded impeller"),
        "source": deepcopy(data.get("source", {})),
    }
    if not isinstance(result["name"], str) or not isinstance(result["source"], Mapping):
        raise ValueError("name must be text and source must be a provenance mapping.")
    try:
        result["dimensions"] = _physical_fields(
            asdict(MeanlineDimensions(**data["dimensions"])), "dimensions"
        )
        for name in ("hub", "shroud"):
            wall_fields = asdict(WallShape(**data.get(name, {})))
            # Absent Cartesian lengths retain both legacy curve semantics and
            # their serialized identity, including historical fingerprints.
            for key in ("inlet_tangent_length_m", "outlet_tangent_length_m"):
                if wall_fields[key] is None:
                    wall_fields.pop(key)
            result[name] = _physical_fields(wall_fields, name)
        result["blade_edges"] = _physical_fields(
            asdict(BladeEdges(**data.get("blade_edges", {}))), "blade_edges"
        )
    except (KeyError, TypeError) as error:
        raise ValueError(f"Invalid channel inputs: {error}") from error
    result["control_point_displacements"] = normalize_displacements(
        data.get("control_point_displacements")
    )
    if "meridional_family" in data:
        family = data["meridional_family"]
        if not isinstance(family, str) or family not in (
            "ellipse",
            "cubic_bezier",
            "quintic_bezier",
            "smooth_bezier",
        ):
            raise ValueError(
                "meridional_family must be ellipse, cubic_bezier, "
                "quintic_bezier, or smooth_bezier."
            )
        result["meridional_family"] = family
    count = data.get("blade_count")
    if isinstance(count, bool) or not isinstance(count, Integral) or count < 2:
        raise ValueError("blade_count must be an integer >= 2.")
    result["blade_count"] = int(count)
    construction = _mapping(
        data.get("construction", {}),
        "construction",
        {"shrouded", "splitters", "splitter_length_fraction"},
    )
    result["construction"] = {"shrouded": True, "splitters": False} | construction
    if result["construction"]["shrouded"] is not True:
        raise ValueError("This implementation supports shrouded blades only.")
    if type(result["construction"]["splitters"]) is not bool:
        raise ValueError("construction.splitters must be a boolean.")
    if (
        result["construction"]["splitters"]
        or "splitter_length_fraction" in construction
    ):
        fraction = construction.get("splitter_length_fraction", 0.7)
        if (
            isinstance(fraction, (bool, np.bool_))
            or not isinstance(fraction, Real)
            or not np.isfinite(fraction)
            or not 0 < fraction <= 1
        ):
            raise ValueError(
                "construction.splitter_length_fraction must be greater than zero and at most one."
            )
        result["construction"]["splitter_length_fraction"] = float(fraction)
    result["inlet_interpolation"] = data.get("inlet_interpolation", "tangent_radius")
    if result["inlet_interpolation"] not in ("tangent_radius", "angle_span"):
        raise ValueError("inlet_interpolation must be tangent_radius or angle_span.")
    rake = {"mode": "free", "angle_deg": 0.0, "reference_azimuth_deg": None}
    rake.update(_mapping(data.get("rake", {}), "rake", rake))
    if rake["mode"] == "preserve_le":
        raise ValueError(
            "rake.mode 'preserve_le' has been removed. Use 'trailing_edge' to "
            "prescribe rake while retaining the angle laws and allowing LE lean, "
            "or 'free' to prescribe LE stacking."
        )
    if rake["mode"] not in ("free", "trailing_edge"):
        raise ValueError("rake.mode must be free or trailing_edge.")
    rake["angle_deg"] = _number(rake["angle_deg"], "rake.angle_deg")
    if not -90 < rake["angle_deg"] < 90:
        raise ValueError("rake.angle_deg must lie strictly between -90 and 90 degrees.")
    if rake["reference_azimuth_deg"] is not None:
        rake["reference_azimuth_deg"] = _number(
            rake["reference_azimuth_deg"], "rake.reference_azimuth_deg"
        )
    if rake["mode"] == "free" and (
        rake["angle_deg"] != 0 or rake["reference_azimuth_deg"] is not None
    ):
        raise ValueError(
            "An explicit rake angle/reference requires trailing_edge mode."
        )
    result["rake"] = rake
    # Disk controls are optional so historical aerodynamic-only files keep
    # their identity. When supplied, they travel with YAML and app exports.
    if "disk" in data:
        disk = {
            "bore_radius_m": 0.0,
            "nose_length_m": 0.0,
            "back_thickness_m": None,
            "nose_tip_radius_m": None,
        }
        backface_fields = {"backface_center_depth_m", "backface_transition_radius_m"}
        disk.update(_mapping(data["disk"], "disk", set(disk) | backface_fields))
        shaped_backface = bool(backface_fields & set(disk))
        # Omitted automatic roundness does not change historical identities.
        if disk["nose_tip_radius_m"] is None:
            disk.pop("nose_tip_radius_m")
        for key, value in disk.items():
            if value is None and key == "back_thickness_m":
                continue
            disk[key] = _number(value, f"disk.{key}")
            if key in backface_fields or (
                key == "back_thickness_m" and shaped_backface
            ):
                continue
            if disk[key] < 0 or (
                key in ("back_thickness_m", "nose_tip_radius_m") and disk[key] == 0
            ):
                raise ValueError(
                    f"disk.{key} must be nonnegative (back thickness and tip radius strictly positive)."
                )
        if disk["nose_length_m"] > 0 and disk["bore_radius_m"] > 0:
            raise ValueError(
                "A rounded nose requires disk.bore_radius_m=0 (solid centre)."
            )
        result["disk"] = disk
    result["numerics"] = _NUMERICS | _mapping(
        data.get("numerics", {}), "numerics", _NUMERICS
    )
    for name, minimum in (
        ("streamwise_points", 41),
        ("spanwise_points", 3),
        ("integration_points", 201),
    ):
        value = result["numerics"][name]
        if (
            isinstance(value, bool)
            or not isinstance(value, Integral)
            or value < minimum
        ):
            raise ValueError(f"numerics.{name} must be an integer >= {minimum}.")
        result["numerics"][name] = int(value)
    sections = data.get("sections")
    if not isinstance(sections, (list, tuple)) or len(sections) < 2:
        raise ValueError(
            "sections requires at least independent hub and shroud controls."
        )
    result["sections"] = []
    for index, section in enumerate(sections):
        section = _mapping(
            section,
            f"sections[{index}]",
            {"v", "camberline", "thickness", "stacking_offset_deg"},
        )
        v = _number(section.get("v"), "section.v")
        camber = _mapping(section.get("camberline", {}), "camberline", CAMBER_FIELDS)
        if not {"inlet_metal_angle_deg", "outlet_metal_angle_deg"} <= set(camber):
            raise ValueError(
                "Each section needs independent inlet and outlet metal angles."
            )
        camber = normalize_camber(camber)
        supplied_thickness = _mapping(
            section.get("thickness", {}),
            "thickness",
            set(_THICKNESS_DEFAULTS)
            | {k + "_m" for k in _LENGTH_KEYS}
            | set(THICKNESS_EXTRA_FIELDS),
        )
        if supplied_thickness.get("family") == "impeller":
            supplied_thickness["family"] = "naca"
        thickness_family = thickness_family_of(supplied_thickness)
        thickness = (
            _THICKNESS_DEFAULTS | supplied_thickness
            if thickness_family == "denton"
            else supplied_thickness
        )
        specification = thickness.get("specification", "dimensional")
        if specification not in ("dimensional", "normalized"):
            raise ValueError(
                "thickness.specification must be dimensional or normalized."
            )
        thickness = {
            key: (
                value
                if key in ("family", "specification", "trailing_edge_shape")
                else _number(value, f"thickness.{key}")
            )
            for key, value in thickness.items()
        }
        suffix = "_ratio" if specification == "normalized" else "_m"
        required = (
            _LENGTH_KEYS if thickness_family == "denton" else ("maximum_thickness",)
        )
        for name in required:
            if name + suffix not in thickness:
                raise ValueError(f"Each section needs {name+suffix}.")
        if thickness_family == "naca":
            resolved = resolved_thickness(thickness)
            thickness.setdefault(
                "maximum_thickness_location", resolved["maximum_thickness_location"]
            )
            for name in ("leading_edge_radius", "trailing_edge_thickness"):
                thickness.setdefault(name + suffix, resolved[name + "_m"])
            if thickness_family == "naca":
                thickness.setdefault("trailing_edge_wedge_angle_deg", 0.0)
                if thickness.get("trailing_edge_shape", "cut_off") not in (
                    "cut_off",
                    "rounded",
                ):
                    raise ValueError(
                        "thickness.trailing_edge_shape must be cut_off or rounded."
                    )
            if not 0 < thickness["maximum_thickness_location"] < 1:
                raise ValueError(
                    "maximum_thickness_location must lie strictly between 0 and 1."
                )
            if thickness["leading_edge_radius" + suffix] < 0:
                raise ValueError(
                    "Leading-edge radius must be nonnegative for the square-root nose."
                )
        else:
            for end in ("leading", "trailing"):
                if thickness[end + "_edge_fraction"] <= 0:
                    raise ValueError(
                        "Rounded ends require a positive rounding fraction."
                    )
        normalized = {
            "v": v,
            "camberline": camber,
            "thickness": thickness,
            "stacking_offset_deg": _number(
                section.get("stacking_offset_deg", 0), "stacking_offset_deg"
            ),
        }
        section_parameters(
            normalized
        )  # Reuse maintained scalar domains/coupled fullness checks.
        normalized["camberline"] = {
            key: (
                value
                if key in ("interpolation", "family")
                else _number(value, f"camberline.{key}")
            )
            for key, value in camber.items()
        }
        result["sections"].append(normalized)
    spans = [section["v"] for section in result["sections"]]
    if spans[0] != 0 or spans[-1] != 1 or np.any(np.diff(spans) <= 0):
        raise ValueError(
            "Section v values must strictly increase from hub=0 to shroud=1."
        )
    # Enforce portable finite metadata too; return defensive plain Python values.
    try:
        return json.loads(json.dumps(result, allow_nan=False))
    except (TypeError, ValueError) as error:
        raise ValueError(
            "Configuration and provenance must be finite JSON/YAML-compatible values."
        ) from error


def config_fingerprint(config):
    """Geometry identity, excluding descriptive name and source metadata."""
    inputs = {
        key: value for key, value in config.items() if key not in ("name", "source")
    }
    return hashlib.sha256(
        json.dumps(inputs, sort_keys=True, allow_nan=False).encode()
    ).hexdigest()


def load_config(path):
    with Path(path).open(encoding="utf-8") as stream:
        return normalize_config(yaml.safe_load(stream))


def save_config(config, path):
    Path(path).write_text(
        yaml.safe_dump(normalize_config(config), sort_keys=False), encoding="utf-8"
    )
