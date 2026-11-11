"""Independent Cartesian checks of rake and inlet interpolation.

Run from the repository root with .venv/Scripts/python.exe.
This audits geometry, not velocity matching or aerodynamic performance.
"""

from copy import deepcopy
import json
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))

from turbodash.geometry.impeller import build_impeller, load_config
from turbodash.geometry.impeller.geometry import _build_section, _interpolate_section


def section(geometry, span, u=None):
    if u is None:
        return geometry.section(float(span), check_intersections=False)
    return _build_section(
        geometry.mapping,
        _interpolate_section(geometry.config, geometry.mapping, float(span)),
        np.asarray(u), geometry.config["numerics"]["integration_points"],
        geometry.blade_count, False, rake=geometry.rake_control,
    )


def cylindrical_components(point, derivative):
    radius = np.linalg.norm(point[:2])
    radial = np.dot(point[:2], derivative[:2]) / radius
    azimuthal = np.dot([-point[1], point[0]], derivative[:2]) / radius
    return radial, azimuthal, derivative[2]


def edge_rake(geometry, span, h=2e-5):
    point = section(geometry, span).camber[-1]
    derivative = (section(geometry, span+h).camber[-1]
                  - section(geometry, span-h).camber[-1])/(2*h)
    radial, azimuthal, axial = cylindrical_components(point, derivative)
    return float(np.degrees(np.arctan2(azimuthal, np.hypot(radial, axial))))


def inlet_tangent_angle(geometry, span, h=2e-5):
    values = section(geometry, span, [0, h, 2*h, 1]).camber
    derivative = (-3*values[0]+4*values[1]-values[2])/(2*h)
    radial, azimuthal, axial = cylindrical_components(values[0], derivative)
    return float(np.degrees(np.arctan2(azimuthal, np.hypot(radial, axial))))


def audit():
    config = load_config(ROOT / "development/impeller/examples/reversible_impeller_zero_rake.yaml")
    result = {"config": "reversible_impeller_zero_rake.yaml", "rake_cases": []}
    spans = np.array([.037, .137, .293, .413, .493, .617, .817, .963])
    for mode, angle in [("trailing_edge", 0), ("trailing_edge", -10),
                        ("trailing_edge", 10), ("preserve_le", 0),
                        ("preserve_le", -10), ("preserve_le", 10), ("free", 0)]:
        changed = deepcopy(config)
        changed["rake"] = {"mode": mode, "angle_deg": angle,
                           "reference_azimuth_deg": None}
        geometry = build_impeller(changed, check_intersections=False)
        values = np.array([edge_rake(geometry, v) for v in spans])
        seam_gap = float(np.max(np.linalg.norm(geometry.plus[:,-1]-geometry.minus[:,-1],axis=-1)))
        endpoint_errors = []
        for v in spans:
            sec = section(geometry, v)
            requested = sec.parameters["camberline"]["inlet_metal_angle_deg"]
            endpoint_errors.append(inlet_tangent_angle(geometry, v)-requested)
        result["rake_cases"].append({
            "mode": mode, "target_deg": angle if mode != "free" else None,
            "cartesian_rake_deg": values.tolist(),
            "max_cartesian_error_deg": float(np.max(abs(values-angle))) if mode != "free" else None,
            "max_cartesian_inlet_beta_error_deg": float(np.max(abs(np.asarray(endpoint_errors)))),
            "te_plus_minus_seam_gap_m": seam_gap,
            "reported_secant_error_deg": geometry.diagnostics["rake"]["max_abs_rake_error_deg"],
            "le_shroud_minus_hub_azimuth_deg": float(np.degrees(geometry.sections[-1].theta[0]-geometry.sections[0].theta[0])),
            "reference_azimuth_deg": geometry.diagnostics["rake"]["reference_azimuth_deg"],
            "feasible_reference_interval_deg": geometry.diagnostics["rake"]["feasible_reference_interval_deg"],
        })
        if mode == "trailing_edge" and angle == 0:
            default = geometry
    rh, rs = [default.mapping.point(0,v)[1] for v in [0,1]]
    rrms = float(np.sqrt((rh*rh+rs*rs)/2))
    vrms = float((rrms-rh)/(rs-rh))
    section_rms = section(default,vrms)
    inlet_radii = np.array([default.mapping.point(0,v)[1] for v in np.linspace(0,1,41)])
    inlet_angles = np.array([section(default,v).parameters["camberline"]["inlet_metal_angle_deg"] for v in np.linspace(0,1,41)])
    slope = float((np.tan(np.radians(inlet_angles[-1]))-np.tan(np.radians(inlet_angles[0])))/(rs-rh))
    intercept = float(np.tan(np.radians(inlet_angles[0]))-slope*rh)
    linear = deepcopy(config)
    linear["inlet_interpolation"] = "angle_span"
    angle_span = build_impeller(linear,check_intersections=False)
    result["inlet"] = {
        "hub_angle_deg": float(inlet_angles[0]), "shroud_angle_deg": float(inlet_angles[-1]),
        "rms_radius_m": rrms, "rms_span_coordinate": vrms,
        "rms_angle_deg": float(section_rms.parameters["camberline"]["inlet_metal_angle_deg"]),
        "source_rms_angle_deg": float(config["source"]["meanline_geometry"]["beta_1b"]),
        "geometric_midspan_angle_deg": float(section(default,.5).parameters["camberline"]["inlet_metal_angle_deg"]),
        "angle_span_rms_angle_deg": float(section(angle_span,vrms).parameters["camberline"]["inlet_metal_angle_deg"]),
        "tangent_radius_slope_per_m": slope, "tangent_radius_intercept": intercept,
        "max_affine_tangent_residual": float(np.max(abs(np.tan(np.radians(inlet_angles))-(slope*inlet_radii+intercept)))),
        "tan_beta_over_radius_range_per_m": [float(np.min(np.tan(np.radians(inlet_angles))/inlet_radii)),float(np.max(np.tan(np.radians(inlet_angles))/inlet_radii))],
    }
    # A swept/bowed TE verifies the general meridional-edge definition independently.
    changed=deepcopy(config)
    changed["dimensions"]["outlet_flow_angle_deg"]=80
    changed["hub"]["outlet_angle_deg"]=80
    changed["shroud"]["outlet_angle_deg"]=80
    changed["blade_edges"].update(trailing_hub=.93,trailing_shroud=.98,trailing_bow=.01)
    changed["rake"]={"mode":"trailing_edge","angle_deg":12.,"reference_azimuth_deg":-42.}
    swept=build_impeller(changed,check_intersections=False)
    values=np.array([edge_rake(swept,v) for v in spans])
    result["swept_bowed_te"]={"target_deg":12.,"cartesian_rake_deg":values.tolist(),"max_cartesian_error_deg":float(np.max(abs(values-12.)))}
    result["scope"]="No intersection check or aerodynamic quality conclusion. Rake uses independently differenced Cartesian rounded-TE seam; beta uses independently differenced Cartesian camber."
    return result


if __name__ == "__main__":
    result=audit()
    output=Path(__file__).with_name("rake_inlet_findings.json")
    output.write_text(json.dumps(result,indent=2),encoding="utf-8")
    print(json.dumps(result,indent=2))
