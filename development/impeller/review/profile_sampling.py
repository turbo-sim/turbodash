"""One-factor sampling timings; no production code is changed.

Run serially from the repository root. Samples are interleaved in a seeded
random order to reduce systematic drift between configurations.
"""
from copy import deepcopy
import json
from pathlib import Path
import random
import statistics
import sys
import time

import numpy as np

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))
from turbodash.geometry.impeller import build_impeller, build_disk, load_config
from turbodash.geometry.impeller.geometry import _build_section, _interpolate_section

HERE = Path(__file__).resolve().parent


def comparison_points(g):
    u = np.array([0., .001, .01, .05, .08, .1, .2, .3, .5, .75, .92, .95, .99, 1.])
    arrays = []
    for v in (0., .5, 1.):
        control = _interpolate_section(g.config, g.mapping, v)
        section = _build_section(g.mapping, control, u, g.config["numerics"]["integration_points"],
                                 g.blade_count, False, rake=g.rake_control)
        arrays.append(np.stack([section.camber, section.plus, section.minus]))
    return np.stack(arrays)


def main():
    base = load_config(HERE.parent / "examples/reversible_impeller_zero_rake.yaml")
    cases = {"baseline": deepcopy(base)}
    for label, field, value in (
        ("stream_81", "streamwise_points", 81),
        ("stream_321", "streamwise_points", 321),
        ("span_9", "spanwise_points", 9),
        ("integration_1001", "integration_points", 1001),
        ("integration_501", "integration_points", 501),
    ):
        cases[label] = deepcopy(base)
        cases[label]["numerics"][field] = value
    # Demonstrates the hidden union-grid growth from differing edge fractions.
    cases["varying_LE_fraction"] = deepcopy(base)
    cases["varying_LE_fraction"]["sections"][-1]["thickness"]["leading_edge_fraction"] = .09
    values = {name: [] for name in cases}
    geometries = {}
    for name, config in cases.items():
        geometries[name] = build_impeller(config)
    order = list(cases) * 5
    random.Random(20261111).shuffle(order)
    for name in order:
        start = time.perf_counter()
        geometries[name] = build_impeller(cases[name])
        values[name].append(1000 * (time.perf_counter() - start))
    record = {"method": "5 interleaved timings per case, one discarded warmup per case; full intersection checks; all factors except the named one unchanged. Wall-clock and CPU load not controlled.", "cases": {}}
    for name, timings in values.items():
        g = geometries[name]
        record["cases"][name] = {"median_ms": statistics.median(timings), "min_ms": min(timings),
             "max_ms": max(timings), "raw_ms": timings, "actual_shape": list(g.plus.shape), "numerics": cases[name]["numerics"]}
        print(name, json.dumps(record["cases"][name]), flush=True)
    reference = deepcopy(base)
    reference["numerics"]["integration_points"] = 8001
    reference_points = comparison_points(build_impeller(reference))
    for name in ("baseline", "integration_1001", "integration_501"):
        error = np.linalg.norm(comparison_points(geometries[name]) - reference_points, axis=-1)
        record["cases"][name]["max_sampled_coordinate_error_vs_8001_m"] = float(np.max(error))
    record["accuracy_note"] = "Coordinate comparison at 14 common chord stations and 3 spans, across camber and both sides. Not a bound, nor a derivative, curvature, tessellation or intersection-screen accuracy certificate."
    disk = build_disk(geometries["baseline"], stream_samples=81, angular_samples=80)
    record["default_display_disk"] = {"hub_profile_samples": len(disk.hub_profile_zr),
        "full_profile_samples": len(disk.profile_zr), "vertices": len(disk.mesh.vertices),
        "triangles": len(disk.mesh.faces), "requested_stream_samples": 81, "angular_samples": 80}
    (HERE / "sampling_timing.json").write_text(json.dumps(record, indent=2), encoding="utf-8")
    print("disk", json.dumps(record["default_display_disk"]), flush=True)


if __name__ == "__main__":
    main()
