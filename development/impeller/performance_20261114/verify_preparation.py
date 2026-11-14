"""Capture and compare geometry snapshots around the exact preparation fixes.

Run --capture once before applying the preparation patch; run --verify after.
The reference arrays live in ignored output/, not in the repository history.
No imports, reference IO or profiler work are part of the timing benchmark.
"""

import argparse
from copy import deepcopy
import hashlib
import json
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))

import numpy as np
from numpy.testing import assert_allclose

from turbodash.apps.app_impeller.model import default_config
from turbodash.geometry.impeller import build_impeller
from turbodash.geometry.impeller.geometry import section_thickness_context

OUTPUT = ROOT / "development/impeller/output/performance_20261114/preparation_reference"
SOURCES = (
    ROOT / "turbodash/geometry/impeller/rake.py",
    ROOT / "turbodash/geometry/impeller/geometry.py",
)


def cases():
    base = default_config()
    for family, shape in (
        ("naca", "cut_off"),
        ("naca", "rounded"),
        ("denton", "rounded"),
    ):
        for splitters in (False, True):
            config = deepcopy(base)
            for control in config["sections"]:
                control["thickness"].update(family=family, trailing_edge_shape=shape)
            config["construction"].update(
                splitters=splitters, splitter_length_fraction=0.6
            )
            yield f"{family}_{shape}_splitters_{int(splitters)}", config, family != "naca" or shape == "cut_off"
    for scenario in (
        "positive_rake",
        "negative_rake",
        "normalized",
        "interior",
        "reversed",
    ):
        config = deepcopy(base)
        for index, control in enumerate(config["sections"]):
            control["thickness"].update(
                family="naca",
                trailing_edge_shape="rounded",
                trailing_edge_wedge_angle_deg=8 * index,
            )
        if scenario in ("positive_rake", "negative_rake"):
            config["rake"]["angle_deg"] = 17.0 if scenario == "positive_rake" else -23.0
        elif scenario == "normalized":
            for index, control in enumerate(config["sections"]):
                length = section_thickness_context(config, index)["length_m"]
                thickness = control["thickness"]
                thickness.update(specification="normalized")
                for name in (
                    "maximum_thickness",
                    "leading_edge_thickness",
                    "trailing_edge_thickness",
                    "leading_edge_radius",
                ):
                    thickness[name + "_ratio"] = thickness[name + "_m"] / length
        elif scenario == "interior":
            config["blade_edges"].update(
                trailing_hub=0.82, trailing_shroud=0.93, trailing_bow=0.015
            )
        elif scenario == "reversed":
            for control in config["sections"]:
                control["thickness"]["trailing_edge_thickness_m"] = -0.001
        yield f"rounded_{scenario}", config, False


def arrays(geometry):
    values = {}
    for prefix, family in (("main", geometry), ("splitter", geometry.splitter)):
        if family is None:
            continue
        for name in ("u", "v", "plus", "minus", "camber"):
            values[prefix + "_" + name] = getattr(family, name)
        for index, section in enumerate(family.sections):
            for name in (
                "u",
                "prime",
                "beta",
                "theta",
                "target_thickness_m",
                "measured_thickness_m",
                "plus_chart",
                "minus_chart",
            ):
                values[f"{prefix}_{index}_{name}"] = getattr(section, name)
    return values


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--capture", action="store_true")
    parser.add_argument("--verify", action="store_true")
    args = parser.parse_args()
    if args.capture == args.verify:
        parser.error("Choose exactly one of --capture or --verify")
    OUTPUT.mkdir(parents=True, exist_ok=True)
    report = dict(
        head=subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=ROOT, text=True
        ).strip(),
        source_sha256={
            str(path.relative_to(ROOT)): hashlib.sha256(path.read_bytes()).hexdigest()
            for path in SOURCES
        },
        cases=[],
    )
    for name, config, exact in cases():
        geometry = build_impeller(config, use_cache=False)
        actual = arrays(geometry)
        path = OUTPUT / f"{name}.npz"
        if args.capture:
            np.savez_compressed(path, **actual)
            maximum_error = 0.0
        else:
            maximum_error = 0.0
            with np.load(path) as frozen:
                assert set(frozen.files) == set(actual)
                for key, value in actual.items():
                    reference = frozen[key]
                    assert value.shape == reference.shape, (
                        name,
                        key,
                        value.shape,
                        reference.shape,
                    )
                    if exact:
                        assert np.array_equal(value, reference), (name, key)
                    else:
                        assert_allclose(
                            value,
                            reference,
                            rtol=0,
                            atol=2e-12,
                            err_msg=f"{name}/{key}",
                        )
                    maximum_error = max(
                        maximum_error, float(np.max(np.abs(value - reference)))
                    )
        report["cases"].append(
            dict(
                name=name,
                bitwise_required=exact,
                maximum_absolute_array_error=maximum_error,
                shape=list(geometry.plus.shape),
            )
        )
        print(name, maximum_error, flush=True)
    destination = OUTPUT / ("capture.json" if args.capture else "verification.json")
    destination.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
