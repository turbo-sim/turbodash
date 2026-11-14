"""Compact stage comparisons from the raw GUI benchmark samples."""

import argparse
import json
from pathlib import Path
import statistics


def median(values):
    return statistics.median(values)


def read(path):
    data = json.loads(path.read_text(encoding="utf-8"))
    cases = {}
    for case in data["cases"]:
        stages = {name: value["median_ms"] for name, value in case["summary"].items()}
        samples = case["samples"]
        for label, measure in (
            ("accept_to_2d", lambda s, e, p: s["graphComplete"] - s["accept"]),
            ("evaluation_json_to_accept", lambda s, e, p: s["accept"] - e["jsonEnd"]),
            ("accept_to_preview_request", lambda s, e, p: p["start"] - s["accept"]),
            (
                "preview_json_to_mesh_update",
                lambda s, e, p: s["viewerUpdateStart"] - p["jsonEnd"],
            ),
            ("draw_to_complete", lambda s, e, p: s["complete"] - s["viewerDraw"]),
        ):
            values = []
            for sample in samples:
                evaluation = next(
                    r
                    for r in sample["requests"]
                    if r.get("output") == "impeller-evaluation.data"
                )
                preview = next(
                    r
                    for r in sample["requests"]
                    if r.get("output") == "impeller-preview-evaluation.data"
                )
                values.append(measure(sample, evaluation, preview))
            stages[label] = median(values)
        cases[f'{case["name"]}_{"splitters" if case["splitters"] else "main"}'] = {
            "medians_ms": stages,
            "response_bytes": case["response_bytes"],
        }
    return {
        "commit": data["commit"],
        "cases": cases,
        "startup": data.get("startup"),
        "drag_cases": [
            {key: value for key, value in case.items() if key != "sample"}
            for case in data.get("drag_cases", [])
        ],
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("files", nargs="+", type=Path)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    result = {path.stem: read(path) for path in args.files}
    if args.output:
        args.output.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    keys = [
        "total",
        "plots",
        "edit_to_request",
        "evaluation_server",
        "evaluation_build_impeller",
        "evaluation_build_disk",
        "evaluation_build_figures",
        "accept_to_2d",
        "accept_to_preview_request",
        "preview_server",
        "preview_viewer_payload",
        "preview_json_to_mesh_update",
        "viewer_update",
        "draw_to_complete",
    ]
    for case in next(iter(result.values()))["cases"]:
        print(case)
        print("stage " + " ".join(path.stem for path in args.files))
        for key in keys:
            print(
                key
                + " "
                + " ".join(
                    f'{data["cases"][case]["medians_ms"].get(key, 0):.1f}'
                    for data in result.values()
                )
            )


if __name__ == "__main__":
    main()
