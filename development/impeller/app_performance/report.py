"""Create a standalone, offline before/after app timing report."""

from html import escape
import json
from pathlib import Path
import statistics

HERE = Path(__file__).resolve().parent


def median(case, key):
    return case["summary"].get(key, {}).get("median_ms")


def main():
    before = json.loads((HERE / "before.json").read_text(encoding="utf-8"))
    after = json.loads((HERE / "after.json").read_text(encoding="utf-8"))
    comparison = []
    for old, new in zip(before["cases"], after["cases"], strict=True):
        assert old["name"] == new["name"]
        assert [s["fingerprint"] for s in old["samples"]] == [
            s["fingerprint"] for s in new["samples"]
        ]
        wall_requests = sum(
            "wall-editor-scene" in r["output"]
            for s in new["samples"]
            for r in s["requests"]
        )
        assert wall_requests == (
            len(new["samples"]) if new["name"] == "wall_bow" else 0
        )
        comparison.append(
            {
                "case": new["name"],
                "accepted_fingerprints_identical": True,
                "measured_edits": len(new["samples"]),
                "new_wall_scene_requests": wall_requests,
                "graph_speedup": median(old, "graphs") / median(new, "graphs"),
            }
        )
    (HERE / "comparison_checks.json").write_text(
        json.dumps(comparison, indent=2) + "\n", encoding="utf-8"
    )
    rows, charts, details = [], [], []
    max_graph = max(median(c, "graphs") for c in before["cases"] + after["cases"])
    for old, new in zip(before["cases"], after["cases"], strict=True):
        assert old["name"] == new["name"]
        name = escape(old["name"].replace("_", " ").title())
        b, a = median(old, "graphs"), median(new, "graphs")
        old3d, new3d = median(old, "total"), median(new, "total")
        rows.append(
            f"<tr><th>{name}</th><td>{b:,.0f}</td><td>{a:,.0f}</td>"
            f"<td>{b/a:.1f}×</td><td>{old3d:,.0f}</td><td>{new3d:,.0f}</td></tr>"
        )
        charts.append(
            f"<div class='bar-group'><strong>{name}</strong>"
            f"<div class='bar-row'><span>Before {b:,.0f} ms</span><div class='bar-track'><div class='bar old' style='width:{100*b/max_graph:.2f}%'></div></div></div>"
            f"<div class='bar-row'><span>After {a:,.0f} ms</span><div class='bar-track'><div class='bar new' style='width:{100*a/max_graph:.2f}%'></div></div></div></div>"
        )
        stage_rows = []
        for key, label in (
            ("edit_to_request", "Edit → first server request"),
            ("evaluation_server_ms", "Graph/evaluation request · server"),
            ("response_headers_to_json_end", "Evaluation body read + JSON decode"),
            ("four_plots_from_edit", "Edit → fourth Plotly afterplot event"),
            ("graphs", "Edit → four graphs + two animation frames"),
            ("total", "Edit → four graphs and matching 3D + two frames"),
            ("wall_scene_server_ms", "Wall scene · server (only when rebuilt)"),
            ("preview_server_ms", "Separate preview request · server"),
        ):
            values = [
                "—" if median(c, key) is None else f"{median(c,key):,.1f}"
                for c in (old, new)
            ]
            stage_rows.append(
                f"<tr><th>{escape(label)}</th><td>{values[0]}</td><td>{values[1]}</td></tr>"
            )
        for key, label in (
            ("evaluation_bytes", "Evaluation response bytes"),
            ("preview_bytes", "Separate preview bytes"),
        ):
            values = [c["summary"].get(key, {}).get("median_bytes") for c in (old, new)]
            display = ["—" if v is None else f"{v:,.0f}" for v in values]
            stage_rows.append(
                f"<tr><th>{label}</th><td>{display[0]}</td><td>{display[1]}</td></tr>"
            )
        for stage in (
            "validate_config",
            "build_impeller",
            "build_disk_all",
            "build_figures",
            "viewer_payload",
        ):
            values = [
                c["summary"].get("server_stages", {}).get(stage, {}).get("median_ms")
                for c in (old, new)
            ]
            display = ["—" if v is None else f"{v:,.1f}" for v in values]
            stage_rows.append(
                f"<tr><th>Evaluation substage · {escape(stage)}</th><td>{display[0]}</td><td>{display[1]}</td></tr>"
            )
        details.append(
            f"<details><summary>{name} · stage medians</summary><table>"
            "<thead><tr><th>Observed stage</th><th>Before</th><th>After</th></tr></thead>"
            f"<tbody>{''.join(stage_rows)}</tbody></table></details>"
        )
    speed = statistics.median(
        [
            median(b, "graphs") / median(a, "graphs")
            for b, a in zip(before["cases"], after["cases"])
        ]
    )
    environment = after["environment"]
    checks = []
    for path in sorted(HERE.glob("validation_*.json")):
        record = json.loads(path.read_text(encoding="utf-8"))
        checks.extend(record.get("checks", []))
    html = f"""<!doctype html><html lang="en"><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>Impeller app refresh timing</title><style>
:root{{font-family:Segoe UI,Arial,sans-serif;color:#233b48;background:#eff4f6}}
body{{max-width:1100px;margin:40px auto;padding:0 24px 60px}}h1{{font-size:34px;margin-bottom:10px}}
p{{line-height:1.6;max-width:940px}}.lead{{font-size:19px}}.panel,details{{background:white;border:1px solid #d9e4e9;border-radius:10px;padding:22px;margin:20px 0}}
.badge{{display:inline-block;background:#d9f2e9;color:#115942;padding:9px 16px;border-radius:8px;font-weight:600}}
table{{width:100%;border-collapse:collapse;font-variant-numeric:tabular-nums}}th,td{{padding:13px 10px;border-bottom:1px solid #e7edf0;text-align:right}}th:first-child{{text-align:left}}thead{{color:#516976;font-size:13px}}td{{white-space:nowrap}}
.scroll{{overflow-x:auto}}.bar-group{{margin:22px 0}}.bar-row{{display:flex;gap:12px;align-items:center;margin:8px 0;font-size:13px}}.bar-row span{{flex:0 0 128px}}.bar-track{{flex:1;height:22px;background:#f1f5f7;border-radius:4px}}.bar{{height:100%;border-radius:4px}}.old{{background:#cdd8df}}.new{{background:#277c87}}summary{{cursor:pointer;font-weight:600}}a{{color:#176b89}}.small{{font-size:13px;color:#526b78}}li{{line-height:1.7}}
</style><h1>Impeller app refresh timing</h1>
<p class="lead">Engineering graphs update independently of the display mesh. The callback graph, wall-editor refresh policy and preview tessellation were reduced; accepted design inputs and export sampling remain authoritative.</p>
<span class="badge">{speed:.1f}× median speedup across the four edit cases</span>
<div class="panel scroll"><h2>Measured committed-edit latency</h2>
<p>Milliseconds, median of three measured edits per case after one warm-up. Each pair used the same headless Edge setup and starting design. “Graphs” requires all four Plotly updates and two animation frames; “All views” also requires a 3D draw carrying the accepted fingerprint.</p>
<table><thead><tr><th>Edit</th><th>Graphs before</th><th>Graphs after</th><th>Speedup</th><th>All views before</th><th>All views after</th></tr></thead><tbody>{''.join(rows)}</tbody></table></div>
<div class="panel"><h2>Four-graph refresh</h2>{''.join(charts)}</div>
<div class="panel"><h2>What changed</h2><ul>
<li>Replace hundreds of declared sidebar outputs with three transaction outputs and targeted counterpart synchronization.</li>
<li>Send graphs and metrics first. Coalesce preview requests with a 100 ms quiet interval and reject outdated preview results.</li>
<li>Rebuild the wall editor only for channel changes or explicit reset/load/clear; unrelated edits preserve local drags.</li>
<li>Bound the blade, disk and shroud display meshes. Dense chart samples evaluate the maintained laws directly, with local display refinement where needed.</li>
<li>Keep full-resolution geometry configuration, YAML and STL export; display decimation does not alter the parametrization.</li></ul></div>
<h2>Where time goes</h2><p class="small">Stages overlap; server stages include nested work and must not be summed. Before combines graphs and meshes in one response. After sends a much smaller graph packet, then a separate preview packet.</p>{''.join(details)}
<div class="panel"><h2>Verification</h2><ul>{''.join('<li>'+escape(c)+'</li>' for c in checks)}</ul>
<p><a href="validation_editing.json">Editing checks</a> · <a href="validation_walls.json">Wall checks</a> · <a href="validation_stl.json">STL checks</a></p></div>
<div class="panel"><h2>Reproducibility and limits</h2><p>Baseline: API commit <code>8b805ae</code>, before app changes. New source hashes are in <a href="after.json">after.json</a>. Raw baseline samples: <a href="before.json">before.json</a>. See <a href="README.md">README.md</a> for commands.</p>
<p>{escape(environment['platform'])}; Python {escape(environment['python'].split()[0])}; Edge {escape(environment['browser'])}; Dash {escape(environment['dash'])}; Plotly {escape(environment['plotly'])}; viewport 1440 × 1000.</p>
<p class="small">Loopback HTTP, no throttling, software WebGL (SwiftShader), isolated temporary server and browser profile. Timing starts at the committed client edit callback, excluding typing time. Two animation frames are a presentation proxy, not physical display scanout. Main plots may be outside the viewport; all four update events are still required. Warm timings and three repeats describe this workstation, not a production SLA. No user browser was controlled.</p></div></html>"""
    (HERE / "app_timing.html").write_text(html, encoding="utf-8")
    print(f"Wrote {HERE / 'app_timing.html'}")


if __name__ == "__main__":
    main()
