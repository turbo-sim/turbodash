"""Build a self-contained, offline HTML review from measured JSON evidence."""
from __future__ import annotations

from datetime import datetime
import html
import json
from pathlib import Path
import statistics

HERE = Path(__file__).resolve().parent


def esc(value):
    return html.escape(str(value))


def ms(value):
    return f"{value:,.2f}"


def table(headers, rows):
    return '<div class="table-wrap"><table><thead><tr>' + ''.join(f'<th>{esc(x)}</th>' for x in headers) + '</tr></thead><tbody>' + ''.join('<tr>' + ''.join(f'<td>{x}</td>' for x in row) + '</tr>' for row in rows) + '</tbody></table></div>'


def bars(rows, value_key="ms", label_key="stage", unit="ms"):
    maximum = max(row[value_key] for row in rows)
    width, left, right, step = 1040, 340, 110, 40
    content = []
    for i, row in enumerate(rows):
        y = 12 + i * step
        size = (width-left-right) * row[value_key] / maximum
        content += [f'<text x="0" y="{y+18}" class="bar-label">{esc(row[label_key])}</text>',
                    f'<rect x="{left}" y="{y}" width="{size:.2f}" height="26" rx="4" fill="var(--accent)"/>',
                    f'<text x="{left+size+10:.2f}" y="{y+18}" class="bar-value">{row[value_key]:.2f} {unit}</text>']
    return f'<svg class="bars" role="img" aria-label="Function timing bar chart" viewBox="0 0 {width} {len(rows)*step+18}">' + ''.join(content) + '</svg>'


def main():
    kernel = json.loads((HERE / "kernel_timing.json").read_text(encoding="utf-8"))
    app = json.loads((HERE / "app_timing.json").read_text(encoding="utf-8"))
    supplemental_path = HERE / "app_timing_in_view.json"
    supplemental = json.loads(supplemental_path.read_text(encoding="utf-8")) if supplemental_path.exists() else None
    review = json.loads((HERE / "review_summary.json").read_text(encoding="utf-8"))
    default = kernel["cases"]["default_trailing_edge"]
    cold = statistics.median(row["process_total_ms"] for row in kernel["cold_start"])
    app_min = min(c["summary"]["total"]["median_ms"] for c in app["cases"])
    app_max = max(c["summary"]["total"]["median_ms"] for c in app["cases"])
    case_labels = {"default_trailing_edge": "Default: trailing-edge stacking", "free_rake": "Free rake",
                   "preserve_le": "Preserve leading edge", "coarse": "Coarse resolution", "fine": "Fine resolution"}
    case_rows = []
    for name, case in kernel["cases"].items():
        t, n = case["timing"], case["numerics"]
        case_rows.append([esc(case_labels[name]), f'{n["streamwise_points"]} / {n["spanwise_points"]} / {n["integration_points"]}',
                          ' × '.join(str(x) for x in case["actual_shape"][:2]), ms(t["median_ms"]),
                          f'{ms(t["p10_ms"])} – {ms(t["p90_ms"])}', str(t["n"])])
    stage_labels = {"_build_section": "Build span sections (all 17)", "MeridionalChannel": "Construct and validate channel",
                    "RakeControl": "Prepare rake target / feasible interval", "_interpolate_section": "Interpolate span controls",
                    "normalize_config": "Normalize / validate configuration", "config_fingerprint": "Configuration fingerprint",
                    "StreamSurfaceMap": "Initialize mapping object", "build_impeller assembly and diagnostics": "Assemble arrays and diagnostics"}
    attribution = kernel.get("default_confirmation", {}).get("stages", kernel["default_stages"])
    stage_rows = [{**row, "stage": stage_labels.get(row["stage"], row["stage"])} for row in attribution["stages"]]
    preserve_rows = [{**row, "stage": stage_labels.get(row["stage"], row["stage"])} for row in kernel["preserve_le_stages"]["stages"]]
    app_rows, app_stage_rows = [], []
    for case in app["cases"]:
        s = case["summary"]
        app_rows.append([esc(case["name"].replace("_", " ").title()), ms(s["total"]["median_ms"]),
                        f'{ms(s["total"]["min_ms"])} – {ms(s["total"]["max_ms"])}',
                        ms(s["plots_and_3d_from_edit"]["median_ms"]),
                        ms(s["evaluation_server_ms"]["median_ms"]),
                        ms(s["wall_scene_server_ms"]["median_ms"]),
                        f'{s["evaluation_bytes"]["median_bytes"]/1e6:.2f} / {s["wall_scene_bytes"]["median_bytes"]/1e6:.2f}', str(s["total"]["n"])])
    first = app["cases"][0]["summary"]
    for key, val in first["server_stages"].items():
        app_stage_rows.append([esc(key), ms(val["median_ms"]), f'{ms(val["min_ms"])} – {ms(val["max_ms"])}'])
    first_case = app["cases"][0]
    representative = min(first_case["samples"], key=lambda s: abs(s["total_ms"] - first["total"]["median_ms"]))
    request = next(r for r in representative["requests"] if "impeller-evaluation" in r["output"])
    browser_budget = [
        {"stage": "Client edit → request dispatched", "ms": request["start"] - representative["start"]},
        {"stage": "Request → response headers", "ms": request["headers"] - request["start"]},
        {"stage": "Response body and JSON parsing", "ms": request["jsonEnd"] - request["headers"]},
        {"stage": "JSON ready → complete UI", "ms": representative["complete"] - request["jsonEnd"]},
    ]
    confirmation = kernel.get("default_confirmation")
    api_display = f'{default["timing"]["median_ms"]/1000:.3f} s'
    api_caption = f'Median of {default["timing"]["n"]} builds · default configuration'
    if confirmation:
        medians = [default["timing"]["median_ms"], confirmation["timing"]["median_ms"]]
        api_display = f'{min(medians)/1000:.3f}–{max(medians)/1000:.3f} s'
        api_caption = 'Two independent batch medians · 20 builds each'
    repeatability = (f'<p class="note">Timing repeatability: a later isolated confirmation batch measured a default median of {confirmation["timing"]["median_ms"]:.2f} ms (P10–P90 {confirmation["timing"]["p10_ms"]:.2f}–{confirmation["timing"]["p90_ms"]:.2f} ms), versus {default["timing"]["median_ms"]:.2f} ms in the initial batch. System load / CPU state were not controlled; the measurements describe this machine at the observed times.</p>' if confirmation else '')
    in_view_note = ''
    if supplemental:
        ss = supplemental["cases"][0]["summary"]
        in_view_note = f'<h3>Visibility and client-delay confirmation</h3><p>A fresh session with the 3D pane scrolled into view measured {ss["total"]["median_ms"]/1000:.3f} s median over {ss["total"]["n"]} inlet edits (range {ss["total"]["min_ms"]/1000:.3f}–{ss["total"]["max_ms"]/1000:.3f} s). The edit function itself took {ss["synchronous_edit"]["median_ms"]:.2f} ms; its return-to-request delay was {ss["edit_return_to_request"]["median_ms"]:.2f} ms. Browser long-task observations corroborated heavy main-thread work during this interval. Offscreen 3D scheduling alone does not explain the delay. Precise attribution inside Dash/React requires a separate JavaScript call-stack profile.</p><p class="note"><a href="app_timing_in_view.json">Supplemental raw data</a> · <a href="app_timing_findings.md">Detailed web timing interpretation</a></p>'
    strengths = ''.join(f'<li>{esc(x)}</li>' for x in review["strengths"])
    weaknesses = ''.join(f'<li>{esc(x)}</li>' for x in review["weaknesses"])
    recommendations = ''.join(f'<li>{esc(x)}</li>' for x in review["priorities"])
    evidence_rows = [[esc(row["check"]), esc(row["result"]), esc(row["meaning"])] for row in review["evidence"]]
    sources = ''.join(f'<li>{esc(x)}</li>' for x in review["sources"])
    cold_rows = [[str(i+1), *[ms(row[k]) for k in ("import_ms", "yaml_ms", "build_ms", "internal_total_ms", "process_total_ms")]] for i, row in enumerate(kernel["cold_start"])]
    brief_rows = [
        ["Load / normalize YAML file", ms(kernel["yaml_load"]["median_ms"]), "Separate from in-memory design API"],
        ["build_impeller(config)", ms(default["timing"]["median_ms"]), "Includes channel, mapping, rake, sections, diagnostics and intersection checks"],
        ["Build with intersection checks disabled", ms(kernel["without_intersection_checks"]["median_ms"]), "Diagnostic comparison; validation scope reduced"],
        ["App model.evaluate(config, revision)", ms(kernel["app_evaluate_direct"]["median_ms"]), "Includes geometry, disks, four figures, metrics and 3D packet; excludes HTTP/browser"],
        ["New Python process → loaded design", ms(cold), "Includes imports, YAML, geometry, process start/exit; warm filesystem cache"],
    ]
    env = kernel["environment"]
    profiles = {"kernel": kernel["default_call_profile"], "preserve": kernel["preserve_le_call_profile"], "app": kernel["app_evaluate_call_profile"]}
    data = json.dumps(profiles).replace("<", "\\u003c")
    page = f'''<!doctype html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>Impeller parametrization · independent review and timing</title>
<style>
:root{{--ink:#172c3c;--muted:#536977;--accent:#0c7e87;--pale:#e4f4f2;--paper:#fff;--border:#d9e3e9;--warn:#a64c24}}
*{{box-sizing:border-box}}body{{margin:0;background:#f2f5f8;color:var(--ink);font:15px/1.65 system-ui,-apple-system,"Segoe UI",sans-serif}}
main{{max-width:1220px;margin:0 auto;padding:46px 30px 80px}}header{{padding:8px 0 22px}}.eyebrow{{color:var(--accent);font-weight:750;font-size:12px;letter-spacing:1.8px;text-transform:uppercase}}
h1{{font-size:clamp(30px,4vw,47px);line-height:1.13;letter-spacing:-1.5px;max-width:900px;margin:12px 0 20px}}h2{{font-size:25px;line-height:1.25;margin:0 0 16px}}h3{{font-size:17px;margin:24px 0 10px}}p{{margin:10px 0 16px}}.lead{{max-width:930px;font-size:18px}}.muted,.note{{color:var(--muted)}}.note{{font-size:13px}}nav{{display:flex;gap:10px;flex-wrap:wrap;margin:22px 0}}a{{color:var(--accent)}}nav a{{text-decoration:none;border:1px solid var(--border);border-radius:30px;padding:5px 15px;background:white}}
.cards{{display:grid;grid-template-columns:repeat(3,1fr);gap:16px;margin:18px 0 28px}}.card,section{{background:var(--paper);border:1px solid var(--border);border-radius:14px}}.card{{padding:21px 24px}}.card b{{display:block;font-size:31px;line-height:1.25;margin:7px 0;color:var(--accent);font-variant-numeric:tabular-nums}}.card span{{font-size:12px;color:var(--muted)}}section{{padding:28px;margin:23px 0}}.grid{{display:grid;grid-template-columns:1fr 1fr;gap:30px}}ul,ol{{padding-left:22px}}li{{margin:9px 0}}.warning{{border-left:4px solid var(--warn);padding:13px 18px;background:#fff5ed;margin:18px 0}}.ok{{color:var(--accent)}}.risk{{color:var(--warn)}}
.table-wrap{{overflow:auto;margin:15px 0}}table{{border-collapse:collapse;width:100%;font-size:13px}}th,td{{padding:12px 11px;border-bottom:1px solid var(--border);text-align:left;vertical-align:top}}th{{background:#f5f8fa;color:var(--muted);white-space:nowrap;font-weight:650}}td{{font-variant-numeric:tabular-nums}}tr:last-child td{{border-bottom:0}}.bars{{width:100%;height:auto;display:block;margin:15px 0}}.bar-label,.bar-value{{font:14px system-ui;fill:var(--ink)}}.bar-value{{font-variant-numeric:tabular-nums}}code,pre{{font-family:Consolas,monospace;font-size:12px}}pre{{white-space:pre-wrap;background:#102e3c;color:#dceef2;border-radius:9px;padding:18px;line-height:1.8}}.tools{{display:flex;gap:12px;flex-wrap:wrap}}input,select{{border:1px solid var(--border);padding:9px 10px;border-radius:6px;background:white;color:var(--ink)}}input{{flex:1;min-width:180px}}#function-table td:first-child{{max-width:480px;overflow-wrap:anywhere}}.flow{{display:flex;align-items:center;flex-wrap:wrap;gap:10px;font-size:13px;margin:18px 0}}.flow span{{background:var(--pale);border-radius:7px;padding:10px 14px}}summary{{cursor:pointer;color:var(--accent);font-weight:650}}footer{{color:var(--muted);font-size:12px}}@media(max-width:780px){{main{{padding:22px 14px}}section{{padding:20px 15px}}.cards,.grid{{grid-template-columns:1fr}}.card b{{font-size:27px}}}}@media print{{body{{background:white}}main{{padding:10px}}nav,.tools{{display:none}}section{{break-inside:avoid}}}}
code{{overflow-wrap:anywhere}}.card,.grid>div,.table-wrap{{min-width:0}}.table-wrap{{max-width:100%}}
</style></head><body><main>
<header><div class="eyebrow">Turbodash · Engineering review · 11 November 2026</div>
<h1>Impeller geometry:<br>continuity, constraints and computation</h1>
<p class="lead">{esc(review["verdict"])}</p>
<p class="note">Scope: parametrization and generated geometry. Aerodynamic merit, performance and structural suitability were not assessed. Production geometry and app source were left unchanged.</p>
<nav><a href="#geometry">Geometry findings</a><a href="#api">Design API</a><a href="#web">Web-app latency</a><a href="#functions">Function profile</a><a href="#reproduce">Reproduce</a></nav></header>
<div class="cards"><div class="card">Warm design API<b>{api_display}</b><span>{api_caption}</span></div>
<div class="card">Committed edit → complete UI<b>{app_min/1000:.2f}–{app_max/1000:.2f} s</b><span>Range of case medians · isolated headless Edge</span></div>
<div class="card">Fresh Python → design<b>{cold/1000:.2f} s</b><span>Median of {len(kernel["cold_start"])} new processes · cached filesystem</span></div></div>
<section id="geometry"><h2>Geometry assessment</h2><div class="grid"><div><h3 class="ok">Strengths</h3><ul>{strengths}</ul></div><div><h3 class="risk">Weaknesses</h3><ul>{weaknesses}</ul></div></div>
<h3>Independent checks</h3>{table(["Check", "Measured / derived result", "Interpretation"], evidence_rows)}
<h3>Priorities</h3><ol>{recommendations}</ol><details><summary>Source and literature context</summary><ul class="note">{sources}</ul></details>
<p class="note">Evidence and step-refinement arrays: <a href="surface_findings.json">surface audit JSON</a>, <a href="rake_inlet_findings.json">rake/inlet JSON</a>. Detailed reasoning: <a href="surface_findings.md">surface review</a>, <a href="rake_inlet_findings.md">rake and inlet review</a>.</p></section>
<section id="api"><h2>Time to generate a new design</h2><p>The API endpoint here is <code>build_impeller(config)</code> returning sampled blade geometry and diagnostics. It starts with a configuration already in memory. Disk construction, file export, STL fusion, offline report creation and browser rendering are separate operations.</p>
{table(["Operation", "Median (ms)", "Boundary"], brief_rows)}
{repeatability}
<h3>Rake modes and resolution</h3><p class="note">Resolution columns are requested streamwise / spanwise / integration points. The actual grid adds shoulder and rounded-edge samples. P10–P90 describes run-to-run spread, not a confidence interval. Every row retains the full default intersection checks.</p>
{table(["Case", "Requested grid", "Actual blade grid", "Median (ms)", "P10–P90 (ms)", "Runs"], case_rows)}
<h3>Default build: where time is spent</h3>{bars(stage_rows)}
<p class="note">Non-overlapping instrumented attribution; total {attribution["total_ms"]:.2f} ms over {attribution["repeats"]} builds in the confirmation pass. Nested selected stages are subtracted from their parents. Use the uninstrumented medians above for total elapsed time; the separate attribution pass has instrumentation overhead and run-to-run variation. Earlier attribution data is retained in the raw JSON.</p>
<details><summary>Preserve-LE mode attribution</summary>{bars(preserve_rows)}<p class="note">Instrumented total {kernel["preserve_le_stages"]["total_ms"]:.2f} ms. This mode screens 257 span stations, constructs their conformal maps and checks the constrained turning law before generating output sections.</p></details>
<details><summary>Fresh-process startup breakdown</summary>{table(["Process", "Import (ms)", "YAML (ms)", "Build (ms)", "Internal total (ms)", "Process total (ms)"], cold_rows)}<p class="note">Process total also contains interpreter startup and shutdown. Package import executes Turbodash's broad top-level imports; these times do not recur for each design in a running service. These are fresh interpreter processes, not a cold disk or post-reboot benchmark.</p></details></section>
<section id="web"><h2>Time from an edit to updated plots</h2><p>Measured in a separate, isolated headless Edge session against a temporary local server. No user browser, desktop mouse or existing app session was controlled.</p>
<div class="flow"><span>Committed value → client edit</span> → <span>Geometry callback + wall-scene callback</span> → <span>JSON / Dash acceptance</span> → <span>4 plots + matching 3D + wall editor</span> → <span>2 animation frames</span></div>
<p class="note">Start: entry to the synchronous client edit callback after a numeric value is committed. End: all four Plotly <code>afterplot</code> events, a Three.js draw with the accepted fingerprint, native wall editor ready, then two animation frames. Typing time is excluded. The plots + 3D column ends at their last update event and does not wait for the wall editor or extra presentation frames.</p>
{table(["Edit", "Complete UI median (ms)", "Min–max (ms)", "Plots + 3D (ms)", "Eval server (ms)", "Wall server (ms)", "Eval / wall JSON (MB)", "Runs"], app_rows)}
<p class="note">Server callbacks run in parallel: their times cannot be added to obtain elapsed time. Response sizes use decimal MB of uncompressed JSON. Case medians are separate distributions and do not form an additive budget.</p>
<h3>Critical path: a representative inlet-angle edit</h3>{bars(browser_budget)}
<p class="note">One actual sample closest to the inlet case median; the four disjoint intervals sum to {representative["total_ms"]:.2f} ms. The response-header interval includes {request["server_ms"]:.2f} ms measured in the server. The largest observed delay is before the geometry request is sent, in client edit/output propagation and request scheduling. This trace localizes the delay; it does not establish its precise JavaScript cause. Later cases were measured sequentially and became slower in both client and server; these observations do not establish that thickness or wall edits are inherently more expensive.</p>
{in_view_note}
<details open><summary>Geometry-response server functions · inlet-angle edits</summary>{table(["Inclusive stage", "Median (ms)", "Min–max (ms)"], app_stage_rows)}<p class="note">Nested stages overlap: <code>evaluate</code> contains <code>validate_config</code>, which contains <code>build_impeller</code> and an initial disk check. <code>build_disk_all</code> aggregates validation and display disk calls.</p></details>
<p class="warning">This is a local software-rendered browser measurement. SwiftShader replaces hardware WebGL; real GPU, CPU, browser load and remote network conditions will change latency. Two animation frames indicate rendering progress, not physical monitor scanout. All plot update events were required, including plots outside the viewport.</p>
<p class="note">Initial app construction: {app["startup"]["create_app_ms"]:.0f} ms; initial navigation-to-ready proxy: {app["startup"]["initial_navigation_ready_ms"]:.0f} ms. Neither is included in warm edit latencies. Browser JavaScript errors: {len(app["page_errors"])}. <a href="app_timing.json">All browser samples and stage timings</a>.</p></section>
<section id="functions"><h2>Explore the function profile</h2><p>Each value is averaged across separate cProfile runs. <strong>Self</strong> excludes subcalls; <strong>cumulative</strong> includes subcalls and overlaps other rows. Instrumented times contain profiler overhead and should not replace the warm API totals.</p>
<div class="tools"><select id="profile"><option value="kernel">Default design API</option><option value="preserve">Preserve-LE design API</option><option value="app">App packet generation</option></select><select id="scope"><option value="project">Project functions</option><option value="all">All functions</option></select><select id="sort"><option value="cumulative_ms">Sort by cumulative</option><option value="self_ms">Sort by self</option></select><input id="filter" placeholder="Filter function or source path" aria-label="Filter functions"></div>
<p id="profile-note" class="note"></p><div class="table-wrap"><table id="function-table"><thead><tr><th>Function / source</th><th>Calls / run</th><th>Self (ms)</th><th>Cumulative (ms)</th></tr></thead><tbody></tbody></table></div></section>
<section id="reproduce"><h2>Evidence, environment and reproducibility</h2><p><strong>{esc(env["cpu"].strip())}</strong> · {esc(env["os"])} · Python {esc(env["python"].split()[0])}<br>{esc(' · '.join(k+' '+v for k,v in env["packages"].items()))}<br>Edge {esc(app["environment"]["browser"])} · 1440 × 1000 · device scale 1 · SwiftShader</p>
<p class="note">Commit: <code>{esc(env["git_commit"])}</code><br>Baseline fingerprint: <code>{esc(default["fingerprint"])}</code><br>{esc(kernel["method"])} Review benchmarks ran serially; unrelated machine activity, CPU frequency and thermal state were not controlled. Browser trials use one discarded edit per case and {app["cases"][0]["summary"]["total"]["n"]} measured edits per case.</p>
<pre>.venv/Scripts/python.exe development/impeller/review/surface_audit.py
.venv/Scripts/python.exe development/impeller/review/rake_inlet_audit.py
.venv/Scripts/python.exe development/impeller/review/profile_kernel.py --repeats 20 --cold-repeats 3
.venv/Scripts/python.exe development/impeller/review/profile_app.py --repeats 7
.venv/Scripts/python.exe development/impeller/review/profile_app.py --repeats 3 --only inlet_angle --in-view --output development/impeller/review/app_timing_in_view.json --screenshot development/impeller/review/app_profile_in_view.png
.venv/Scripts/python.exe development/impeller/review/profile_kernel.py --repeats 20 --confirm-default
.venv/Scripts/python.exe development/impeller/review/build_review_report.py</pre>
<p class="note">Run from the Turbodash repository root, sequentially. The browser measurement requires Playwright and Edge, as do existing browser checks. Each script writes evidence next to this report. <a href="kernel_timing.json">Raw API data and profiles</a> · <a href="app_timing.json">Raw app data</a> · <a href="review_summary.json">Review conclusions</a> · <a href="REVIEW.md">Short review</a>.</p>
<p class="note">Validation: {esc(review["validation"])}</p></section>
<footer>Independent code and geometry audit · Generated {esc(kernel["generated_utc"])} · Self-contained HTML; no external assets or network dependencies.</footer>
</main><script id="profile-data" type="application/json">{data}</script><script>
const profiles=JSON.parse(document.getElementById('profile-data').textContent);
function render(){{const profile=profiles[document.getElementById('profile').value],scope=document.getElementById('scope').value,sort=document.getElementById('sort').value,filter=document.getElementById('filter').value.toLowerCase();const rows=profile.functions.filter(r=>(scope==='all'||r.project)&&(r.function+' '+r.file).toLowerCase().includes(filter)).sort((a,b)=>b[sort]-a[sort]);const body=document.querySelector('#function-table tbody');body.replaceChildren();for(const row of rows.slice(0,100)){{const tr=document.createElement('tr');for(const text of [row.function+' · '+row.file+':'+row.line,row.calls_per_build.toFixed(1),row.self_ms.toFixed(3),row.cumulative_ms.toFixed(3)]){{const td=document.createElement('td');td.textContent=text;tr.appendChild(td);}}body.appendChild(tr);}}document.getElementById('profile-note').textContent=`${{profile.repeats}} profiled runs; ${{profile.wall_ms_per_run.toFixed(2)}} ms/run with cProfile. Showing ${{Math.min(rows.length,100)}} of ${{rows.length}} matching functions.`;}}
for(const id of ['profile','scope','sort','filter'])document.getElementById(id).addEventListener('input',render);render();
</script></body></html>'''
    destination = HERE / "impeller_review_timing.html"
    destination.write_text(page, encoding="utf-8")
    print(destination)


if __name__ == "__main__":
    main()
