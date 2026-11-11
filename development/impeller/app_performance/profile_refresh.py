"""Profile actual Dash edit-to-render latency in an isolated headless Edge.

Run from the repository root with .venv/Scripts/python.exe and no running app.
No user browser/profile or production files are changed. The local server is
instrumented in memory and automatically stopped. JSON includes every sample.
"""

from __future__ import annotations

import argparse
from collections import defaultdict
from functools import wraps
import hashlib
import json
import os
from pathlib import Path
import platform
import statistics
import sys
import threading
import time

ROOT = Path(__file__).resolve().parents[3]
if "--repo" in sys.argv:
    ROOT = Path(sys.argv[sys.argv.index("--repo") + 1]).resolve()
sys.path.insert(0, str(ROOT))


INSTALL = r"""() => {
 const plotIds=['impeller-angle-plot','impeller-thickness-plot','impeller-channel-plot','impeller-stacking-plot','impeller-profile-plot']
   .filter(id=>document.querySelector('#'+id+' .js-plotly-plot'));
 const channel=document.getElementById('wall-editor-overlay');
 const ids=channel ? [...plotIds,'impeller-channel-panel']:plotIds;
 window.__appProfile={samples:[],active:null,longtasks:[],installed:performance.now()};
 const profile=window.__appProfile;
 if(PerformanceObserver.supportedEntryTypes.includes('longtask')) {
   new PerformanceObserver(list=>{for(const task of list.getEntries()) profile.longtasks.push({start:task.startTime,duration:task.duration});}).observe({type:'longtask',buffered:true});
 }
 const edit=window.dash_clientside.impeller.edit;
 window.dash_clientside.impeller.edit=function(...args) {
   const start=performance.now(), result=edit.apply(this,args);
   if(typeof result[1]==='number') {
     const sample={start,editReturn:performance.now(),revision:result[1],plots:{},requests:[],wallReady:null,viewerDraw:null};
     profile.active=sample;profile.samples.push(sample);
   }
   return result;
 };
 const accept=window.dash_clientside.impeller.accept;
 window.dash_clientside.impeller.accept=function(...args) {
   const result=accept.apply(this,args), sample=profile.active;
   if(sample && args[0]?.valid && args[0].revision===sample.revision) {
     sample.accept=performance.now();sample.fingerprint=args[0].fingerprint;
   }
   return result;
 };
 for(const id of plotIds) document.querySelector('#'+id+' .js-plotly-plot').on('plotly_afterplot',()=>{
   if(profile.active?.accept && !profile.active.plots[id]) profile.active.plots[id]=performance.now();
 });
 const setProps=window.dash_clientside.set_props;
 window.dash_clientside.set_props=function(id,props) {
   const sample=profile.active;
   if(sample && !sample.wallReady && id==='wall-apply' && props.disabled===false) sample.wallReady=performance.now();
   return setProps.apply(this,arguments);
 };
 const fetch=window.fetch;
 window.fetch=async function(url,...args) {
   const sample=profile.active;
   if(!sample || !String(url).includes('_dash-update-component')) return fetch.call(this,url,...args);
   const item={start:performance.now()};sample.requests.push(item);
   const response=await fetch.call(this,url,...args);
   item.headers=performance.now();item.server_ms=Number(response.headers.get('X-Profile-Server-Ms'));
   item.stages=JSON.parse(response.headers.get('X-Profile-Stages')||'{}');
   item.bytes=Number(response.headers.get('Content-Length'));item.output=response.headers.get('X-Profile-Output');
   const parse=response.json.bind(response);
   response.json=async function(...a) {item.jsonStart=performance.now();const result=await parse(...a);item.jsonEnd=performance.now();return result;};
   return response;
 };
 const iframe=document.getElementById('impeller-3d-frame').contentWindow;
 const renderer=iframe.impellerViewer.renderer, render=renderer.render;
 renderer.render=function(...args) {
   const result=render.apply(this,args),sample=profile.active;
   if(sample && !sample.viewerDraw && sample.fingerprint===iframe.impellerReport?.fingerprint) sample.viewerDraw=performance.now();
   return result;
 };
 function monitor() {
   const sample=profile.active;
   const overlay=document.getElementById('wall-editor-overlay');
   if(channel && sample?.accept && !sample.plots['impeller-channel-panel']
      && overlay?.dataset.fingerprint===sample.fingerprint)
     sample.plots['impeller-channel-panel']=performance.now();
   if(sample && !sample.graphComplete && sample.accept && ids.every(id=>sample.plots[id])) {
     sample.graphComplete=-1;
     requestAnimationFrame(()=>requestAnimationFrame(()=>{
       sample.graphComplete=performance.now();sample.graph_ms=sample.graphComplete-sample.start;
     }));
   }
   if(sample && !sample.complete && sample.accept && sample.viewerDraw && ids.every(id=>sample.plots[id])) {
     sample.ready=performance.now();
     // A second animation frame follows presentation of the submitted plots.
     requestAnimationFrame(()=>requestAnimationFrame(()=>{
       if(profile.active===sample) {sample.complete=performance.now();sample.total_ms=sample.complete-sample.start;}
     }));
     // Prevent scheduling many parallel completion checks.
     sample.complete=-1;
   }
   requestAnimationFrame(monitor);
 }
 requestAnimationFrame(monitor);
 return true;
}"""


def summarize(values, unit="ms"):
    values = sorted(values)
    return {
        "n": len(values),
        "median_" + unit: statistics.median(values),
        "min_" + unit: min(values),
        "max_" + unit: max(values),
        "p90_"
        + unit: (
            statistics.quantiles(values, n=10, method="inclusive")[8]
            if len(values) > 1
            else values[0]
        ),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo", type=Path, default=ROOT)
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument(
        "--in-view",
        action="store_true",
        help="Scroll the 3D iframe into view before measuring.",
    )
    parser.add_argument(
        "--only", choices=["inlet_angle", "rake", "thickness", "wall_bow"]
    )
    parser.add_argument(
        "--output", type=Path, default=Path(__file__).with_name("app_timing.json")
    )
    parser.add_argument(
        "--screenshot",
        type=Path,
        default=Path(__file__).with_name("app_profile_checked.png"),
    )
    args = parser.parse_args()

    import_start = time.perf_counter()
    from flask import g, has_request_context, request
    from playwright.sync_api import sync_playwright
    from werkzeug.serving import make_server, WSGIRequestHandler
    from turbodash.apps.app_impeller import (
        app as app_module,
        model,
        plots,
        viewer,
        walls,
    )
    import dash
    import numpy
    import plotly
    import scipy

    import_ms = (time.perf_counter() - import_start) * 1000
    assert Path(app_module.__file__).resolve().is_relative_to(ROOT.resolve())
    originals = []

    def instrument(owner, attribute, label):
        original = getattr(owner, attribute)

        @wraps(original)
        def wrapped(*a, **kw):
            start = time.perf_counter()
            try:
                return original(*a, **kw)
            finally:
                if has_request_context():
                    g.profile_stages[label] += (time.perf_counter() - start) * 1000

        originals.append((owner, attribute, original))
        setattr(owner, attribute, wrapped)

    for owner, attribute, label in (
        (model, "evaluate", "evaluate"),
        (model, "validate_config", "validate_config"),
        (model, "build_impeller", "build_impeller"),
        (model, "build_disk", "build_disk_all"),
        (plots, "build_figures", "build_figures"),
        (plots, "metric_cards", "metric_cards"),
        (viewer, "payload", "viewer_payload"),
        (walls._editor, "make_scene", "wall_scene"),
    ):
        if hasattr(owner, attribute):
            instrument(owner, attribute, label)
    if hasattr(model, "preview"):
        instrument(model, "preview", "preview")

    app_start = time.perf_counter()
    app = app_module.create_app()
    create_app_ms = (time.perf_counter() - app_start) * 1000

    @app.server.before_request
    def before_request():
        g.profile_start = time.perf_counter()
        g.profile_stages = defaultdict(float)

    @app.server.after_request
    def after_request(response):
        response.headers["X-Profile-Server-Ms"] = (
            f"{(time.perf_counter()-g.profile_start)*1000:.6f}"
        )
        response.headers["X-Profile-Stages"] = json.dumps(
            dict(g.profile_stages), separators=(",", ":")
        )
        body = request.get_json(silent=True) if request.method == "POST" else None
        response.headers["X-Profile-Output"] = (body or {}).get("output", request.path)
        return response

    class QuietHandler(WSGIRequestHandler):
        def log_request(self, *a, **kw):
            pass

    server = make_server(
        "127.0.0.1", 0, app.server, threaded=True, request_handler=QuietHandler
    )
    server_thread = threading.Thread(target=server.serve_forever, daemon=True)
    server_thread.start()
    results = {
        "method": {
            "start": "Actual synchronous clientside edit callback entry for a committed numeric edit (blur after typed value); no typing time/debounce waiting included.",
            "end": "Primary: all four engineering views followed by two requestAnimationFrame callbacks. The current UI requires three Plotly afterplot events plus a native meridional SVG carrying the accepted fingerprint; legacy UI requires four Plotly events. Secondary also requires Three.js renderer.render of matching accepted fingerprint. Wall remount is observed but not required for unrelated blade edits.",
            "paint_limit": "Two animation frames are a presentation proxy; no claim about physical display scanout. Headless Edge uses software WebGL (SwiftShader). Main plots may be below viewport; their update events are still required.",
            "network": "Loopback HTTP, no network throttling/compression; response bytes are serialized Content-Length. Separate wall-scene and evaluation requests run in parallel.",
            "stages": "Inclusive wall times; nested functions must not be summed. Browser totals are unprofiled except low-overhead wrappers and timestamp collection.",
            "repeat_policy": "One unreported warm-up edit per case, then alternating two valid nearby values. No concurrent study benchmarks intended.",
        },
        "environment": {
            "platform": platform.platform(),
            "python": sys.version,
            "logical_cpus": os.cpu_count(),
            "dash": dash.__version__,
            "plotly": plotly.__version__,
            "numpy": numpy.__version__,
            "scipy": scipy.__version__,
            "viewport": [1440, 1000],
            "device_scale_factor": 1,
            "view_mode": (
                "3D iframe scrolled into view"
                if args.in_view
                else "Initial top-of-page position; 3D iframe offscreen"
            ),
        },
        "repository": str(ROOT),
        "source_sha256": {
            str(path.relative_to(ROOT)): hashlib.sha256(path.read_bytes()).hexdigest()
            for path in sorted((ROOT / "turbodash/apps/app_impeller").rglob("*"))
            if path.is_file() and path.suffix in {".py", ".js", ".css"}
        },
        "startup": {"imports_ms": import_ms, "create_app_ms": create_app_ms},
        "cases": [],
    }
    try:
        with sync_playwright() as p:
            browser = p.chromium.launch(
                headless=True,
                channel="msedge",
                args=["--use-angle=swiftshader", "--enable-unsafe-swiftshader"],
            )
            results["environment"]["browser"] = browser.version
            page = browser.new_page(
                viewport={"width": 1440, "height": 1000}, device_scale_factor=1
            )
            page.set_default_timeout(90000)
            errors = []
            page.on("pageerror", lambda error: errors.append(str(error)))
            page.goto(f"http://127.0.0.1:{server.server_port}")
            page.wait_for_function(
                """() => document.getElementById('impeller-status')?.textContent==='Geometry up to date'
              && document.querySelector('#impeller-angle-plot .js-plotly-plot')?.data?.length===2
              && document.querySelector('#impeller-thickness-plot .js-plotly-plot')?.data?.length===2
              && (document.getElementById('impeller-profile-plot')
                ? document.querySelector('#impeller-profile-plot .js-plotly-plot')?.data?.length===6
                  && document.getElementById('wall-editor-overlay')?.dataset.fingerprint===window.__impellerAccepted?.fingerprint
                : document.querySelector('#impeller-channel-plot .js-plotly-plot')?.data?.length>=4
                  && document.querySelector('#impeller-stacking-plot .js-plotly-plot')?.data?.length===2)
              && !document.getElementById('wall-apply')?.disabled
              && document.getElementById('impeller-3d-frame')?.contentWindow.impellerReport?.fingerprint"""
            )
            results["startup"]["initial_navigation_ready_ms"] = page.evaluate(
                "new Promise(resolve=>requestAnimationFrame(()=>requestAnimationFrame(()=>resolve(performance.now()))))"
            )
            page.evaluate(INSTALL)
            if args.in_view:
                page.locator("#impeller-3d-frame").scroll_into_view_if_needed()
                page.evaluate(
                    "new Promise(resolve=>requestAnimationFrame(()=>requestAnimationFrame(resolve)))"
                )

            def edit(path, value):
                previous_revision = page.evaluate(
                    "window.__appProfile.active?.revision ?? -1"
                )
                container = page.locator(f'[data-parameter="{path}"]')
                field = container.locator("input[type=number]")
                if not field.is_visible():
                    # This acts only in the isolated headless automation session.
                    container.locator("xpath=ancestor::details[1]").locator(
                        ":scope > summary"
                    ).click()
                field.fill(str(value))
                field.press("Tab")
                page.wait_for_function(
                    "previous => window.__appProfile.active?.revision>previous && window.__appProfile.active?.complete>0 && window.__appProfile.active?.graphComplete>0",
                    arg=previous_revision,
                )
                sample = page.evaluate(
                    "JSON.parse(JSON.stringify(window.__appProfile.active))"
                )
                sample["longtasks"] = page.evaluate(
                    "sample => window.__appProfile.longtasks.filter(t=>t.start+t.duration>=sample.start && t.start<=sample.complete)",
                    sample,
                )
                assert len(sample["plots"]) == 4
                assert sample["fingerprint"] == page.evaluate(
                    "document.getElementById('impeller-3d-frame').contentWindow.impellerReport.fingerprint"
                )
                return sample

            cases = [
                (
                    "inlet_angle",
                    "sections.0.camberline.inlet_metal_angle_deg",
                    [-33.0, -32.64557397044923],
                ),
                ("rake", "rake.angle_deg", [2.0, 0.0]),
                (
                    "thickness",
                    "sections.0.thickness.maximum_thickness_m",
                    [6.5, 6.3709999981553635],
                ),
                ("wall_bow", "hub.bow", [0.01, 0.0]),
            ]
            if args.only:
                cases = [case for case in cases if case[0] == args.only]
            for name, path, values in cases:
                warmup = edit(path, values[0])
                samples = [edit(path, values[(i + 1) % 2]) for i in range(args.repeats)]
                case = {
                    "name": name,
                    "path": path,
                    "display_values": values,
                    "warmup_total_ms": warmup["total_ms"],
                    "samples": samples,
                    "summary": {
                        "total": summarize([s["total_ms"] for s in samples]),
                        "graphs": summarize([s["graph_ms"] for s in samples]),
                    },
                }
                for key in ("accept", "wallReady", "viewerDraw", "ready"):
                    observed = [s[key] - s["start"] for s in samples if s.get(key)]
                    if observed:
                        case["summary"][key + "_from_edit"] = summarize(observed)
                case["summary"]["four_plots_from_edit"] = summarize(
                    [max(s["plots"].values()) - s["start"] for s in samples]
                )
                case["summary"]["plots_and_3d_from_edit"] = summarize(
                    [
                        max(max(s["plots"].values()), s["viewerDraw"]) - s["start"]
                        for s in samples
                    ]
                )
                for stage in ("server_ms", "bytes"):
                    for output_type, matcher in (
                        ("evaluation", "impeller-evaluation"),
                        ("preview", "impeller-preview-evaluation"),
                        ("wall_scene", "wall-editor-scene"),
                    ):
                        values_at_stage = [
                            r[stage]
                            for s in samples
                            for r in s["requests"]
                            if matcher in r.get("output", "")
                        ]
                        if values_at_stage:
                            case["summary"][output_type + "_" + stage] = summarize(
                                values_at_stage, "bytes" if stage == "bytes" else "ms"
                            )
                evaluation_requests = [
                    r
                    for s in samples
                    for r in s["requests"]
                    if "impeller-evaluation" in r.get("output", "")
                ]
                if len(evaluation_requests) != args.repeats:
                    raise AssertionError(
                        "Expected one evaluation callback request per edit."
                    )
                case["summary"]["response_headers_to_json_end"] = summarize(
                    [r["jsonEnd"] - r["headers"] for r in evaluation_requests]
                )
                case["summary"]["evaluation_request_to_headers"] = summarize(
                    [r["headers"] - r["start"] for r in evaluation_requests]
                )
                case["summary"]["evaluation_json_serialization_framework"] = summarize(
                    [
                        r["server_ms"] - r["stages"]["evaluate"]
                        for r in evaluation_requests
                    ]
                )
                case["summary"]["edit_to_request"] = summarize(
                    [
                        min(r["start"] for r in s["requests"]) - s["start"]
                        for s in samples
                    ]
                )
                case["summary"]["synchronous_edit"] = summarize(
                    [s["editReturn"] - s["start"] for s in samples]
                )
                case["summary"]["edit_return_to_request"] = summarize(
                    [
                        min(r["start"] for r in s["requests"]) - s["editReturn"]
                        for s in samples
                    ]
                )
                case["summary"]["longtask_duration"] = summarize(
                    [sum(t["duration"] for t in s["longtasks"]) for s in samples]
                )
                case["summary"]["server_stages"] = {
                    key: summarize(
                        [
                            r["stages"][key]
                            for r in evaluation_requests
                            if key in r["stages"]
                        ]
                    )
                    for key in evaluation_requests[0]["stages"]
                }
                case["summary"]["last_json_end_to_complete"] = summarize(
                    [
                        s["complete"] - max(r["jsonEnd"] for r in s["requests"])
                        for s in samples
                    ]
                )
                results["cases"].append(case)
                args.output.write_text(
                    json.dumps(results, indent=2) + "\n", encoding="utf-8"
                )
                print(
                    json.dumps(
                        {
                            "case": name,
                            "graphs": case["summary"]["graphs"],
                            "total": case["summary"]["total"],
                        }
                    ),
                    flush=True,
                )
            results["page_errors"] = errors
            if errors:
                raise AssertionError(errors)
            page.screenshot(path=str(args.screenshot), full_page=True)
            browser.close()
    finally:
        server.shutdown()
        server_thread.join(timeout=10)
        for owner, attribute, original in reversed(originals):
            setattr(owner, attribute, original)
    args.output.write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")
    print(f"Wrote {args.output}", flush=True)


if __name__ == "__main__":
    main()
