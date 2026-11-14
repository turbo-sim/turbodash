"""Measure typed-edit to 2D/3D presentation with either repository revision.

Run each revision sequentially with the same config and Python environment.
Instrumentation is installed in memory; no production source is changed.
"""

from __future__ import annotations

import argparse
from collections import defaultdict
from copy import deepcopy
from functools import wraps
import hashlib
import json
import os
from pathlib import Path
import platform
import statistics
import subprocess
import sys
import threading
import time

INSTALL = r"""() => {
  const profile=window.__guiBenchmark={active:null,samples:[],longtasks:[]};
  if(PerformanceObserver.supportedEntryTypes.includes('longtask'))
    new PerformanceObserver(list=>{for(const task of list.getEntries())profile.longtasks.push({start:task.startTime,duration:task.duration});}).observe({type:'longtask',buffered:true});
  window.__armGuiBenchmark=path=>{profile.pending={path};};
  window.__armGuiDrag=()=>{const sample={drag:true,dragStart:performance.now(),start:performance.now(),requests:[],plots:{},previewFrames:[]};profile.active=sample;profile.samples.push(sample);};
  document.addEventListener('pointerup',()=>{const sample=profile.active;if(sample?.drag&&!sample.release){sample.release=performance.now();sample.start=sample.release;}},true);
  document.addEventListener('blur',event=>{
    if(!profile.pending || event.target.closest?.('[data-parameter]')?.dataset.parameter!==profile.pending.path)return;
    const sample={path:profile.pending.path,start:performance.now(),requests:[],plots:{}};
    profile.pending=null;profile.active=sample;profile.samples.push(sample);
  },true);
  const client=window.dash_clientside.impeller,edit=client.edit,accept=client.accept,renderPlots=client.renderGeometryPlots;
  client.edit=function(...args){
    const start=performance.now(),sample=profile.active,result=edit.apply(this,args);
    if(sample && typeof result?.[1]==='number')Object.assign(sample,{editStart:start,editReturn:performance.now(),revision:result[1]});
    return result;
  };
  client.accept=function(...args){
    const sample=profile.active,result=accept.apply(this,args),packet=args[0];
    if(sample && packet?.valid && packet.revision===sample.revision)Object.assign(sample,{accept:performance.now(),fingerprint:packet.fingerprint});
    return result;
  };
  client.renderGeometryPlots=function(...args){
    const sample=profile.active;
    if(sample?.accept && window.__impellerAccepted?.fingerprint===sample.fingerprint)sample.packetUpdate=performance.now();
    return renderPlots.apply(this,args);
  };
  const proto=window.ImpellerGeometryPlot.prototype,setData=proto.setData,render=proto.render;
  proto.setData=function(...args){
    const result=setData.apply(this,args),sample=profile.active;
    if(sample?.packetUpdate)this.__benchmarkRevision=sample.revision;
    return result;
  };
  proto.render=function(...args){
    const result=render.apply(this,args),sample=profile.active;
    if(sample?.drag && !sample.release && this.kind==='thickness')sample.previewFrames.push(performance.now());
    if(sample?.accept && sample.revision===this.__benchmarkRevision && !sample.plots[this.kind])sample.plots[this.kind]=performance.now();
    return result;
  };
  const frame=document.getElementById('impeller-3d-frame').contentWindow,viewer=frame.impellerViewer;
  const update=viewer.updateGeometry,draw=viewer.renderer.render;
  viewer.updateGeometry=function(packet,...args){
    const sample=profile.active,matched=sample?.fingerprint===packet?.fingerprint;
    if(matched)sample.viewerUpdateStart=performance.now();
    const result=update.call(this,packet,...args);
    if(matched)sample.viewerUpdateEnd=performance.now();
    return result;
  };
  viewer.renderer.render=function(...args){
    const result=draw.apply(this,args),sample=profile.active;
    if(sample?.fingerprint===frame.impellerReport?.fingerprint && sample.viewerUpdateEnd && !sample.viewerDraw)sample.viewerDraw=performance.now();
    return result;
  };
  const fetch=window.fetch;
  window.fetch=async function(url,...args){
    const sample=profile.active;
    if(!sample || !['_dash-update-component','_impeller_thickness/preview'].some(key=>String(url).includes(key)))return fetch.call(this,url,...args);
    const item={start:performance.now()};sample.requests.push(item);
    const response=await fetch.call(this,url,...args);
    Object.assign(item,{headers:performance.now(),server_ms:Number(response.headers.get('X-Bench-Server-Ms')),stages:JSON.parse(response.headers.get('X-Bench-Stages')||'{}'),bytes:Number(response.headers.get('Content-Length')),output:response.headers.get('X-Bench-Output')});
    const parse=response.json.bind(response);
    response.json=async function(...a){item.jsonStart=performance.now();const result=await parse(...a);item.jsonEnd=performance.now();return result;};
    return response;
  };
  function monitor(){
    const sample=profile.active;
    if(sample?.accept && !sample.graphComplete && ['angles','thickness','profiles','meridional'].every(kind=>sample.plots[kind])){
      sample.graphComplete=-1;
      requestAnimationFrame(()=>requestAnimationFrame(()=>sample.graphComplete=performance.now()));
    }
    if(sample?.graphComplete>0 && sample.viewerDraw && !sample.complete){
      sample.complete=-1;
      requestAnimationFrame(()=>requestAnimationFrame(()=>sample.complete=performance.now()));
    }
    requestAnimationFrame(monitor);
  }
  requestAnimationFrame(monitor);
  return true;
}"""


def summary(values):
    values = sorted(values)
    n = len(values)
    return {
        "n": n,
        "median_ms": statistics.median(values),
        "min_ms": values[0],
        "max_ms": values[-1],
        "p10_ms": (
            values[0]
            if n == 1
            else statistics.quantiles(values, n=10, method="inclusive")[0]
        ),
        "p90_ms": (
            values[-1]
            if n == 1
            else statistics.quantiles(values, n=10, method="inclusive")[8]
        ),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo", required=True, type=Path)
    parser.add_argument("--config", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--repeats", type=int, default=5)
    parser.add_argument("--splitters", choices=("off", "on", "both"), default="both")
    parser.add_argument("--edge", choices=("cut_off", "rounded"), default="cut_off")
    parser.add_argument("--only", choices=("angle", "thickness", "channel"))
    parser.add_argument(
        "--drag",
        action="store_true",
        help="Also measure a thickness peak drag/release per splitter state.",
    )
    parser.add_argument(
        "--cpu-profile",
        type=Path,
        help="Separate diagnostic JavaScript CPU trace; timings from this run include profiler overhead.",
    )
    args = parser.parse_args()
    repo = args.repo.resolve()
    sys.path.insert(0, str(repo))
    from flask import g, has_request_context, request
    from playwright.sync_api import sync_playwright
    from werkzeug.serving import make_server, WSGIRequestHandler
    import yaml
    from turbodash.apps.app_impeller import (
        app as app_module,
        model,
        plots,
        viewer,
        walls,
    )

    assert Path(app_module.__file__).resolve().is_relative_to(repo)
    source = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    source["numerics"].update(
        streamwise_points=161, spanwise_points=17, integration_points=2001
    )
    source.setdefault("construction", {}).update(splitter_length_fraction=0.65)
    for control in source["sections"]:
        control["thickness"]["family"] = "naca"
        control["thickness"]["trailing_edge_shape"] = args.edge

    originals = []

    def instrument(owner, attribute, label):
        original = getattr(owner, attribute)

        @wraps(original)
        def wrapped(*a, **kw):
            start = time.perf_counter()
            try:
                return original(*a, **kw)
            finally:
                if has_request_context() and hasattr(g, "benchmark_stages"):
                    g.benchmark_stages[label] += 1000 * (time.perf_counter() - start)

        originals.append((owner, attribute, original))
        setattr(owner, attribute, wrapped)

    for owner, attribute, label in (
        (model, "evaluate", "evaluate"),
        (model, "validate_config", "validate_config"),
        (model, "build_impeller", "build_impeller"),
        (model, "build_disk", "build_disk"),
        (plots, "build_figures", "build_figures"),
        (plots, "metric_cards", "metric_cards"),
        (viewer, "payload", "viewer_payload"),
        (walls, "overlay_data", "meridional_overlay"),
        (walls._editor, "make_scene", "wall_editor_scene"),
        (model, "preview", "preview"),
    ):
        if hasattr(owner, attribute):
            instrument(owner, attribute, label)

    output = {
        "repository": str(repo),
        "commit": subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=repo, text=True
        ).strip(),
        "config_sha256": hashlib.sha256(args.config.read_bytes()).hexdigest(),
        "source_sha256": {
            str(path.relative_to(repo)): hashlib.sha256(path.read_bytes()).hexdigest()
            for path in sorted(
                {
                    path
                    for directory in (
                        "apps/app_impeller",
                        "geometry/impeller",
                        "geometry/blade_parametrization",
                        "visualization/assets",
                    )
                    for path in (repo / "turbodash" / directory).rglob("*")
                }
            )
            if path.suffix in {".py", ".js", ".css"}
        },
        "environment": {
            "python": sys.version,
            "platform": platform.platform(),
            "logical_cpus": os.cpu_count(),
            "graphics": "headless Edge / SwiftShader",
            "viewport": [1600, 1500],
        },
        "method": {
            "cpu_profile": str(args.cpu_profile) if args.cpu_profile else None,
            "start": "Native input blur capture immediately before the committed typed edit callback; filling/typing excluded.",
            "end": "All four matching accepted 2D plots rendered plus two animation frames; then that 2D presentation proxy and a matching 3D renderer draw plus two animation frames. These are presentation proxies, not physical scan-out measurements.",
            "requests": "Loopback HTTP; production app callback split between geometry/figures evaluation and independent viewer payload; no throttling.",
            "server_stages": "Inclusive request wall times; nested stages must not be summed. Python imports and first app construction are reported separately.",
            "decode": "Response headers to JSON promise completion includes transfer, scheduling and parsing; it is not isolated parser time.",
            "cache": "One discarded warmup per edit kind, then unique values, so completed geometry result cache cannot skip measured builds. Meridional preparation stays warm for angle/thickness edits; channel edits invalidate it.",
            "repeat_policy": "Measurements intended to run sequentially, without concurrent benchmark batches.",
        },
        "cases": [],
        "errors": [],
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)

    class QuietHandler(WSGIRequestHandler):
        def log_request(self, *a, **kw):
            pass

    flags = [False, True] if args.splitters == "both" else [args.splitters == "on"]
    try:
        with sync_playwright() as pw:
            browser = pw.chromium.launch(
                headless=True,
                channel="msedge",
                args=["--use-angle=swiftshader", "--enable-unsafe-swiftshader"],
            )
            output["environment"]["browser"] = browser.version
            for splitters in flags:
                config = deepcopy(source)
                config["construction"]["splitters"] = splitters
                model.clear_completed_geometry_cache()
                start = time.perf_counter()
                app = app_module.create_app(config)
                create_ms = 1000 * (time.perf_counter() - start)

                @app.server.before_request
                def before_request():
                    g.benchmark_start = time.perf_counter()
                    g.benchmark_stages = defaultdict(float)

                @app.server.after_request
                def after_request(response):
                    response.headers["X-Bench-Server-Ms"] = str(
                        1000 * (time.perf_counter() - g.benchmark_start)
                    )
                    response.headers["X-Bench-Stages"] = json.dumps(
                        dict(g.benchmark_stages), separators=(",", ":")
                    )
                    body = (
                        request.get_json(silent=True)
                        if request.method == "POST"
                        else None
                    )
                    response.headers["X-Bench-Output"] = (body or {}).get(
                        "output", request.path
                    )
                    return response

                server = make_server(
                    "127.0.0.1",
                    0,
                    app.server,
                    threaded=True,
                    request_handler=QuietHandler,
                )
                thread = threading.Thread(target=server.serve_forever, daemon=True)
                thread.start()
                context = browser.new_context(
                    viewport={"width": 1600, "height": 1500}, device_scale_factor=1
                )
                page = context.new_page()
                cpu_session = None
                page.set_default_timeout(90000)
                page.on("pageerror", lambda error: output["errors"].append(str(error)))
                try:
                    page.goto(f"http://127.0.0.1:{server.server_port}/")
                    page.wait_for_function(
                        "window.__impellerAccepted && window.ImpellerGeometryPlot && ['angles','thickness','profiles'].every(k=>window.__impellerGeometryPlots?.plots[k]) && window.__impellerMeridionalState?.plot && document.getElementById('impeller-3d-frame')?.contentWindow?.impellerReport?.fingerprint===window.__impellerAccepted.fingerprint"
                    )
                    page.evaluate(
                        "new Promise(resolve=>requestAnimationFrame(()=>requestAnimationFrame(resolve)))"
                    )
                    first_ready = page.evaluate("performance.now()")
                    page.locator("#impeller-3d-frame").scroll_into_view_if_needed()
                    page.evaluate(INSTALL)
                    if args.cpu_profile:
                        cpu_session = context.new_cdp_session(page)
                        cpu_session.send("Profiler.enable")
                        cpu_session.send(
                            "Profiler.setSamplingInterval", {"interval": 1000}
                        )
                        cpu_session.send("Profiler.start")
                    output.setdefault("startup", []).append(
                        {
                            "splitters": splitters,
                            "create_app_ms": create_ms,
                            "navigation_to_ready_ms": first_ready,
                        }
                    )
                    angle = config["sections"][0]["camberline"]["inlet_metal_angle_deg"]
                    thickness = (
                        1000 * config["sections"][0]["thickness"]["maximum_thickness_m"]
                    )
                    # A common editable physical channel dimension in both revisions.
                    cases = [
                        (
                            "angle",
                            "angles",
                            "sections.0.camberline.inlet_metal_angle_deg",
                            angle,
                            0.031,
                        ),
                        (
                            "thickness",
                            "thickness",
                            "sections.0.thickness.maximum_thickness_m",
                            thickness,
                            0.017,
                        ),
                        (
                            "channel",
                            "channel",
                            "dimensions.hub_outlet_axial_position",
                            None,
                            0.023,
                        ),
                    ]
                    if args.only:
                        cases = [case for case in cases if case[0] == args.only]
                    for name, panel, path, base, step in cases:
                        page.locator(f"#impeller-inspector-tab-{panel}").click()
                        field = page.locator(
                            f'[data-parameter="{path}"] input[type="number"]'
                        )
                        field.scroll_into_view_if_needed()
                        if base is None:
                            base = float(field.input_value())
                        samples = []
                        for index in range(args.repeats + 1):
                            value = base + step * (index + 1)
                            field.fill(f"{value:.12g}")
                            page.locator(
                                "#impeller-3d-frame"
                            ).scroll_into_view_if_needed()
                            page.evaluate(
                                "new Promise(resolve=>requestAnimationFrame(()=>requestAnimationFrame(resolve)))"
                            )
                            page.evaluate("path=>window.__armGuiBenchmark(path)", path)
                            field.press("Tab")
                            page.wait_for_function(
                                "window.__guiBenchmark.active?.complete>0"
                            )
                            sample = page.evaluate(
                                "JSON.parse(JSON.stringify(window.__guiBenchmark.active))"
                            )
                            sample["value"] = value
                            sample["longtasks"] = page.evaluate(
                                "s=>window.__guiBenchmark.longtasks.filter(t=>t.start+t.duration>=s.start&&t.start<=s.complete)",
                                sample,
                            )
                            evaluation = [
                                r
                                for r in sample["requests"]
                                if r.get("output") == "impeller-evaluation.data"
                            ]
                            preview = [
                                r
                                for r in sample["requests"]
                                if r.get("output") == "impeller-preview-evaluation.data"
                            ]
                            assert len(evaluation) == len(preview) == 1, sample[
                                "requests"
                            ]
                            assert sample["fingerprint"] == page.evaluate(
                                "document.getElementById('impeller-3d-frame').contentWindow.impellerReport.fingerprint"
                            )
                            if index:
                                samples.append(sample)
                        measures = {
                            "total": [s["complete"] - s["start"] for s in samples],
                            "plots": [s["graphComplete"] - s["start"] for s in samples],
                            "accept": [s["accept"] - s["start"] for s in samples],
                            "client_edit": [
                                s["editReturn"] - s["editStart"] for s in samples
                            ],
                            "viewer_update": [
                                s["viewerUpdateEnd"] - s["viewerUpdateStart"]
                                for s in samples
                            ],
                            "viewer_draw_from_edit": [
                                s["viewerDraw"] - s["start"] for s in samples
                            ],
                            "edit_to_request": [
                                min(r["start"] for r in s["requests"]) - s["start"]
                                for s in samples
                            ],
                            "longtask_duration": [
                                sum(t["duration"] for t in s["longtasks"])
                                for s in samples
                            ],
                        }
                        for kind, key in (
                            ("evaluation", "impeller-evaluation.data"),
                            ("preview", "impeller-preview-evaluation.data"),
                        ):
                            requests = [
                                next(r for r in s["requests"] if r.get("output") == key)
                                for s in samples
                            ]
                            measures[kind + "_server"] = [
                                r["server_ms"] for r in requests
                            ]
                            measures[kind + "_request_headers"] = [
                                r["headers"] - r["start"] for r in requests
                            ]
                            measures[kind + "_decode"] = [
                                r["jsonEnd"] - r["headers"] for r in requests
                            ]
                            stage_keys = set().union(*(r["stages"] for r in requests))
                            for stage in stage_keys:
                                measures[kind + "_" + stage] = [
                                    r["stages"].get(stage, 0) for r in requests
                                ]
                        result = {
                            "name": name,
                            "splitters": splitters,
                            "edge": args.edge,
                            "path": path,
                            "samples": samples,
                            "summary": {
                                key: summary(values) for key, values in measures.items()
                            },
                        }
                        result["response_bytes"] = {
                            kind: statistics.median(
                                [
                                    r["bytes"]
                                    for s in samples
                                    for r in s["requests"]
                                    if r.get("output") == key
                                ]
                            )
                            for kind, key in (
                                ("evaluation", "impeller-evaluation.data"),
                                ("preview", "impeller-preview-evaluation.data"),
                            )
                        }
                        output["cases"].append(result)
                        args.output.write_text(
                            json.dumps(output, indent=2) + "\n", encoding="utf-8"
                        )
                        print(
                            json.dumps(
                                {
                                    "case": name,
                                    "splitters": splitters,
                                    "total": result["summary"]["total"],
                                    "plots": result["summary"]["plots"],
                                }
                            ),
                            flush=True,
                        )
                    if args.drag:
                        page.locator("#impeller-inspector-tab-thickness").click()
                        marker = page.locator(
                            '#impeller-thickness-plot .impeller-three-handle[data-section="hub"][data-index="0"]'
                        )
                        marker.scroll_into_view_if_needed()
                        box = marker.bounding_box()
                        assert box
                        accepted_revision = page.evaluate(
                            "window.__impellerAccepted.revision"
                        )
                        page.evaluate("window.__armGuiDrag()")
                        page.mouse.move(
                            box["x"] + box["width"] / 2, box["y"] + box["height"] / 2
                        )
                        page.mouse.down()
                        page.mouse.move(
                            box["x"] + box["width"] / 2,
                            box["y"] + box["height"] / 2 - 18,
                            steps=18,
                        )
                        page.wait_for_function(
                            "window.__guiBenchmark.active.requests.some(r=>r.output?.includes('_impeller_thickness/preview')&&r.jsonEnd)"
                        )
                        before_release = page.evaluate(
                            "JSON.parse(JSON.stringify(window.__guiBenchmark.active))"
                        )
                        assert not any(
                            r.get("output") == "impeller-evaluation.data"
                            for r in before_release["requests"]
                        )
                        assert (
                            page.evaluate("window.__impellerAccepted.revision")
                            == accepted_revision
                        )
                        assert page.evaluate(
                            "document.getElementById('impeller-3d-frame').contentWindow.impellerReport.fingerprint===window.__impellerAccepted.fingerprint"
                        )
                        page.mouse.up()
                        page.wait_for_function(
                            "window.__guiBenchmark.active?.complete>0"
                        )
                        sample = page.evaluate(
                            "JSON.parse(JSON.stringify(window.__guiBenchmark.active))"
                        )
                        evaluations = [
                            r
                            for r in sample["requests"]
                            if r.get("output") == "impeller-evaluation.data"
                        ]
                        assert len(evaluations) == 1
                        previews = [
                            r
                            for r in before_release["requests"]
                            if r.get("output", "").endswith(
                                "/_impeller_thickness/preview"
                            )
                            and r.get("jsonEnd")
                        ]
                        drag_result = {
                            "name": "thickness_drag",
                            "splitters": splitters,
                            "edge": args.edge,
                            "sample": sample,
                            "preview_request_to_json": summary(
                                [r["jsonEnd"] - r["start"] for r in previews]
                            ),
                            "preview_server": summary(
                                [r["server_ms"] for r in previews]
                            ),
                            "preview_frames": len(before_release["previewFrames"]),
                            "full_builds_during_drag": 0,
                            "full_evaluations_after_release": 1,
                            "release_to_complete_ms": sample["complete"]
                            - sample["release"],
                            "release_to_2d_ms": sample["graphComplete"]
                            - sample["release"],
                        }
                        output.setdefault("drag_cases", []).append(drag_result)
                        args.output.write_text(
                            json.dumps(output, indent=2) + "\n", encoding="utf-8"
                        )
                        print(
                            json.dumps(
                                {
                                    "drag_splitters": splitters,
                                    "release_ms": drag_result["release_to_complete_ms"],
                                    "preview_ms": drag_result[
                                        "preview_request_to_json"
                                    ]["median_ms"],
                                }
                            ),
                            flush=True,
                        )
                except Exception as error:
                    output["failure"] = repr(error)
                    try:
                        output["failure_state"] = page.evaluate(
                            "({sample:window.__guiBenchmark?.active,status:document.getElementById('impeller-status')?.textContent,error:document.getElementById('impeller-error')?.textContent,accepted:window.__impellerAccepted?.revision,draft:window.__impellerDraftState?.revision})"
                        )
                    except Exception:
                        pass
                    raise
                finally:
                    if args.cpu_profile and "cpu_session" in locals() and cpu_session:
                        profile = cpu_session.send("Profiler.stop")["profile"]
                        destination = args.cpu_profile.with_name(
                            args.cpu_profile.stem
                            + ("_splitters" if splitters else "_main")
                            + args.cpu_profile.suffix
                        )
                        destination.parent.mkdir(parents=True, exist_ok=True)
                        destination.write_text(json.dumps(profile), encoding="utf-8")
                    context.close()
                    server.shutdown()
                    thread.join(timeout=10)
            browser.close()
    finally:
        for owner, attribute, original in reversed(originals):
            setattr(owner, attribute, original)
        args.output.write_text(json.dumps(output, indent=2) + "\n", encoding="utf-8")
    assert not output["errors"], output["errors"]


if __name__ == "__main__":
    main()
