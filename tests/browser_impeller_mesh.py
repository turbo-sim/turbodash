"""Generate and inspect a real impeller mesh in an isolated browser.

Run ``python tests/browser_impeller_mesh.py --software-rendering``. The runner
uses a fresh temporary server and mesh-job cache, never a running user app.
Artifacts default to the ignored development/impeller/output/mesh_checks.
An optional --dense-scene JSON exercises the renderer with an existing native
scene from real saved cells, without regenerating a large mesh.
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import sys
import tempfile
import threading
import time

ROOT = Path(__file__).resolve().parents[1]
sys.dont_write_bytecode = True
os.environ["PYTHONDONTWRITEBYTECODE"] = "1"

SMALL_MESH = {
    "target_size_mm": 30.0,
    "first_height_mm": 0.24,
    "inflation_growth": 1.2,
    "span_layers": 2,
    "profile_points": 201,
    "endwall_hub_first_height_mm": .12,
    "endwall_shroud_first_height_mm": .18,
    "endwall_linked": [],
}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo", type=Path, default=ROOT)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--dense-scene", type=Path)
    parser.add_argument("--browser-channel", default="msedge" if sys.platform == "win32" else None)
    parser.add_argument("--software-rendering", action="store_true")
    args = parser.parse_args()
    repo = args.repo.resolve()
    args.output = (args.output or repo / "development/impeller/output/mesh_checks").resolve()
    args.output.mkdir(parents=True, exist_ok=True)
    private_temp = args.output / "temp"
    private_temp.mkdir(exist_ok=True)
    # The worker inherits these standard environment settings. Its job cache
    # stays separate from all running user sessions and their admission limits.
    os.environ.update(TEMP=str(private_temp), TMP=str(private_temp))
    tempfile.tempdir = str(private_temp)
    sys.path.insert(0, str(repo))
    from playwright.sync_api import sync_playwright
    from werkzeug.serving import WSGIRequestHandler, make_server
    from turbodash.apps.app_impeller import app as app_module, model, meshing_view
    from turbodash.apps.shared import mesh_jobs
    from turbodash.geometry.impeller.meshing import load_section

    assert Path(app_module.__file__).resolve().is_relative_to(repo)
    assert mesh_jobs.CACHE_ROOT.resolve().is_relative_to(private_temp)
    output = {"repository": str(repo), "checks": [], "errors": [], "screenshots": [], "network": []}
    config = model.default_config()
    # Exercise the cut-off cap treatment independently of the app's default.
    for section in config["sections"]:
        section["thickness"]["trailing_edge_shape"] = "cut_off"
    app = app_module.create_app(config)

    class QuietHandler(WSGIRequestHandler):
        def log_request(self, *args, **kwargs):
            pass

    server = make_server("127.0.0.1", 0, app.server, threaded=True, request_handler=QuietHandler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    browser = None

    def check(message):
        output["checks"].append(message)
        print("PASS " + message, flush=True)

    def set_values(page, values):
        page.evaluate("values=>{for(const[id,value]of Object.entries(values))window.dash_clientside.set_props(id,{value});}", values)

    def startup(page):
        page.goto(f"http://127.0.0.1:{server.server_port}/")
        page.wait_for_function("window.__impellerAccepted && window.ImpellerGeometryPlot && window.__impellerMeshPlots")
        assert page.locator(".impeller-three-canvas").count() == 4, "empty mesh views must not allocate WebGL contexts"
        set_values(page, {"impeller-workbench-tab": "meshing"})
        set_values(page, {"impeller-mesh-" + key: value for key, value in SMALL_MESH.items()})
        page.locator("#impeller-mesh-generate").wait_for(state="visible")
        page.wait_for_function("!document.getElementById('impeller-mesh-generate').disabled")
        page.wait_for_function("document.getElementById('impeller-mesh-shroud-settings').style.display!=='none'")

    def native_ready(page):
        page.wait_for_function("""()=>{
          const n=window.__impellerMeshPlots;
          return n?.plots.profile?.data?.meta?.section_cells>0 && !n.scenes.profile.empty
            && n.plots.profile.host.dataset.meshFingerprint===window.__impellerAccepted.fingerprint;
        }""", timeout=240000)
        page.evaluate("new Promise(r=>requestAnimationFrame(()=>requestAnimationFrame(r)))")

    def snapshot(page, name, selector=".impeller-mesh-plot-grid"):
        path = args.output / (name + ".png")
        page.locator(selector).scroll_into_view_if_needed()
        page.locator(selector).screenshot(path=str(path))
        output["screenshots"].append(str(path))

    def instrument(page):
        page.evaluate("""()=>{
          const plot=window.__impellerMeshPlots.plots.profile,gl=plot.renderer.getContext();
          const previous=window.__meshCheck;
          if(previous?.listener)previous.host.removeEventListener('impeller-three-render',previous.listener);
          window.__meshCheck={calls:{createProgram:0,compileShader:0,linkProgram:0},originals:[],frames:[],host:plot.host};
          for(const name of Object.keys(window.__meshCheck.calls)){
            const original=gl[name];window.__meshCheck.originals.push({gl,name,original});
            gl[name]=function(...args){window.__meshCheck.calls[name]++;return original.apply(this,args);};
          }
          const state=window.__meshCheck;state.listener=()=>state.frames.push(performance.now());
          plot.host.addEventListener('impeller-three-render',state.listener);
        }""")

    def pan_zoom(page):
        host = page.locator("#impeller-mesh-profile")
        host.scroll_into_view_if_needed()
        box = host.bounding_box()
        x, y = box["x"] + box["width"] * 0.55, box["y"] + box["height"] * 0.5
        before = page.evaluate("window.__impellerMeshPlots.plots.profile.bounds")
        page.mouse.move(x, y); page.mouse.down()
        page.mouse.move(x + 45, y + 18, steps=12); page.mouse.up()
        page.mouse.wheel(0, -180)
        page.wait_for_function("before=>JSON.stringify(window.__impellerMeshPlots.plots.profile.bounds)!==JSON.stringify(before)", arg=before)
        page.evaluate("new Promise(r=>requestAnimationFrame(()=>requestAnimationFrame(r)))")
        return page.evaluate("window.__impellerMeshPlots.plots.profile.bounds")

    try:
        with sync_playwright() as pw:
            browser = pw.chromium.launch(channel=args.browser_channel, headless=True,
                args=["--use-angle=swiftshader", "--enable-unsafe-swiftshader"] if args.software_rendering else [])
            context = browser.new_context(viewport={"width": 1720, "height": 1200}, device_scale_factor=1)
            page = context.new_page()
            page.set_default_timeout(60000)
            page.on("pageerror", lambda error: output["errors"].append(str(error)))
            page.on("request", lambda request: output["network"].append(request.url))
            startup(page)
            assert not page.locator(".js-plotly-plot").count()
            assert page.evaluate("typeof window.Plotly==='undefined'")
            assert not any("plotly" in url.lower() and ".js" in url.lower() for url in output["network"])
            assert not page.locator("#impeller-mesh-blade_size_mm").count()
            assert not page.locator("#impeller-mesh-inflation_thickness_mm").count()
            assert page.locator("#impeller-mesh-cutoff_resolution").input_value() == "8"
            check("new derived meshing controls; no Plotly scripts, graph elements or empty mesh contexts")
            page.locator("#impeller-mesh-generate").click()
            print("Waiting for the actual Gmsh reference mesh...", flush=True)
            native_ready(page)
            folder = max(mesh_jobs.CACHE_ROOT.glob("*/identity.json"), key=lambda path: path.stat().st_mtime_ns).parent
            identity = json.loads((folder / "identity.json").read_text(encoding="utf-8"))
            section, design = load_section(folder)
            feature = json.loads((folder / "reference_summary.json").read_text())["core_transition"]["cutoff_transition"]
            assert feature["cap_elements"] >= 8
            assert feature["first_ring_nodes_fixed"] and not feature["connectivity_changed"]
            output["cutoff_transition"] = feature
            cells = sum(len(values) for values in section["cells"].values())
            record = page.evaluate("""()=>{
              const p=window.__impellerMeshPlots.plots.profile;
              const batch=p.content.children.find(o=>o.userData.plotCurveName==='Cell edges');
              return {meta:p.data.meta,objects:p.content.children.length,points:p.data.curves[0].points.length,
                edges:batch.geometry.attributes.position?batch.geometry.attributes.position.count/2:batch.geometry.attributes.instanceStart.count};
            }""")
            assert record["meta"]["section_cells"] == cells > 0
            assert record["points"] == 2 * record["meta"]["cell_edges"]
            assert record["edges"] == record["meta"]["cell_edges"]
            assert record["objects"] < 30, "cells must be GPU batches, not individual objects"
            output["reference"] = {"directory": str(folder), "cells": cells, "display": record}
            check("actual saved triangle/quad cell counts and perimeter edges reach one GPU batch")
            snapshot(page, "desktop_mesh")

            camera = pan_zoom(page)
            for coordinate in ("m_prime", "m", "m_normalized", "m_prime_normalized"):
                set_values(page, {"impeller-mesh-coordinate": coordinate})
                page.wait_for_function("c=>window.__impellerMeshPlots.scenes.profile.coordinate===c", arg=coordinate)
                assert page.evaluate("window.__impellerMeshPlots.scenes.profile.meta.section_cells") == cells
                page.evaluate("new Promise(r=>requestAnimationFrame(()=>requestAnimationFrame(r)))")
            instrument(page)
            camera = pan_zoom(page)
            canvas = page.evaluate("window.__impellerMeshPlots.plots.profile.canvas===document.querySelector('#impeller-mesh-profile canvas')")
            set_values(page, {"impeller-workbench-tab": "geometry"})
            set_values(page, {"impeller-workbench-tab": "meshing"})
            native_ready(page)
            assert page.evaluate("window.__impellerMeshPlots.plots.profile.bounds") == camera
            assert canvas
            page.locator("#impeller-mesh-profile-fit").click()
            page.wait_for_function("before=>JSON.stringify(window.__impellerMeshPlots.plots.profile.bounds)!==JSON.stringify(before)", arg=camera)
            check("four coordinate charts, pan, zoom, Fit and tab switches preserve native cameras")
            gpu = page.evaluate("""()=>{
              const s=window.__meshCheck;for(const {gl,name,original}of s.originals)gl[name]=original;
              s.host.removeEventListener('impeller-three-render',s.listener);
              return {calls:s.calls,frames:s.frames.length};
            }""")
            assert not any(gpu["calls"].values()), gpu
            output["mesh_interaction"] = gpu

            # Wait for the actual worker to finish; its reference is already
            # visible while sweeping. Both success and numerical sweep failure
            # are legitimate outcomes for the editable geometry.
            page.wait_for_function("window.__impellerMeshStatus?.state!=='running'", timeout=240000)
            status = mesh_jobs.job_status(identity)
            first_id = identity["id"]
            first_buffer = page.evaluate("window.__impellerMeshPlots.plots.profile.content.children.find(o=>o.userData.plotCurveName==='Cell edges').geometry.uuid")
            page.locator("#impeller-mesh-generate").click()
            page.wait_for_function("window.__impellerMeshPlots.scenes.profile.empty===true")
            native_ready(page)
            folder = max(mesh_jobs.CACHE_ROOT.glob("*/identity.json"), key=lambda path: path.stat().st_mtime_ns).parent
            identity = json.loads((folder / "identity.json").read_text(encoding="utf-8"))
            assert identity["id"] != first_id
            assert page.evaluate("JSON.parse(window.__impellerMeshPlots.scenes.profile._mesh_key)[0]") == identity["id"]
            next_buffer = page.evaluate("window.__impellerMeshPlots.plots.profile.content.children.find(o=>o.userData.plotCurveName==='Cell edges').geometry.uuid")
            assert next_buffer != first_buffer, "same-input regeneration must upload the new job's saved cells"
            section, _ = load_section(folder)
            cells = sum(len(values) for values in section["cells"].values())
            assert page.evaluate("window.__impellerMeshPlots.scenes.profile.meta.section_cells") == cells
            output["regeneration"] = {"first_job": first_id, "next_job": identity["id"], "new_cells": cells}
            check("same-input regeneration uses the new job and GPU buffers; delayed prior jobs cannot survive")
            page.wait_for_function("window.__impellerMeshStatus?.state!=='running'", timeout=240000)
            status = mesh_jobs.job_status(identity)
            output["worker_state"] = status.get("state")
            assert status.get("state") == "complete", status
            endwall = status["manifest"]["summary"]["endwall_inflation"]
            output["endwall_inflation"] = endwall
            assert endwall["total_layers"] > SMALL_MESH["span_layers"]
            for side, target in (("hub", .12), ("shroud", .18)):
                assert abs(endwall["first_normal_height_mm"][side]["median"] / target - 1) < .01
            page.wait_for_function("n=>window.__impellerMeshPlots.scenes.meridional.meta.span_layers===n", arg=endwall["total_layers"])
            snapshot(page, "physical_endwall_mesh")
            set_values(page, {"impeller-mesh-endwall_hub_mode": "layers"})
            page.wait_for_function("document.getElementById('impeller-mesh-field-endwall_hub_layers').style.display!=='none'")
            assert page.locator("#impeller-mesh-field-endwall_hub_thickness_mm").evaluate("e=>e.style.display") == "none"
            set_values(page, {"impeller-mesh-endwall_hub_mode": "auto"})
            native_ready(page)
            check("physical endwall heights, automatic extra layers, saved meridional grid and extent-control visibility")
            handle = {**identity, "geometry_fingerprint": page.evaluate("window.__impellerAccepted.fingerprint")}
            failed = {**status, "state": "failed", "reference_available": True,
                "message": "Browser regression: volume stage unavailable",
                "manifest": {**status.get("manifest", {}), "stage": "reference"}}
            page.evaluate("s=>window.dash_clientside.set_props('impeller-mesh-status',{data:s})", failed)
            page.wait_for_function("document.getElementById('impeller-mesh-plot-message').textContent.includes('3D generation failed')")
            assert page.evaluate("window.__impellerMeshPlots.scenes.profile.meta.section_cells") == cells
            check("real 2D reference stays available when the volume-stage status reports failure")

            camera = pan_zoom(page)
            set_values(page, {"impeller-mesh-target_size_mm": 31})
            page.wait_for_function("window.__impellerMeshPlots.scenes.profile.empty===true")
            set_values(page, {"impeller-mesh-target_size_mm": 30})
            native_ready(page)
            assert page.evaluate("window.__impellerMeshPlots.plots.profile.bounds") == camera
            check("mesh-setting invalidation clears stale cells and restoring settings retains the camera")
            if args.dense_scene:
                dense = json.loads(args.dense_scene.read_text(encoding="utf-8"))
                saved = page.evaluate("window.__impellerMeshPlots.scenes.profile")
                page.evaluate("scene=>window.dash_clientside.impellerMeshViews.renderMeshPlots(scene,window.__impellerMeshPlots.scenes.meridional)", dense["scene"])
                page.wait_for_function("window.__impellerMeshPlots.plots.profile.data.meta.section_cells>=30000")
                page.evaluate("new Promise(r=>requestAnimationFrame(()=>requestAnimationFrame(r)))")
                instrument(page)
                started = time.perf_counter(); pan_zoom(page)
                dense_stats = page.evaluate("""()=>{
                  const s=window.__meshCheck,p=window.__impellerMeshPlots.plots.profile;
                  for(const {gl,name,original}of s.originals)gl[name]=original;
                  s.host.removeEventListener('impeller-three-render',s.listener);
                  return {calls:s.calls,frames:s.frames.length,cells:p.data.meta.section_cells,objects:p.content.children.length};
                }""")
                dense_stats["interaction_wall_s"] = time.perf_counter() - started
                dense_stats["draw_completion"] = page.evaluate("""async()=>{
                  const p=window.__impellerMeshPlots.plots.profile,base=p.data,bounds=JSON.parse(JSON.stringify(p.bounds)),gl=p.renderer.getContext(),results={};
                  // Same exact edges and camera; finish drains earlier work.
                  // Samples include JS draw submission and GPU completion,
                  // excluding Playwright pointer-step/transport delays.
                  for(const hairline of [false,true]){
                    p.setData({...base,curves:base.curves.map(c=>c.name==='Cell edges'?{...c,hairline}:c)});p.bounds=JSON.parse(JSON.stringify(bounds));
                    await new Promise(r=>requestAnimationFrame(()=>requestAnimationFrame(r)));
                    const times=[];
                    for(let i=0;i<3;i++){
                      await new Promise(r=>requestAnimationFrame(r));gl.finish();const start=performance.now();p.render();gl.finish();times.push(performance.now()-start);
                    }
                    results[hairline?'native_hairline':'wide_segments']={samples_ms:times,median_ms:times.slice().sort((a,b)=>a-b)[1]};
                  }
                  return results;
                }""")
                assert not any(dense_stats["calls"].values())
                assert dense_stats["objects"] < 30
                output["dense_artifact"] = {"source": dense["source"], "display": dense_stats}
                snapshot(page, "dense_saved_mesh", "#impeller-mesh-profile")
                page.evaluate("scene=>window.dash_clientside.impellerMeshViews.renderMeshPlots(scene,window.__impellerMeshPlots.scenes.meridional)", saved)
                check("30,000+ real saved cells pan and zoom without shader compilation or per-cell objects")

            # Reuse the real completed artifact in fresh browser contexts. This
            # tests actual device scale factors, not patched DPR getters.
            output["pixel_ratios"] = []
            for ratio in (1, 1.5, 2):
                if ratio != 1:
                    context.close()
                    context = browser.new_context(viewport={"width": 1720, "height": 1200}, device_scale_factor=ratio)
                    page = context.new_page(); page.set_default_timeout(60000)
                    page.on("pageerror", lambda error: output["errors"].append(str(error)))
                    startup(page)
                    page.evaluate("([h,s])=>{const d=window.dash_clientside;d.set_props('impeller-mesh-job',{data:h});d.set_props('impeller-mesh-status',{data:s});d.set_props('impeller-mesh-current',{data:true});}", [handle, status])
                    native_ready(page)
                dimensions = page.evaluate("""()=>{
                  const p=window.__impellerMeshPlots.plots.profile,r=p.host.querySelector('.impeller-three-frame').getBoundingClientRect();
                  return {ratio:devicePixelRatio,width:p.renderWidth,height:p.renderHeight,buffer:[p.canvas.width,p.canvas.height],frame:[r.width,r.height]};
                }""")
                assert dimensions["buffer"] == [int(dimensions["width"] * ratio), int(dimensions["height"] * ratio)]
                output["pixel_ratios"].append(dimensions)
            assert len({tuple(d["frame"]) for d in output["pixel_ratios"]}) == 1
            check("DPR 1, 1.5 and 2 keep logical axes aligned with exact drawing-buffer dimensions")
            page.set_viewport_size({"width": 430, "height": 932})
            page.evaluate("new Promise(r=>requestAnimationFrame(()=>requestAnimationFrame(r)))")
            assert page.evaluate("document.documentElement.scrollWidth<=innerWidth+2")
            snapshot(page, "mobile_mesh")
            snapshot(page, "mobile_controls", ".impeller-mesh-settings")
            check("mobile controls and both native mesh plots fit without horizontal overflow")
            assert not output["errors"], output["errors"]
            output["foreign_imports"] = {
                name: str(module.__file__) for name, module in sys.modules.items()
                if (name == "turbodash" or name.startswith("turbodash."))
                and getattr(module, "__file__", None)
                and not Path(module.__file__).resolve().is_relative_to(repo)
            }
            assert not output["foreign_imports"]
            context.close(); browser.close(); browser = None
    except Exception as error:
        output["failure"] = repr(error)
        raise
    finally:
        (args.output / "behavior.json").write_text(json.dumps(output, indent=2) + "\n", encoding="utf-8")
        for process in list(mesh_jobs._PROCESSES.values()):
            if process.poll() is None:
                process.terminate(); process.wait(timeout=10)
        server.shutdown(); thread.join(timeout=10)
    print(json.dumps({"passed": len(output["checks"]), "output": str(args.output)}))


if __name__ == "__main__":
    main()
