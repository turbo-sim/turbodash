"""Exercise impeller editing in a self-hosted, isolated browser.

Run ``python tests/browser_impeller_workbench.py`` from the checkout. The runner
starts its own temporary loopback server; it never restarts a running app.
``--repo`` selects a checkout, and ``--output`` selects the JSON/screenshot
folder (default: development/impeller/output/workbench_checks, ignored by Git).
Use ``--software-rendering`` for deterministic WebGL checks without a GPU.
"""

from __future__ import annotations

import argparse
from copy import deepcopy
import json
import os
from pathlib import Path
import sys
import threading

sys.dont_write_bytecode = True
os.environ["PYTHONDONTWRITEBYTECODE"] = "1"
ROOT = Path(__file__).resolve().parents[1]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo", type=Path, default=ROOT, help="Checkout to test")
    parser.add_argument("--output", type=Path, help="JSON and screenshot directory")
    parser.add_argument("--browser-channel", default="msedge" if sys.platform == "win32" else None)
    parser.add_argument("--software-rendering", action="store_true")
    args = parser.parse_args()
    repo = args.repo.resolve()
    if not (repo / "turbodash/apps/app_impeller/app.py").is_file():
        parser.error("--repo must contain the impeller app")
    args.output = (args.output or repo / "development/impeller/output/workbench_checks").resolve()
    sys.path.insert(0, str(repo))
    from playwright.sync_api import sync_playwright
    from werkzeug.serving import WSGIRequestHandler, make_server
    from turbodash.apps.app_impeller import app as app_module, model

    if not Path(app_module.__file__).resolve().is_relative_to(repo):
        raise RuntimeError("Start a fresh Python process so --repo supplies the tested app")
    args.output.mkdir(parents=True, exist_ok=True)
    output = {"repository": str(repo), "checks": [], "errors": [], "screenshots": [], "requests": []}
    config = model.default_config()
    app = app_module.create_app(deepcopy(config))
    separate_preview = "impeller-preview-evaluation.data" in app.callback_map
    output["preview_pipeline"] = "independent" if separate_preview else "combined_release"

    class QuietHandler(WSGIRequestHandler):
        def log_request(self, *args, **kwargs):
            pass

    server = make_server(
        "127.0.0.1", 0, app.server, threaded=True, request_handler=QuietHandler
    )
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    request_log = []

    def record_request(request):
        if request.method == "POST":
            body = request.post_data_json
            request_log.append({"url": request.url, "output": body.get("output")})

    def record_response(response):
        if response.request.method != "POST":
            return
        body = response.request.post_data_json
        for item in reversed(request_log):
            if "status" not in item and item["url"] == response.url and item["output"] == body.get("output"):
                item["status"] = response.status
                if response.status == 200 and item["output"] and "impeller-mesh-job.data" in item["output"]:
                    item["response"] = response.json()
                break

    try:
        with sync_playwright() as pw:
            browser = pw.chromium.launch(
                channel=args.browser_channel, headless=True,
                args=["--use-angle=swiftshader", "--enable-unsafe-swiftshader"] if args.software_rendering else [],
            )
            page = browser.new_page(viewport={"width": 1720, "height": 1200})
            page.set_default_timeout(60000)
            def wait(*wait_args, **kwargs):
                try:
                    return page.wait_for_function(*wait_args, **kwargs)
                except Exception:
                    output["failure_state"] = page.evaluate("""()=>({
                      accepted:window.__impellerAccepted,draft:window.__impellerDraftState?.revision,
                      options:window.__impellerGeometryPlots?.options,
                      profile:{base:window.__impellerProfileView?.base?.span,display:window.__impellerProfileView?.display?.span,
                        displayed:window.__impellerGeometryPlots?.plots.profiles?.data?.span,
                        desired:window.__impellerProfileView?.desired,error:window.__impellerProfileView?.error},
                      error:document.getElementById('impeller-error')?.textContent
                    })""")
                    page.screenshot(path=str(args_output / "failure.png"), full_page=True)
                    raise

            args_output = args.output
            page.on("pageerror", lambda error: output["errors"].append(str(error)))
            page.on("request", record_request)
            page.on("response", record_response)
            page.goto(f"http://127.0.0.1:{server.server_port}/")

            def ready(previous=None):
                wait(
                    """previous=>{
                      const a=window.__impellerAccepted,g=window.__impellerGeometryPlots;
                      return a && (previous==null||a.revision>previous)
                        && ['angles','thickness','profiles'].every(k=>g?.plots[k])
                        && window.__impellerMeridionalState?.plot
                        && document.getElementById('impeller-3d-frame')?.contentWindow?.impellerReport?.fingerprint===a.fingerprint;
                    }""", arg=previous,
                )
                page.evaluate("new Promise(r=>requestAnimationFrame(()=>requestAnimationFrame(r)))")

            def revision():
                return page.evaluate("window.__impellerAccepted.revision")

            def set_value(identifier, value):
                page.evaluate(
                    "([id,value])=>window.dash_clientside.set_props(id,{value})",
                    [identifier, value],
                )

            def change(identifier, value):
                before = revision()
                set_value(identifier, value)
                ready(before)

            def screenshot(name, selector):
                path = args.output / f"{name}.png"
                page.locator(selector).scroll_into_view_if_needed()
                page.locator(selector).screenshot(path=str(path))
                output["screenshots"].append(str(path))

            def get_config():
                return page.evaluate("window.__impellerAccepted.config")

            def drag(kind, path, dx, dy, button="left"):
                plot = "meridional" if kind == "meridional" else "angle" if kind == "angles" else kind
                selector = f'#impeller-{plot}-plot .impeller-three-handle[data-parameter-path~="{path}"]:not(.derived)'
                handle = page.locator(selector).first
                handle.scroll_into_view_if_needed()
                box = handle.bounding_box()
                assert box, (kind, path)
                before = revision()
                accepted = page.evaluate("window.__impellerAccepted.fingerprint")
                previews = page.evaluate(
                    "kind=>kind==='meridional'?window.__impellerMeridionalState.epoch:window.__impellerGeometryPlots?window[kind==='angles'?'__impellerMetalAngleEditing':'__impellerThicknessEditing'].previews:0",
                    kind,
                )
                start = len(request_log)
                x, y = box["x"] + box["width"] / 2, box["y"] + box["height"] / 2
                page.mouse.move(x, y)
                page.mouse.down(button=button)
                for step in range(1, 11):
                    page.mouse.move(x + dx * step / 10, y + dy * step / 10)
                    page.wait_for_timeout(25)
                if kind == "meridional":
                    wait("!!window.__impellerMeridionalState.preview")
                else:
                    wait(
                        "([kind,before])=>window[kind==='angles'?'__impellerMetalAngleEditing':'__impellerThicknessEditing'].previews>before",
                        arg=[kind, previews],
                    )
                assert revision() == before, "pointer preview published a full geometry edit"
                assert page.evaluate("document.getElementById('impeller-3d-frame').contentWindow.impellerReport.fingerprint") == accepted
                assert not any(r["output"] in ("impeller-evaluation.data", "impeller-preview-evaluation.data") for r in request_log[start:])
                assert page.evaluate("window.__impellerInspectorPath")
                page.mouse.up(button=button)
                ready(before)
                output["checks"].append(f"{kind}: {button} drag {path}; Python-only edited-plot preview, full release rebuild")

            ready()
            assert not page.locator("#impeller-engineering-grid .js-plotly-plot").count()
            assert page.locator("#impeller-engineering-grid .impeller-three-canvas").count() == 4
            assert page.evaluate("window.__impellerGeometryPlots.packets.angles.maps===window.__impellerGeometryPlots.packets.thickness.maps")
            screenshot("initial_channel_and_blade", "#impeller-engineering-grid")
            output["checks"].append("Four native views, shared coordinate maps, no geometry Plotly elements")

            # View-only state remains independent of geometry edits and choices.
            start = revision()
            set_value("impeller-profile-span", 0.45)
            set_value("impeller-profile-view", "xy")
            set_value("impeller-profile-blades", 5)
            wait("window.__impellerGeometryPlots.plots.profiles.data.span===0.45 && window.__impellerGeometryPlots.options.profileView==='xy'")
            assert revision() == start
            camera = page.evaluate("""()=>{
              const v=document.getElementById('impeller-3d-frame').contentWindow.impellerViewer;
              v.camera.position.x*=1.03;v.controls?.update();
              return {position:v.camera.position.toArray(),target:v.controls?.target.toArray()};
            }""")
            page.locator("#impeller-inspector-tab-thickness").click()
            field = page.locator('[data-parameter="sections.0.thickness.maximum_thickness_m"] input[type="number"]')
            value = float(field.input_value()) + 0.123
            request_start = len(request_log)
            field.fill(str(value)); field.press("Tab")
            ready(start)
            state = page.evaluate("""()=>{
              const g=window.__impellerGeometryPlots,v=document.getElementById('impeller-3d-frame').contentWindow.impellerViewer;
              return {span:g.plots.profiles.data.span,view:g.options.profileView,count:g.options.bladeCount,
                camera:{position:v.camera.position.toArray(),target:v.controls?.target.toArray()}};
            }""")
            assert (state["span"], state["view"], state["count"]) == (0.45, "xy", 5)
            assert state["camera"] == camera
            assert not any("_impeller_profiles/section" in r["url"] for r in request_log[request_start:])
            geometry_requests = [r for r in request_log[request_start:] if r["output"] == "impeller-evaluation.data"]
            preview_requests = [r for r in request_log[request_start:] if r["output"] == "impeller-preview-evaluation.data"]
            assert len(geometry_requests) == 1
            assert len(preview_requests) == (1 if separate_preview else 0)
            edit_requests = request_log[request_start:]
            downstream = [r for r in edit_requests if r["output"] and (
                "mesh-vtk-legend." in r["output"] or "mesh-vtk-rows." in r["output"]
                or "mesh_axis.disabled" in r["output"] or r["output"] == "mesh_layer.max"
            )]
            assert not downstream, downstream
            idle_mesh = [r for r in edit_requests if r["output"] and (
                "impeller-mesh-job.data" in r["output"]
                or "impeller-mesh-plot-result.data" in r["output"]
                or r["output"] == "impeller-mesh-inspection-result.data"
            )]
            assert len(idle_mesh) == 3 and all(
                r.get("status") == 204 or r.get("response") == {"multi": True, "response": {}}
                for r in idle_mesh
            ), idle_mesh
            output["ordinary_edit_requests"] = edit_requests
            output["checks"].append("Selected span, projection, blade count and 3D camera retained; geometry bundle avoids a second section request")
            output["checks"].append("Committed edit delivers matching 2D/3D geometry through " + (
                "independent curve and display requests" if separate_preview else "one HTTP response"
            ))
            output["checks"].append("Idle meshing publishes no changed outputs and makes no downstream rows, legend or control requests")
            screenshot("selected_span_xy", "#impeller-profile-plot")
            # Repeated geometry changes keep programs alive without retaining
            # old scene materials or silently recompiling equivalent shaders.
            page.evaluate("""()=>{
              window.__qaPrograms={counts:{},originals:[]};
              const plots={...window.__impellerGeometryPlots.plots,meridional:window.__impellerMeridionalState.plot};
              for(const [kind,plot] of Object.entries(plots)){
                const gl=plot.renderer.getContext(),counts=window.__qaPrograms.counts[kind]={createProgram:0,compileShader:0,linkProgram:0};
                for(const name of Object.keys(counts)){
                  const original=gl[name];window.__qaPrograms.originals.push({gl,name,original});
                  gl[name]=function(...args){counts[name]++;return original.apply(this,args);};
                }
              }
            }""")
            for index in range(3):
                start = revision()
                field.fill(str(value + 0.031 * (index + 1))); field.press("Tab")
                ready(start)
            output["shader_operations_for_three_edits"] = page.evaluate("""()=>{
              const state=window.__qaPrograms;
              for(const {gl,name,original} of state.originals)gl[name]=original;
              return state.counts;
            }""")
            assert all(not count for kind in output["shader_operations_for_three_edits"].values() for count in kind.values())
            output["checks"].append("Three repeated geometry edits across four plots create, compile and link zero new shader programs")

            drag("thickness", "sections.0.thickness.maximum_thickness_m", 0, -12)
            drag("thickness", "sections.0.thickness.maximum_thickness_m", 20, 0, "right")
            change("impeller-thickness-family", "denton")
            assert page.evaluate("document.getElementById('impeller-thickness-field-sections-0-thickness-shape_exponent').style.display") == "block"
            assert page.evaluate("window.__impellerGeometryPlots.plots.thickness.data.handles.length") > 0
            screenshot("denton_handles", "#impeller-thickness-plot")
            change("impeller-thickness-family", "naca")
            assert page.evaluate("document.getElementById('impeller-thickness-field-sections-0-thickness-shape_exponent').style.display") == "none"
            change("impeller-naca-trailing-edge-shape", "rounded")
            assert all(s["thickness"]["trailing_edge_shape"] == "rounded" for s in get_config()["sections"])
            change("impeller-naca-trailing-edge-shape", "cut_off")
            output["checks"].append("Denton/NACA family visibility, handles and both trailing edge finishes")

            drag("angles", "sections.0.camberline.turning_location", 15, 0)
            drag("angles", "sections.0.camberline.turning_location", 0, -12, "right")
            change("impeller-metal-angle-family", "quartic_bezier")
            control = page.evaluate("window.__impellerGeometryPlots.plots.angles.data.handles.find(h=>h.section==='hub'&&h.kind==='point').path")
            drag("angles", control, 0, -12)
            drag("angles", control, 16, 0, "right")
            screenshot("quartic_angle_handles", "#impeller-angle-plot")
            start = revision()
            for family in ("turning", "quartic_bezier", "turning"):
                set_value("impeller-metal-angle-family", family)
                page.wait_for_timeout(15)
            wait("window.__impellerAccepted.config.sections.every(s=>s.camberline.family==='turning')")
            ready()
            output["checks"].append("Turning/quartic gestures and rapid family selection retain final choice")

            before = get_config()
            tangent = page.evaluate("window.__impellerMeridionalState.plot.data.handles.find(h=>h.section==='hub'&&h.kind==='tangent').path")
            drag("meridional", tangent, 15, 0)
            drag("meridional", tangent, 0, -12, "right")
            after = get_config()
            assert before["hub"] != after["hub"]
            start = revision(); page.locator("#impeller-wall-undo").click(); ready(start)
            start = revision(); page.locator("#impeller-wall-redo").click(); ready(start)
            assert get_config()["hub"] == after["hub"]
            drag("meridional", "disk.nose_length_m", -12, 0)
            drag("meridional", "disk.nose_tip_radius_m", 0, -10)
            screenshot("meridional_nose_after_drag", "#impeller-meridional-plot")
            output["checks"].append("Meridional tangent reach/angle, nose handles, undo and redo")

            change("impeller-include-splitters", ["enabled"])
            assert get_config()["construction"]["splitters"]
            assert page.evaluate("window.__impellerGeometryPlots.packets.profiles.blade_count") == 2 * get_config()["blade_count"]
            screenshot("splitters_selected_span", "#impeller-profile-plot")
            start = revision(); page.locator("#impeller-reset").click(); ready(start)
            assert not get_config()["construction"]["splitters"]
            assert all(s["camberline"]["family"] == "turning" for s in get_config()["sections"])
            output["checks"].append("Splitters and reset preserve shared-family editing behavior")
            assert not output["errors"], output["errors"]
            foreign = {name: str(module.__file__) for name, module in sys.modules.items()
                       if name == "turbodash" or name.startswith("turbodash.")
                       if getattr(module, "__file__", None)
                       and not Path(module.__file__).resolve().is_relative_to(repo)}
            assert not foreign, foreign
            output["foreign_imports"] = foreign
            browser.close()
    except Exception as error:
        output["failure"] = repr(error)
        try:
            page.screenshot(path=str(args.output / "failure.png"), full_page=True)
            output["failure_state"] = page.evaluate("({accepted:window.__impellerAccepted?.revision,draft:window.__impellerDraftState?.revision,error:document.getElementById('impeller-error')?.textContent})")
        except Exception:
            pass
        raise
    finally:
        output["requests"] = request_log
        (args.output / "behavior.json").write_text(json.dumps(output, indent=2) + "\n", encoding="utf-8")
        server.shutdown(); thread.join(timeout=10)
    print(json.dumps({"passed": len(output["checks"]), "output": str(args.output)}))


if __name__ == "__main__":
    main()
