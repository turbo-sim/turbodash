"""Exercise the three metal-angle laws and their Python-backed plot handles."""

from copy import deepcopy
import json
from pathlib import Path
import runpy
import sys
import threading
import time

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))


def main():
    from flask import request
    from playwright.sync_api import expect, sync_playwright
    from werkzeug.serving import WSGIRequestHandler, make_server
    from turbodash.apps.app_impeller import model
    from turbodash.apps.app_impeller.app import create_app
    import yaml

    output = ROOT / "development/impeller/output/metal_angles"
    output.mkdir(parents=True, exist_ok=True)
    helpers = runpy.run_path(str(ROOT / "tests/browser_impeller_walls.py"))
    checks, errors = [], []
    counts = {"builds": 0, "previews": 0}
    original = model.build_impeller
    original_evaluate = model.evaluate
    settings = {"delay": 0.0, "reject_next": False}
    lock = threading.Lock()

    def build(*args, **kwargs):
        with lock:
            counts["builds"] += 1
        return original(*args, **kwargs)

    model.clear_completed_geometry_cache()
    model.build_impeller = build
    def evaluate(config, revision, **kwargs):
        if settings["reject_next"]:
            settings["reject_next"] = False
            return {"valid": False, "revision": revision, "error": "Injected full-geometry failure for recovery verification"}
        return original_evaluate(config, revision, **kwargs)
    model.evaluate = evaluate
    app = create_app()

    @app.server.before_request
    def count_previews():
        if request.path.endswith("/_impeller_angles/parameter"):
            with lock:
                counts["previews"] += 1
            if settings["delay"]:
                time.sleep(settings["delay"])

    class Quiet(WSGIRequestHandler):
        def log_request(self, *args, **kwargs):
            pass

    server = make_server("127.0.0.1", 0, app.server, threaded=True, request_handler=Quiet)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    started = time.monotonic()
    failure = None
    try:
        with sync_playwright() as pw:
            browser = pw.chromium.launch(headless=True, channel="msedge", args=["--use-angle=swiftshader", "--enable-unsafe-swiftshader"])
            page = browser.new_page(viewport={"width": 1600, "height": 1250}, accept_downloads=True)
            page.set_default_timeout(30000)
            page.on("pageerror", lambda error: errors.append(str(error)))

            def record(text):
                checks.append(text)
                print(text, flush=True)

            def config():
                return page.evaluate("window.__impellerDraftState?.config || window.__impellerAccepted?.config")

            def count():
                with lock:
                    return dict(counts)

            def settle():
                helpers["wait_geometry"](page)
                page.wait_for_selector("#metal-angle-handles .metal-angle-handle")
                page.wait_for_function("!window.__impellerMetalAngleEditing.pending")

            def node(index=1, section="hub"):
                return page.locator(f"#metal-angle-handles [data-section='{section}'][data-index='{index}'] .metal-angle-dot")

            def xy(target):
                target.scroll_into_view_if_needed()
                box = target.bounding_box()
                return box["x"] + box["width"] / 2, box["y"] + box["height"] / 2

            def plot_data():
                return page.locator(".js-plotly-plot").evaluate_all("nodes=>nodes.filter(n=>!n.closest('#impeller-angle-plot')).map(n=>JSON.stringify(n.data))")

            def drag(dx, dy, *, index=1, section="hub", button="left", alt=False, cancel=False, capture=None):
                target = node(index, section)
                x, y = xy(target)
                before, rev, old_count = deepcopy(config()), helpers["revision"](page), count()
                other = plot_data()
                fingerprint = page.evaluate("window.__impellerAccepted.fingerprint")
                paints = page.evaluate("window.__impellerMetalAngleEditing.previews")
                if alt:
                    page.keyboard.down("Alt")
                page.mouse.move(x, y)
                page.mouse.down(button=button)
                for step in range(1, 25):
                    page.mouse.move(x + dx * step / 24, y + dy * step / 24)
                page.wait_for_function("n=>window.__impellerMetalAngleEditing.previews>n", arg=paints)
                assert config() == before
                assert helpers["revision"](page) == rev
                assert count()["builds"] == old_count["builds"]
                assert plot_data() == other
                assert page.evaluate("window.__impellerAccepted.fingerprint") == fingerprint
                assert page.locator(".metal-angle-preview").count() == 2
                if capture:
                    page.locator("#impeller-angle-plot").screenshot(path=str(output / capture))
                if cancel:
                    page.keyboard.press("Escape")
                page.mouse.up(button=button)
                if alt:
                    page.keyboard.up("Alt")
                if cancel:
                    page.wait_for_timeout(300)
                    assert config() == before and helpers["revision"](page) == rev
                    assert count()["builds"] == old_count["builds"]
                    assert page.locator(".metal-angle-preview").count() == 0
                else:
                    helpers["wait_revision"](page, rev)
                    settle()
                    assert count()["builds"] == old_count["builds"] + 1, (old_count, count())
                return before, config()

            def choose(value):
                page.locator("#impeller-inspector-tab-angles").click()
                if config()["sections"][0]["camberline"].get("family", "turning") == value:
                    return
                select = page.locator("#impeller-metal-angle-family")
                select.scroll_into_view_if_needed()
                select.click()
                labels = {"turning": "Turning location and concentration", "cubic_bezier": "Cubic Bezier (4 points)", "quartic_bezier": "Free Bezier (5 points)"}
                page.get_by_text(labels[value], exact=True).last.click()
                page.wait_for_function("family=>(window.__impellerDraftState?.config.sections[0].camberline.family || 'turning')===family", arg=value)
                settle()

            try:
                page.goto(f"http://127.0.0.1:{server.server_port}/", wait_until="domcontentloaded")
                settle()
                page.locator("#impeller-inspector-tab-angles").click()
                assert page.locator("#metal-angle-handles .metal-angle-handle").count() == 6
                page.locator("#impeller-angle-plot").screenshot(path=str(output / "turning.png"))
                record("Both current turning laws expose endpoint and half-turning handles")

                before, after = drag(30, 0, capture="location_drag.png")
                a, b = before["sections"][0]["camberline"], after["sections"][0]["camberline"]
                assert a["turning_location"] != b["turning_location"]
                assert a["turning_concentration"] == b["turning_concentration"]
                location_id=json.dumps({"path":"sections.0.camberline.turning_location","type":"impeller-number"},separators=(",",":"))
                assert float(page.locator(f"input[id='{location_id}']").input_value()) == b["turning_location"]
                record("Left-drag changes half-turning location with Python previews and one rebuild on release")

                before, after = drag(0, -45, button="right", capture="concentration_drag.png")
                a, b = before["sections"][0]["camberline"], after["sections"][0]["camberline"]
                assert b["turning_concentration"] > a["turning_concentration"]
                assert a["turning_location"] == b["turning_location"]
                record("Right-drag changes concentration at fixed location without refreshing other plots during dragging")
                drag(0, -20, alt=True, cancel=True)
                record("Alt-drag supports concentration editing and Escape cancels its preview")

                settings["delay"] = 0.2
                old=deepcopy(config());rev=helpers["revision"](page)
                x,y=xy(node())
                page.mouse.move(x,y);page.mouse.down();page.mouse.move(x+35,y)
                page.wait_for_function("window.__impellerMetalAngleEditing.preview!==null")
                page.evaluate("value=>window.dash_clientside.set_props({path:'sections.0.camberline.turning_concentration',type:'impeller-number'},{value})",old["sections"][0]["camberline"]["turning_concentration"]+0.3)
                helpers["wait_revision"](page,rev)
                page.mouse.up();settle()
                page.wait_for_timeout(350)
                assert not page.evaluate("!!window.__impellerMetalAngleEditing.gesture || !!window.__impellerMetalAngleEditing.pending")
                assert config()["sections"][0]["camberline"]["turning_location"] == old["sections"][0]["camberline"]["turning_location"]
                assert config()["sections"][0]["camberline"]["turning_concentration"] == old["sections"][0]["camberline"]["turning_concentration"]+0.3
                assert float(page.locator(f"input[id='{location_id}']").input_value()) == old["sections"][0]["camberline"]["turning_location"]
                assert page.locator(".metal-angle-preview").count()==0
                record("A sidebar edit cancels a drag and ignores delayed previews without restoring stale field values")
                old=deepcopy(config());rev=helpers["revision"](page)
                x,y=xy(node());page.mouse.move(x,y);page.mouse.down();page.mouse.move(x+30,y)
                page.keyboard.press("Escape");page.mouse.up();page.wait_for_timeout(400)
                assert config()==old and helpers["revision"](page)==rev
                assert page.locator(".metal-angle-preview").count()==0
                settings["delay"] = 0
                record("Escape invalidates outstanding Python responses before they can paint")

                choose("cubic_bezier")
                assert page.locator("#metal-angle-handles .metal-angle-handle").count() == 8
                assert page.locator(".metal-angle-polygon").count() == 2
                camber = config()["sections"][0]["camberline"]
                assert camber["inlet_slope_deg"] == camber["outlet_slope_deg"] == 0
                before, after = drag(20, 0, capture="cubic_proportion.png")
                a, b = before["sections"][0]["camberline"], after["sections"][0]["camberline"]
                assert a["inlet_tangent_fraction"] != b["inlet_tangent_fraction"]
                assert a["inlet_slope_deg"] == b["inlet_slope_deg"]
                before, after = drag(0, -12, button="right", capture="cubic_slope.png")
                a, b = before["sections"][0]["camberline"], after["sections"][0]["camberline"]
                assert a["inlet_slope_deg"] != b["inlet_slope_deg"]
                assert a["inlet_tangent_fraction"] == b["inlet_tangent_fraction"]
                record("Four-point Bezier starts with zero slopes; shared-point gestures independently edit reach and slope")

                choose("quartic_bezier")
                assert page.locator("#metal-angle-handles .metal-angle-handle").count() == 10
                before, after = drag(20, 13, index=2, section="shroud", capture="quartic_point.png")
                a, b = before["sections"][-1]["camberline"], after["sections"][-1]["camberline"]
                assert a["control_2_location"] != b["control_2_location"]
                assert a["control_2_angle_deg"] != b["control_2_angle_deg"]
                assert before["sections"][0]["camberline"] == after["sections"][0]["camberline"]
                record("Five-point Bezier exposes all three free interior points and independent hub/shroud editing")

                current = deepcopy(config())
                rev = helpers["revision"](page)
                page.locator("#impeller-angle-undo").click()
                helpers["wait_revision"](page, rev)
                settle()
                assert config()["sections"][-1]["camberline"] == before["sections"][-1]["camberline"]
                rev = helpers["revision"](page)
                page.locator("#impeller-angle-redo").click()
                helpers["wait_revision"](page, rev)
                settle()
                assert config() == current
                record("Angle undo and redo restore completed free-point edits")

                target = node(2, "shroud")
                target.locator("..").focus()
                rev = helpers["revision"](page)
                page.keyboard.press("Shift+ArrowUp")
                helpers["wait_revision"](page, rev)
                settle()
                assert config()["sections"][-1]["camberline"]["control_2_angle_deg"] != current["sections"][-1]["camberline"]["control_2_angle_deg"]
                record("Keyboard arrows edit the same points, with Shift for fine steps")

                old=deepcopy(config());rev=helpers["revision"](page);settings["reject_next"]=True
                node(2,"shroud").locator("..").focus();page.keyboard.press("ArrowUp")
                helpers["wait_revision"](page,rev)
                expect(page.locator("#impeller-status")).to_contain_text("Invalid draft")
                page.wait_for_function("!window.__impellerMetalAngleEditing.pending")
                expect(page.locator("#impeller-angle-undo")).to_be_enabled()
                rev=helpers["revision"](page);page.locator("#impeller-angle-undo").click()
                helpers["wait_revision"](page,rev);settle()
                assert config()==old
                record("A rejected full-geometry update clears pending state and Undo restores the last accepted angles")

                initial_count = count()["builds"]
                for value in ["m_prime", "m", "m_normalized", "m_prime_normalized"]:
                    page.evaluate("value=>window.dash_clientside.set_props('impeller-angle-coordinate',{value})", value)
                    page.wait_for_function("value=>document.querySelector('#impeller-angle-plot .js-plotly-plot').layout.meta.coordinate_kind===value", arg=value)
                    node(2, "shroud").wait_for(state="visible")
                assert count()["builds"] == initial_count
                record("All four streamwise coordinate views retain handles without rebuilding geometry")

                with page.expect_download() as download:
                    page.locator("#impeller-yaml-download-button").click()
                target_file = output / "metal_angle.yaml"
                download.value.save_as(target_file)
                saved = yaml.safe_load(target_file.read_text(encoding="utf-8"))
                assert saved == config()
                assert saved["sections"][0]["camberline"]["family"] == "quartic_bezier"
                record("YAML saves the selected family and exact independent control coordinates")
                assert not errors, errors
                page.locator("#impeller-angle-plot").screenshot(path=str(output / "settled.png"))
                page.locator("#impeller-angle-plot").locator("..").screenshot(path=str(output / "panel.png"))
                page.screenshot(path=str(output / "desktop.png"),full_page=True)
            except Exception as error:
                failure = repr(error)
                page.screenshot(path=str(output / "failure.png"), full_page=True)
                (output / "failure_state.json").write_text(json.dumps(config(), indent=2), encoding="utf-8")
                print("FAIL", failure, errors, page.evaluate("""() => ({gesture:window.__impellerMetalAngleEditing.gesture && {mode:window.__impellerMetalAngleEditing.gesture.mode},pending:!!window.__impellerMetalAngleEditing.pending,queued:window.__impellerMetalAngleEditing.queued,fetching:window.__impellerMetalAngleEditing.fetching,status:document.querySelector('.metal-angle-status')?.textContent})"""), flush=True)
                raise
            finally:
                (output / "validation.json").write_text(json.dumps({"checks": checks, "errors": errors, "failure": failure, "counts": count(), "elapsed_s": time.monotonic() - started}, indent=2), encoding="utf-8")
                browser.close()
    finally:
        server.shutdown()
        thread.join(timeout=5)
        server.server_close()
        model.build_impeller = original
        model.evaluate = original_evaluate


if __name__ == "__main__":
    main()
