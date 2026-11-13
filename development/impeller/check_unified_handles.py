"""Verify length and rotation gestures on the same tangent control point."""

from copy import deepcopy
import json
import math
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

    output = ROOT / "development/impeller/output/unified_handles"
    output.mkdir(parents=True, exist_ok=True)
    helpers = runpy.run_path(str(ROOT / "tests/browser_impeller_walls.py"))
    checks, errors = [], []
    counts = {"builds": 0, "previews": 0}
    settings = {"delay": 0.0}
    lock = threading.Lock()
    original_build = model.build_impeller

    def build(*args, **kwargs):
        with lock:
            counts["builds"] += 1
        return original_build(*args, **kwargs)

    model.build_impeller = build
    app = create_app()

    @app.server.before_request
    def preview_count():
        if request.path.endswith("/_impeller_walls/parameter"):
            payload = request.get_json(silent=True) or {}
            if payload.get("preview_only"):
                with lock:
                    counts["previews"] += 1
                if settings["delay"]:
                    time.sleep(settings["delay"])

    class Quiet(WSGIRequestHandler):
        def log_request(self, *args, **kwargs):
            pass

    server = make_server(
        "127.0.0.1", 0, app.server, threaded=True, request_handler=Quiet
    )
    threading.Thread(target=server.serve_forever, daemon=True).start()
    failure = None
    try:
        with sync_playwright() as pw:
            browser = pw.chromium.launch(
                headless=True,
                channel="msedge",
                args=["--use-angle=swiftshader", "--enable-unsafe-swiftshader"],
            )
            page = browser.new_page(viewport={"width": 1600, "height": 1250})
            page.set_default_timeout(30000)
            page.on("pageerror", lambda error: errors.append(str(error)))

            def record(message):
                checks.append(message)
                print(message, flush=True)

            def config():
                return page.evaluate(
                    "window.__impellerDraftState?.config || window.__impellerAccepted?.config"
                )

            def revision():
                return helpers["revision"](page)

            def settle():
                helpers["wait_geometry"](page)

            def same_camera(before, after):
                # Native camera reloads introduce sub-picometre roundoff.
                for key, value in before.items():
                    other = after[key]
                    if isinstance(value, list):
                        assert all(
                            math.isclose(a, b, rel_tol=1e-12, abs_tol=1e-10)
                            for a, b in zip(value, other)
                        ), (key, value, other)
                    elif isinstance(value, (int, float)):
                        assert math.isclose(
                            value, other, rel_tol=1e-12, abs_tol=1e-10
                        ), (key, value, other)
                    else:
                        assert value == other, (key, value, other)

            def count():
                with lock:
                    return dict(counts)

            def client():
                return page.evaluate(
                    "JSON.parse(JSON.stringify(window.__unifiedCheck))"
                )

            def dot(index=1):
                return page.locator(
                    f"#wall-parameter-handles [data-kind=tangent][data-wall=hub][data-index='{index}'] .wall-handle-dot"
                )

            def xy(node):
                node.scroll_into_view_if_needed()
                b = node.bounding_box()
                return {"x": b["x"] + b["width"] / 2, "y": b["y"] + b["height"] / 2}

            def begin(button="left", alt=False):
                point = xy(dot())
                if alt:
                    page.keyboard.down("Alt")
                page.mouse.move(point["x"], point["y"])
                page.mouse.down(button=button)
                return point

            def rotate(
                degrees,
                button="right",
                alt=False,
                cancel=False,
                capture=None,
                check_unrelated_up=False,
            ):
                point = xy(dot())
                pivot = xy(
                    page.locator(
                        "#wall-parameter-handles [data-wall=hub][data-index='0'] .wall-handle-dot"
                    )
                )
                dx, dy = point["x"] - pivot["x"], point["y"] - pivot["y"]
                before = deepcopy(config())
                oldrev, oldcount, oldclient = revision(), count(), client()
                begin(button, alt)
                for step in range(1, 33):
                    angle = -math.radians(degrees * step / 32)
                    page.mouse.move(
                        pivot["x"] + dx * math.cos(angle) - dy * math.sin(angle),
                        pivot["y"] + dx * math.sin(angle) + dy * math.cos(angle),
                    )
                page.wait_for_function(
                    "previous=>window.__unifiedCheck.previews>previous",
                    arg=oldclient["previews"],
                )
                assert config() == before
                assert revision() == oldrev
                assert count()["builds"] == oldcount["builds"]
                if capture:
                    page.locator("#impeller-channel-panel").screenshot(
                        path=str(output / capture)
                    )
                if check_unrelated_up:
                    page.evaluate("""() => {
                      document.getElementById('wall-parameter-handles').dispatchEvent(new PointerEvent('pointerup',{
                        pointerId:window.__unifiedCheck.pointerId,button:0,buttons:2,bubbles:true,cancelable:true}));
                    }""")
                    assert client()["commits"] == oldclient["commits"]
                    assert config() == before
                if cancel:
                    page.keyboard.press("Escape")
                page.mouse.up(button=button)
                if alt:
                    page.keyboard.up("Alt")
                if cancel:
                    page.wait_for_timeout(400)
                    assert config() == before and revision() == oldrev
                    assert count()["builds"] == oldcount["builds"]
                    assert client()["commits"] == oldclient["commits"]
                else:
                    helpers["wait_revision"](page, oldrev)
                    settle()
                    after = config()
                    assert (
                        after["hub"]["inlet_tangent_length_m"]
                        == before["hub"]["inlet_tangent_length_m"]
                    )
                    assert (
                        after["hub"]["inlet_angle_deg"]
                        != before["hub"]["inlet_angle_deg"]
                    )
                    assert client()["commits"] == oldclient["commits"] + 1
                    assert count()["builds"] == oldcount["builds"] + 1
                return before

            try:
                page.goto(f"http://127.0.0.1:{server.server_port}")
                settle()
                page.evaluate("""() => {
                  window.__unifiedCheck={commits:0,previews:0,contexts:[]};
                  const original=window.dash_clientside.set_props;
                  window.dash_clientside.set_props=function(id,props){
                    if(id==='wall-commit' && props?.data?.parameter_edit) window.__unifiedCheck.commits++;
                    return original.apply(this,arguments);
                  };
                  const paint=window.__impellerPreviewFields;
                  window.__impellerPreviewFields=function(packet,...args){
                    if(packet?.config) window.__unifiedCheck.previews++;
                    return paint.call(this,packet,...args);
                  };
                  document.addEventListener('pointerdown',event=>{window.__unifiedCheck.pointerId=event.pointerId;},true);
                  document.addEventListener('contextmenu',event=>{
                    queueMicrotask(()=>window.__unifiedCheck.contexts.push({prevented:event.defaultPrevented,
                      target:event.target.closest?.('[data-kind]')?.dataset.kind || event.target.tagName}));
                  },true);
                }""")
                assert page.locator(".wall-angle-handle, .wall-angle-dot").count() == 0
                assert page.locator(".wall-angle-glyph").count() == 4
                assert page.locator(".wall-angle-glyph circle").count() == 0
                assert page.locator(".wall-angle-glyph").evaluate_all(
                    "nodes=>nodes.every(node=>node.closest('[data-kind=tangent]') && getComputedStyle(node).pointerEvents==='none' && !node.hasAttribute('tabindex'))"
                )
                assert (
                    page.locator("#wall-parameter-handles [data-control-point][data-wall=hub], #wall-parameter-handles [data-control-point][data-wall=shroud]").count()
                    == 8
                )
                assert (
                    page.locator(
                        "#wall-parameter-handles [data-kind=tangent][tabindex='0']"
                    ).count()
                    == 4
                )
                record(
                    "Each tangent has one control point and one focus target, with no separate angular points"
                )
                page.locator("#impeller-channel-panel").screenshot(
                    path=str(output / "before.png")
                )
                dot().hover()
                assert page.locator(
                    "[data-kind=tangent][data-wall=hub][data-index='1'] .wall-angle-glyph"
                ).evaluate("node=>Number(getComputedStyle(node).opacity)>0")
                page.locator("#impeller-channel-panel").screenshot(
                    path=str(output / "hover.png")
                )
                tooltip = page.locator(
                    "#wall-parameter-handles [data-kind=tangent][data-wall=hub][data-index='1'] title"
                ).text_content()
                assert "right" in tooltip.lower() and "alt" in tooltip.lower(), tooltip
                record("The shared point explains right-drag and Alt-drag rotation")

                camera = helpers["state"](page)["camera"]
                before, oldrev, oldcount, oldclient = (
                    deepcopy(config()),
                    revision(),
                    count(),
                    client(),
                )
                point = begin()
                page.mouse.move(point["x"] + 6, point["y"], steps=40)
                page.wait_for_function(
                    "previous=>window.__unifiedCheck.previews>previous",
                    arg=oldclient["previews"],
                )
                assert config() == before and revision() == oldrev
                assert count()["builds"] == oldcount["builds"]
                page.mouse.up()
                helpers["wait_revision"](page, oldrev)
                settle()
                assert (
                    config()["hub"]["inlet_tangent_length_m"]
                    != before["hub"]["inlet_tangent_length_m"]
                )
                assert (
                    config()["hub"]["inlet_angle_deg"]
                    == before["hub"]["inlet_angle_deg"]
                )
                assert client()["commits"] == oldclient["commits"] + 1
                assert count()["builds"] == oldcount["builds"] + 1
                record(
                    "Left-drag changes length only, uses Python previews, and rebuilds once on release"
                )

                rotate(8, capture="right_drag.png", check_unrelated_up=True)
                same_camera(camera, helpers["state"](page)["camera"])
                record(
                    "Right-drag rotates the same point at fixed Cartesian length without moving the camera"
                )
                tangent_menu = dot().evaluate(
                    "node=>node.dispatchEvent(new MouseEvent('contextmenu',{bubbles:true,cancelable:true,button:2}))"
                )
                outside_menu = page.locator("header").evaluate(
                    "node=>node.dispatchEvent(new MouseEvent('contextmenu',{bubbles:true,cancelable:true,button:2}))"
                )
                assert tangent_menu is False and outside_menu is True
                record(
                    "Context-menu suppression is scoped to tangent editing and leaves the rest of the page unchanged"
                )
                rotate(-5, button="left", alt=True)
                record(
                    "Alt+left-drag provides the same fixed-length rotation for trackpads"
                )
                settings["delay"] = 0.08
                rotate(4, cancel=True)
                settings["delay"] = 0
                record(
                    "Escape cancels right-drag rotation and ignores delayed Python previews"
                )

                before = deepcopy(config())
                oldrev = revision()
                group = page.locator(
                    "#wall-parameter-handles [data-kind=tangent][data-wall=hub][data-index='1']"
                )
                group.focus()
                group.press("ArrowRight")
                helpers["wait_revision"](page, oldrev)
                settle()
                assert (
                    config()["hub"]["inlet_tangent_length_m"]
                    != before["hub"]["inlet_tangent_length_m"]
                )
                assert (
                    config()["hub"]["inlet_angle_deg"]
                    == before["hub"]["inlet_angle_deg"]
                )
                before = deepcopy(config())
                oldrev = revision()
                group.focus()
                group.press("Alt+ArrowRight")
                helpers["wait_revision"](page, oldrev)
                settle()
                after = deepcopy(config())
                assert (
                    after["hub"]["inlet_tangent_length_m"]
                    == before["hub"]["inlet_tangent_length_m"]
                )
                assert (
                    after["hub"]["inlet_angle_deg"]
                    == before["hub"]["inlet_angle_deg"] + 1
                )
                oldrev = revision()
                group.focus()
                group.press("Alt+Shift+ArrowRight")
                helpers["wait_revision"](page, oldrev)
                settle()
                assert math.isclose(
                    config()["hub"]["inlet_angle_deg"],
                    after["hub"]["inlet_angle_deg"] + 0.1,
                    abs_tol=1e-12,
                )
                record(
                    "One keyboard focus supports length arrows, Alt-angle arrows, and Shift fine steps"
                )
                final = deepcopy(config())
                oldrev = revision()
                page.locator("#wall-editor-viewport").get_by_role(
                    "button", name="Undo geometry edit", exact=True
                ).click()
                helpers["wait_revision"](page, oldrev)
                settle()
                assert config() == after
                oldrev = revision()
                page.locator("#wall-editor-viewport").get_by_role(
                    "button", name="Redo geometry edit", exact=True
                ).click()
                helpers["wait_revision"](page, oldrev)
                settle()
                assert config() == final
                record("Undo and redo retain same-point angle and length edits")
                assert not errors, errors
                page.locator("#impeller-channel-panel").screenshot(
                    path=str(output / "settled.png")
                )
            except Exception as error:
                failure = str(error)
                page.screenshot(path=str(output / "failure.png"), full_page=True)
                raise
            finally:
                (output / "validation.json").write_text(
                    json.dumps(
                        {
                            "checks": checks,
                            "errors": errors,
                            "failure": failure,
                            "counts": count(),
                        },
                        indent=2,
                    ),
                    encoding="utf-8",
                )
                browser.close()
    finally:
        server.shutdown()
        model.build_impeller = original_build


if __name__ == "__main__":
    main()
