"""Verify simultaneous meridional control points and polar handles in Edge."""

import argparse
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
    from playwright.sync_api import expect, sync_playwright
    from werkzeug.serving import WSGIRequestHandler, make_server
    from turbodash.apps.app_impeller.app import create_app
    from turbodash.apps.app_impeller import model
    import yaml

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output",
        type=Path,
        default=ROOT / "development/impeller/output/combined_handles",
    )
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    helpers = runpy.run_path(str(ROOT / "tests/browser_impeller_walls.py"))
    checks, errors, dimensions = [], [], {}
    started = time.monotonic()

    class QuietHandler(WSGIRequestHandler):
        def log_request(self, *args, **kwargs):
            pass

    server = make_server(
        "127.0.0.1",
        0,
        create_app(model.default_config(model.DEFAULT_CASE)).server,
        threaded=True,
        request_handler=QuietHandler,
    )
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        with sync_playwright() as playwright:
            browser = playwright.chromium.launch(
                headless=True,
                channel="msedge",
                args=["--use-angle=swiftshader", "--enable-unsafe-swiftshader"],
            )
            page = browser.new_page(
                viewport={"width": 1600, "height": 1250}, accept_downloads=True
            )
            page.set_default_timeout(30000)
            page.on(
                "pageerror",
                lambda error: (
                    errors.append(str(error)),
                    print("Browser error", error, flush=True),
                ),
            )
            try:

                def record(message):
                    checks.append(message)
                    print(message, flush=True)

                def config():
                    return page.evaluate(
                        "window.__impellerDraftState?.config || window.__impellerAccepted?.config"
                    )

                def settled():
                    helpers["wait_geometry"](page)
                    page.wait_for_selector(
                        "#wall-parameter-handles [data-wall='hub'][data-kind=radius]"
                    )
                    page.wait_for_selector(
                        "#wall-parameter-handles [data-wall='shroud'][data-kind=radius]"
                    )

                def handle(index, wall="hub"):
                    return page.locator(
                        f"#wall-parameter-handles [data-wall='{wall}'][data-index='{index}']"
                    )

                def open_ancestors(node):
                    node.evaluate(
                        "node => {for(let parent=node.parentElement;parent;parent=parent.parentElement) if(parent.tagName==='DETAILS') parent.open=true;}"
                    )

                def input_node(path):
                    identifier = json.dumps(
                        {"path": path, "type": "impeller-number"}, separators=(",", ":")
                    )
                    return page.locator(f"input[id='{identifier}']")

                def edit_input(path, value):
                    node = input_node(path)
                    open_ancestors(node)
                    node.fill(str(value))
                    node.press("Tab")

                def field_value(path):
                    return float(input_node(path).input_value())

                def dot_position(node):
                    node.scroll_into_view_if_needed()
                    box = node.bounding_box()
                    return {
                        "x": box["x"] + box["width"] / 2,
                        "y": box["y"] + box["height"] / 2,
                    }

                def drag_handle(index, wall="hub", dx=0, dy=-4, cancel=False):
                    point = dot_position(
                        handle(index, wall).locator(".wall-handle-dot")
                    )
                    target = page.evaluate(
                        "point => {const node=document.elementFromPoint(point.x,point.y)?.closest('[data-kind]');return node?{kind:node.getAttribute('data-kind'),wall:node.getAttribute('data-wall'),index:node.getAttribute('data-index')}:null;}",
                        point,
                    )
                    print("Dragging", wall, index, "target", target, flush=True)
                    assert (
                        target
                        and target["wall"] == wall
                        and target["index"] == str(index)
                    ), f"Handle {wall}/{index} covered by {target}"
                    page.mouse.move(point["x"], point["y"])
                    page.mouse.down()
                    page.mouse.move(point["x"] + dx, point["y"] + dy, steps=8)
                    page.wait_for_timeout(120)
                    if cancel:
                        page.keyboard.press("Escape")
                    page.mouse.up()

                def wait_value(wall, name, before):
                    page.wait_for_function(
                        "({wall,name,before}) => window.__impellerAccepted && window.__impellerAccepted.config[wall][name] !== before",
                        arg={"wall": wall, "name": name, "before": before},
                    )
                    settled()

                def drag_angle(wall, end, degrees, cancel=False, preview_check=None):
                    index = 1 if end == "inlet" else 5
                    point = dot_position(
                        handle(index, wall).locator(".wall-handle-dot")
                    )
                    target = page.evaluate(
                        "point => {const node=document.elementFromPoint(point.x,point.y)?.closest('[data-kind]');return node?{kind:node.getAttribute('data-kind'),wall:node.getAttribute('data-wall'),index:node.getAttribute('data-index')}:null;}",
                        point,
                    )
                    print(
                        "Rotating same point", wall, end, "target", target, flush=True
                    )
                    assert target == {
                        "kind": "tangent",
                        "wall": wall,
                        "index": str(index),
                    }, target
                    pivot = dot_position(
                        handle(0 if end == "inlet" else 6, wall).locator(
                            ".wall-handle-dot"
                        )
                    )
                    dx, dy = point["x"] - pivot["x"], point["y"] - pivot["y"]
                    page.mouse.move(point["x"], point["y"])
                    page.mouse.down(button="right")
                    for step in range(1, 9):
                        angle = -math.radians(degrees * step / 8)
                        page.mouse.move(
                            pivot["x"] + dx * math.cos(angle) - dy * math.sin(angle),
                            pivot["y"] + dx * math.sin(angle) + dy * math.cos(angle),
                        )
                    page.wait_for_timeout(120)
                    if preview_check is not None:
                        preview_check()
                    if cancel:
                        page.keyboard.press("Escape")
                    page.mouse.up(button="right")

                page.goto(f"http://127.0.0.1:{server.server_port}")
                settled()
                initial = config()
                assert (
                    page.locator('select[aria-label="Figure object"]:visible').count()
                    == 0
                )
                assert (
                    page.locator(
                        "#wall-parameter-handles [data-control-point]:is([data-wall=hub],[data-wall=shroud])"
                    ).count()
                    == 14
                )
                assert (
                    page.locator(
                        "#wall-parameter-handles :is([data-wall=hub],[data-wall=shroud]) .wall-angle-glyph"
                    ).count()
                    == 4
                )
                assert page.locator(".wall-angle-handle, .wall-angle-dot").count() == 0
                for wall in ("hub", "shroud"):
                    for index in (2, 3, 4):
                        point = page.locator(
                            f"#wall-parameter-handles [data-wall='{wall}'][data-control-point='{index}']"
                        )
                        assert point.is_visible()
                        assert point.locator(".wall-handle-arrows").count() == 0
                        assert point.get_attribute("role") != "slider"
                    for index in (0, 1, 5, 6):
                        assert handle(index, wall).is_visible()
                record(
                    "Both walls expose all fourteen points, with derived points unarrowed and both sets of primary handles editable"
                )

                assert (
                    page.locator(".impeller-sidebar #impeller-disk-settings").count()
                    == 1
                )
                assert (
                    page.locator(
                        "#impeller-channel-panel #impeller-disk-settings"
                    ).count()
                    == 0
                )
                assert page.locator(".impeller-sidebar #wall-clear").count() == 1
                assert page.locator("#impeller-channel-panel #wall-clear").count() == 0
                for path in (
                    "disk.nose_length_m",
                    "disk.back_thickness_m",
                    "disk.bore_radius_m",
                ):
                    assert input_node(path).count() == 1
                    assert (
                        input_node(path)
                        .locator(
                            "xpath=ancestor::*[contains(@class,'impeller-sidebar')]"
                        )
                        .count()
                        == 1
                    )
                record(
                    "Nose, disk and refinement controls are present once in the sidebar and the plot footer is removed"
                )

                before_derived = deepcopy(config())
                derived = page.locator(
                    "#wall-parameter-handles [data-wall='hub'][data-control-point='3'] circle"
                ).first
                point = dot_position(derived)
                page.mouse.move(point["x"], point["y"])
                page.mouse.down()
                page.mouse.move(point["x"] + 5, point["y"] - 3, steps=5)
                page.mouse.up()
                page.wait_for_timeout(150)
                assert config() == before_derived
                record("Dragging a derived control point cannot change its coordinates")

                camera = helpers["state"](page)["camera"]
                for wall in ("hub", "shroud"):
                    before = config()["dimensions"][f"inlet_{wall}_radius"]
                    drag_handle(0, wall, dy=-3)
                    page.wait_for_function(
                        "({wall,before}) => window.__impellerAccepted && window.__impellerAccepted.config.dimensions['inlet_'+wall+'_radius'] !== before",
                        arg={"wall": wall, "before": before},
                    )
                    settled()
                    assert (
                        abs(
                            field_value(f"dimensions.inlet_{wall}_radius")
                            - 1000 * config()["dimensions"][f"inlet_{wall}_radius"]
                        )
                        < 1e-9
                    )
                record(
                    "Hub and shroud radius handles update their inputs without a wall selector"
                )

                for wall in ("hub", "shroud"):
                    for index, end, dx, dy in ((1, "inlet", 3, 0), (5, "outlet", 0, 3)):
                        print("Reach stage", wall, end, flush=True)
                        before = config()[wall][f"{end}_tangent_length_m"]
                        angle = config()[wall][f"{end}_angle_deg"]
                        drag_handle(index, wall, dx=dx, dy=dy)
                        wait_value(wall, f"{end}_tangent_length_m", before)
                        assert config()[wall][f"{end}_angle_deg"] == angle
                record(
                    "All four linear tangent handles adjust Cartesian length independently of angle"
                )

                inherited = deepcopy(config())
                for wall in ("hub", "shroud"):
                    for end in ("inlet", "outlet"):
                        inherited[wall][f"{end}_angle_deg"] = None
                revision = helpers["revision"](page)
                page.locator("#impeller-yaml-upload input[type=file]").set_input_files(
                    {
                        "name": "inherited_angles.yaml",
                        "mimeType": "application/yaml",
                        "buffer": yaml.safe_dump(inherited).encode(),
                    }
                )
                helpers["wait_revision"](page, revision)
                settled()
                assert all(
                    config()[wall][f"{end}_angle_deg"] is None
                    for wall in ("hub", "shroud")
                    for end in ("inlet", "outlet")
                )
                record(
                    "Station angle inheritance remains intact before graphical overrides"
                )

                for wall in ("hub", "shroud"):
                    for end in ("inlet", "outlet"):
                        before = config()[wall][f"{end}_angle_deg"]
                        length = config()[wall][f"{end}_tangent_length_m"]
                        drag_angle(wall, end, 4 if end == "inlet" else -4)
                        wait_value(wall, f"{end}_angle_deg", before)
                        assert (
                            abs(config()[wall][f"{end}_tangent_length_m"] - length)
                            < 1e-12
                        )
                        assert (
                            abs(
                                field_value(f"{wall}.{end}_angle_deg")
                                - config()[wall][f"{end}_angle_deg"]
                            )
                            < 1e-9
                        )
                record(
                    "Right-dragging all four tangent control points rotates them while retaining Cartesian lengths"
                )

                before_angle_cancel = deepcopy(config())
                drag_angle("hub", "inlet", 3, cancel=True)
                page.wait_for_timeout(150)
                assert config() == before_angle_cancel
                assert not page.evaluate("window.__impellerWallPending")
                record("Escape cancels angular edits without changing the tangent")

                before_extended_angle = deepcopy(config())
                before_extended_revision = helpers["revision"](page)

                def check_extended_angle_preview():
                    assert field_value("hub.inlet_angle_deg") < -90
                    assert (
                        page.locator(
                            "#wall-parameter-handles polyline:is([data-wall=hub],[data-wall=shroud])"
                        ).count()
                        >= 2
                    )
                    assert config() == before_extended_angle
                    assert helpers["revision"](page) == before_extended_revision

                drag_angle(
                    "hub",
                    "inlet",
                    -150,
                    cancel=True,
                    preview_check=check_extended_angle_preview,
                )
                page.wait_for_timeout(150)
                assert config() == before_extended_angle
                assert helpers["revision"](page) == before_extended_revision
                assert not page.evaluate("window.__impellerWallRejected")
                assert (
                    abs(
                        field_value("hub.inlet_angle_deg")
                        - before_extended_angle["hub"]["inlet_angle_deg"]
                    )
                    < 1e-9
                )
                record(
                    "Finite angles outside the old range preview without feasibility rejection and cancel cleanly"
                )

                for key in ("position", "target", "up"):
                    assert all(
                        abs(a - b) < 1e-9
                        for a, b in zip(
                            camera[key], helpers["state"](page)["camera"][key]
                        )
                    )
                record("Cross-wall geometry edits preserve the camera")

                assert (
                    config().get("meridional_family", "smooth_bezier")
                    == "smooth_bezier"
                )
                assert (
                    "Smooth" in page.locator("#impeller-meridional-family").inner_text()
                )
                assert page.locator(".impeller-bow-toggle").count() == 0
                for wall in ("hub", "shroud"):
                    open_ancestors(input_node(f"{wall}.bow"))
                    assert input_node(f"{wall}.bow").is_visible()
                    assert page.locator(
                        f"#wall-parameter-handles [data-wall='{wall}'][data-kind=bow]"
                    ).is_visible()
                before = config()["shroud"]["bow"]
                drag_handle(3, "shroud", dx=-2, dy=-1)
                wait_value("shroud", "bow", before)
                assert config()["hub"]["bow"] == 0
                record(
                    "Smooth-family bow inputs and handles are always available for both walls without checkboxes"
                )

                before_nose = config()["disk"]["nose_length_m"]
                drag_handle(0, "nose", dx=-3, dy=0)
                page.wait_for_function(
                    "before => window.__impellerAccepted && window.__impellerAccepted.config.disk.nose_length_m !== before",
                    arg=before_nose,
                )
                settled()
                assert (
                    abs(
                        field_value("disk.nose_length_m")
                        - 1000 * config()["disk"]["nose_length_m"]
                    )
                    < 1e-9
                )
                record(
                    "The nose tip handle adjusts the existing nose-length input and accepted disk geometry"
                )

                changed_nose = config()["disk"]["nose_length_m"]
                page.get_by_role(
                    "button", name="Undo geometry edit", exact=True
                ).click()
                page.wait_for_function(
                    "before => window.__impellerAccepted && window.__impellerAccepted.config.disk.nose_length_m === before",
                    arg=before_nose,
                )
                settled()
                page.get_by_role(
                    "button", name="Redo geometry edit", exact=True
                ).click()
                page.wait_for_function(
                    "value => window.__impellerAccepted && window.__impellerAccepted.config.disk.nose_length_m === value",
                    arg=changed_nose,
                )
                settled()
                record("Undo and redo include nose and cross-wall engineering edits")

                before = deepcopy(config())
                drag_handle(0, "shroud", dy=-3, cancel=True)
                page.wait_for_timeout(150)
                assert config() == before
                assert not page.evaluate("window.__impellerWallPending")
                record("Escape cancels a gesture without publishing geometry")

                page.mouse.move(20, 20)
                page.locator("#impeller-channel-panel").screenshot(
                    path=str(args.output / "combined_handles.png")
                )
                page.screenshot(
                    path=str(args.output / "combined_handles_desktop.png"),
                    full_page=True,
                )
                dimensions["desktop_plot"] = page.locator(
                    "#wall-editor-viewport .nrb-canvas:visible"
                ).bounding_box()
                page.set_viewport_size({"width": 430, "height": 932})
                page.wait_for_timeout(500)
                page.locator("#impeller-channel-panel").scroll_into_view_if_needed()
                dimensions["mobile_plot"] = page.locator(
                    "#wall-editor-viewport .nrb-canvas:visible"
                ).bounding_box()
                assert page.evaluate(
                    "document.documentElement.scrollWidth <= window.innerWidth+1"
                )
                assert dimensions["mobile_plot"]["height"] >= 280
                page.screenshot(
                    path=str(args.output / "combined_handles_mobile.png"),
                    full_page=True,
                )
                record(
                    "The combined plot remains readable on desktop and mobile without horizontal overflow"
                )
                assert not errors, errors
            except Exception:
                page.screenshot(path=str(args.output / "failure.png"), full_page=True)
                (args.output / "failure_state.json").write_text(
                    json.dumps(config(), indent=2), encoding="utf-8"
                )
                print(
                    "Failure state",
                    page.locator("#impeller-status").inner_text(),
                    page.locator("#impeller-error").inner_text(),
                    errors,
                    flush=True,
                )
                raise
            finally:
                browser.close()
    finally:
        server.shutdown()
        thread.join(timeout=5)
        server.server_close()
        report = {
            "checks": checks,
            "page_errors": errors,
            "dimensions": dimensions,
            "elapsed_s": time.monotonic() - started,
        }
        (args.output / "validation.json").write_text(
            json.dumps(report, indent=2), encoding="utf-8"
        )
        print(json.dumps(report, indent=2), flush=True)


if __name__ == "__main__":
    main()
