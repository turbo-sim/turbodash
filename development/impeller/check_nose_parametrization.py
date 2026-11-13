"""Verify physical nose controls, Python-only previews and saved state in Edge."""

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
    from turbodash.apps.app_impeller import model, wall_handles
    from turbodash.apps.app_impeller.app import create_app
    import yaml

    output = ROOT / "development/impeller/output/nose_parametrization"
    output.mkdir(parents=True, exist_ok=True)
    helpers = runpy.run_path(str(ROOT / "tests/browser_impeller_walls.py"))
    checks, errors = [], []
    counts = {"builds": 0, "previews": 0}
    lock = threading.Lock()
    started = time.monotonic()
    original_build = model.build_impeller

    def build(*args, **kwargs):
        with lock:
            counts["builds"] += 1
        return original_build(*args, **kwargs)

    model.clear_completed_geometry_cache()
    model.build_impeller = build
    app = create_app()

    @app.server.before_request
    def preview_count():
        if request.path.endswith("/_impeller_walls/parameter"):
            if (request.get_json(silent=True) or {}).get("preview_only"):
                with lock:
                    counts["previews"] += 1

    class Quiet(WSGIRequestHandler):
        def log_request(self, *args, **kwargs):
            pass

    server = make_server(
        "127.0.0.1", 0, app.server, threaded=True, request_handler=Quiet
    )
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    failure = None
    try:
        with sync_playwright() as pw:
            browser = pw.chromium.launch(
                headless=True,
                channel="msedge",
                args=["--use-angle=swiftshader", "--enable-unsafe-swiftshader"],
            )
            page = browser.new_page(
                viewport={"width": 1600, "height": 1250}, accept_downloads=True
            )
            page.set_default_timeout(30000)
            page.on("pageerror", lambda error: errors.append(str(error)))

            def record(message):
                checks.append(message)
                print(message, flush=True)

            def config():
                return page.evaluate(
                    "window.__impellerDraftState?.config || window.__impellerAccepted?.config"
                )

            def count():
                with lock:
                    return dict(counts)

            def client():
                return page.evaluate("window.__noseCheck")

            def revision():
                return helpers["revision"](page)

            def settle():
                helpers["wait_geometry"](page)
                page.wait_for_selector(
                    "#wall-parameter-handles [data-wall='nose'][data-index='0']"
                )

            def input_node(path):
                identifier = json.dumps(
                    {"path": path, "type": "impeller-number"}, separators=(",", ":")
                )
                return page.locator(f"input[id='{identifier}']")

            def field_value(path):
                return float(input_node(path).input_value())

            def handle(index):
                return page.locator(
                    f"#wall-parameter-handles [data-wall='nose'][data-index='{index}']"
                )

            def xy(node):
                node.scroll_into_view_if_needed()
                box = node.bounding_box()
                return {
                    "x": box["x"] + box["width"] / 2,
                    "y": box["y"] + box["height"] / 2,
                }

            def plots():
                return page.locator(".js-plotly-plot").evaluate_all(
                    "nodes=>nodes.filter(node=>!node.closest('#impeller-channel-panel')).map(node=>JSON.stringify(node.data))"
                )

            def check_controls(active=True):
                assert handle(0).is_visible()
                if active:
                    assert handle(1).is_visible()
                    assert (
                        page.locator(
                            "#wall-parameter-handles [data-wall=nose][data-control-point]"
                        ).count()
                        == 6
                    )
                    assert (
                        page.locator(
                            "#wall-parameter-handles [data-wall=nose][data-index][role=slider]"
                        ).count()
                        == 2
                    )
                    polygon = page.locator(".wall-control-polygon[data-wall=nose]")
                    assert polygon.is_visible()
                    assert polygon.get_attribute("stroke-dasharray") == "1 4"
                    for index in range(2, 6):
                        point = page.locator(
                            f"#wall-parameter-handles [data-wall=nose][data-control-point='{index}']"
                        )
                        assert point.is_visible()
                        assert point.locator(".wall-handle-arrows").count() == 0
                        assert point.get_attribute("role") != "slider"
                    expect(input_node("disk.nose_tip_radius_m")).to_be_enabled()
                else:
                    assert handle(1).count() == 0
                    assert (
                        page.locator(
                            "#wall-parameter-handles [data-wall=nose][data-control-point]"
                        ).count()
                        == 0
                    )
                    assert (
                        page.locator(".wall-control-polygon[data-wall=nose]").count()
                        == 0
                    )
                    expect(input_node("disk.nose_tip_radius_m")).to_be_disabled()

            def drag(index, dx=0, dy=0, capture=None):
                before = deepcopy(config())
                before_values = {
                    key: field_value("disk." + key) / 1000
                    for key in ("nose_length_m", "nose_tip_radius_m")
                }
                oldrev, oldcount, oldclient = revision(), count(), client()
                oldfingerprint, oldplots = helpers["fingerprint"](page), plots()
                path = "disk.nose_length_m" if index == 0 else "disk.nose_tip_radius_m"
                point = xy(handle(index).locator(".wall-handle-dot"))
                target = page.evaluate(
                    "point=>{const node=document.elementFromPoint(point.x,point.y)?.closest('[data-index]');return node?{wall:node.dataset.wall,index:node.dataset.index}:null}",
                    point,
                )
                assert target == {"wall": "nose", "index": str(index)}, target
                page.mouse.move(point["x"], point["y"])
                page.mouse.down()
                page.mouse.move(point["x"] + dx, point["y"] + dy, steps=40)
                page.wait_for_function(
                    "previous=>window.__noseCheck.previews>previous",
                    arg=oldclient["previews"],
                )
                page.wait_for_function(
                    "({path,before})=>window.__noseCheck.lastPacket?.control_values?.[path]!==before",
                    arg={
                        "path": path,
                        "before": 1000 * before["disk"][path.split(".")[1]],
                    },
                )
                assert config() == before and revision() == oldrev
                assert count()["builds"] == oldcount["builds"]
                assert helpers["fingerprint"](page) == oldfingerprint
                assert plots() == oldplots
                assert not math.isclose(
                    field_value(path),
                    1000 * before["disk"][path.split(".")[1]],
                    abs_tol=1e-9,
                )
                if capture:
                    page.locator("#impeller-channel-panel").screenshot(
                        path=str(output / capture)
                    )
                page.mouse.up()
                helpers["wait_revision"](page, oldrev)
                settle()
                assert count()["builds"] == oldcount["builds"] + 1, (oldcount, count())
                assert client()["commits"] == oldclient["commits"] + 1
                after = config()
                for other in ("nose_length_m", "nose_tip_radius_m"):
                    if "disk." + other != path:
                        assert after["disk"][other] == before["disk"].get(
                            other, before_values[other]
                        )
                assert math.isclose(
                    field_value(path),
                    1000 * after["disk"][path.split(".")[1]],
                    abs_tol=1e-9,
                )
                return before, after

            try:
                page.goto(f"http://127.0.0.1:{server.server_port}")
                settle()
                page.evaluate("""() => {
                  window.__noseCheck={commits:0,previews:0,lastPacket:null};
                  const original=window.dash_clientside.set_props;
                  window.dash_clientside.set_props=function(id,props){
                    if(id==='wall-commit' && props?.data?.parameter_edit) window.__noseCheck.commits++;
                    return original.apply(this,arguments);
                  };
                  const paint=window.__impellerPreviewFields;
                  window.__impellerPreviewFields=function(packet,...args){
                    if(packet?.config) {window.__noseCheck.previews++;window.__noseCheck.lastPacket=packet;}
                    return paint.call(this,packet,...args);
                  };
                }""")
                check_controls()
                assert config()["disk"]["nose_length_m"] == 0.09
                assert config()["disk"]["nose_tip_radius_m"] == 0.28
                assert field_value("disk.nose_tip_radius_m") == 1000 * page.evaluate(
                    "window.__impellerNoseTipRadius"
                )
                nose_group = page.locator(".impeller-sidebar #impeller-nose-settings")
                assert (
                    nose_group.count() == 1
                    and nose_group.get_attribute("open") is not None
                )
                for path in ("disk.nose_length_m", "disk.nose_tip_radius_m"):
                    node = input_node(path)
                    assert node.count() == 1 and node.is_visible()
                    assert (
                        node.locator(
                            "xpath=ancestor::*[@id='impeller-nose-settings']"
                        ).count()
                        == 1
                    )
                groups = page.locator(
                    ".impeller-sidebar details > summary"
                ).all_text_contents()
                assert (
                    groups.index("Hub wall")
                    < groups.index("Shroud wall")
                    < groups.index("Hub nose")
                    < groups.index("Blade footprint")
                )
                assert (
                    page.locator(
                        "#impeller-channel-panel #impeller-nose-settings"
                    ).count()
                    == 0
                )
                record(
                    "The 90 mm length / 280 mm tip-radius default has two editable handles, six actual coefficients and a dotted polygon beside the Hub nose controls"
                )
                page.locator("#impeller-channel-panel").screenshot(
                    path=str(output / "before.png")
                )

                drag(0, dx=-9, capture="length_drag.png")
                record(
                    "Continuous length drag updates only the meridional preview and sidebar; blade/disk rebuild exactly once on release at fixed tip radius"
                )
                drag(1, dy=5, capture="radius_drag.png")
                record(
                    "The actual first coefficient edits physical tip radius independently of length; Python previews avoid full builds until release"
                )

                accepted = model.validate_config(config())
                scene = wall_handles.nose_scene(accepted.config, accepted._app_disk)
                hub_radius_mm = scene["nose_handle"]["hub_start"][1]
                radial_mm = scene["nose_handles"][1]["position"][1]
                tip_point = xy(handle(0).locator(".wall-handle-dot"))
                radial_point = xy(handle(1).locator(".wall-handle-dot"))
                pixels_per_mm = (tip_point["y"] - radial_point["y"]) / radial_mm
                target_mm = 1.5 * hub_radius_mm
                drag(1, dy=-(target_mm - radial_mm) * pixels_per_mm, capture="radius_beyond_hub.png")
                accepted = model.validate_config(config())
                high_scene = wall_handles.nose_scene(accepted.config, accepted._app_disk)
                assert high_scene["nose_handles"][1]["position"][1] > hub_radius_mm
                assert math.isclose(
                    high_scene["nose_handles"][1]["position"][1], target_mm, abs_tol=1 / pixels_per_mm
                )
                assert config()["disk"]["nose_tip_radius_m"] > 0.4
                assert field_value("disk.nose_tip_radius_m") > 400
                record(
                    "The vertical handle crosses the former half-radius limit and the hub radius continuously; overshooting nose shapes commit and rebuild once without a red rejection"
                )

                before = deepcopy(config())
                oldrev = revision()
                handle(1).focus()
                handle(1).press("ArrowUp")
                helpers["wait_revision"](page, oldrev)
                settle()
                final = deepcopy(config())
                assert math.isclose(
                    final["disk"]["nose_tip_radius_m"],
                    before["disk"]["nose_tip_radius_m"] + 0.00025,
                    rel_tol=0,
                    abs_tol=1e-14,
                )
                assert final["disk"]["nose_length_m"] == before["disk"]["nose_length_m"]
                record(
                    "A radius handle arrow key applies an exact +0.25 mm physical radius step"
                )

                oldrev = revision()
                page.get_by_role(
                    "button", name="Undo geometry edit", exact=True
                ).click()
                helpers["wait_revision"](page, oldrev)
                settle()
                assert config() == before
                oldrev = revision()
                page.get_by_role(
                    "button", name="Redo geometry edit", exact=True
                ).click()
                helpers["wait_revision"](page, oldrev)
                settle()
                assert config() == final
                saved = helpers["download"](page, output / "nose_saved.yaml")
                assert (
                    saved["disk"]["nose_tip_radius_m"]
                    == final["disk"]["nose_tip_radius_m"]
                )
                assert saved["disk"]["nose_length_m"] == final["disk"]["nose_length_m"]
                record(
                    "Undo, redo and downloaded YAML retain the exact independent length and radius"
                )

                legacy = deepcopy(final)
                legacy["disk"].pop("nose_tip_radius_m")
                oldrev = revision()
                page.locator("#impeller-yaml-upload input[type=file]").set_input_files(
                    {
                        "name": "legacy_nose.yaml",
                        "mimeType": "application/yaml",
                        "buffer": yaml.safe_dump(legacy).encode(),
                    }
                )
                helpers["wait_revision"](page, oldrev)
                settle()
                assert "nose_tip_radius_m" not in config()["disk"]
                radius = page.evaluate("window.__impellerNoseTipRadius")
                assert field_value("disk.nose_tip_radius_m") == 1000 * radius
                oldrev = revision()
                input_node("disk.nose_length_m").fill("42.5")
                input_node("disk.nose_length_m").press("Tab")
                helpers["wait_revision"](page, oldrev)
                settle()
                final = deepcopy(config())
                assert final["disk"]["nose_tip_radius_m"] == radius
                assert final["disk"]["nose_length_m"] == 0.0425
                record(
                    "Loading a legacy file preserves omission; its exact displayed radius becomes explicit and stays fixed on a sidebar length edit"
                )

                oldrev = revision()
                input_node("disk.nose_length_m").fill("0")
                input_node("disk.nose_length_m").press("Tab")
                helpers["wait_revision"](page, oldrev)
                settle()
                assert config()["disk"]["nose_length_m"] == 0
                assert (
                    config()["disk"]["nose_tip_radius_m"]
                    == final["disk"]["nose_tip_radius_m"]
                )
                check_controls(active=False)
                record(
                    "Zero length gives a flat front, hides the radius handle and derived coefficients, and disables the radius field"
                )
                drag(0, dx=-12, capture="reactivating.png")
                check_controls()
                assert (
                    config()["disk"]["nose_tip_radius_m"]
                    == final["disk"]["nose_tip_radius_m"]
                )
                record(
                    "Dragging the remaining length tip reactivates both handles and all six coefficients at the saved radius"
                )
                assert not errors, errors
                page.mouse.move(20, 20)
                page.locator("#impeller-channel-panel").screenshot(
                    path=str(output / "settled.png")
                )
                page.screenshot(path=str(output / "desktop.png"), full_page=True)
            except Exception as error:
                failure = repr(error)
                page.screenshot(path=str(output / "failure.png"), full_page=True)
                (output / "failure_state.json").write_text(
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
                (output / "validation.json").write_text(
                    json.dumps(
                        {
                            "checks": checks,
                            "errors": errors,
                            "failure": failure,
                            "counts": count(),
                            "elapsed_s": time.monotonic() - started,
                        },
                        indent=2,
                    ),
                    encoding="utf-8",
                )
                browser.close()
    finally:
        server.shutdown()
        thread.join(timeout=5)
        server.server_close()
        model.build_impeller = original_build


if __name__ == "__main__":
    main()
