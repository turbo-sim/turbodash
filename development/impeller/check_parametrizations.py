"""Exercise the four Python wall families and independent tangent inputs."""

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
    from playwright.sync_api import sync_playwright, expect
    from werkzeug.serving import WSGIRequestHandler, make_server
    from turbodash.apps.app_impeller.app import create_app
    import yaml

    output = ROOT / "development/impeller/output/parametrizations"
    output.mkdir(parents=True, exist_ok=True)
    helpers = runpy.run_path(str(ROOT / "tests/browser_impeller_walls.py"))
    checks, errors = [], []
    failure = None

    class Quiet(WSGIRequestHandler):
        def log_request(self, *args, **kwargs):
            pass

    server = make_server(
        "127.0.0.1", 0, create_app().server, threaded=True, request_handler=Quiet
    )
    threading.Thread(target=server.serve_forever, daemon=True).start()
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

            def config():
                return page.evaluate(
                    "window.__impellerDraftState?.config || window.__impellerAccepted?.config"
                )

            def record(message):
                checks.append(message)
                print(message, flush=True)

            def field(path):
                identifier = json.dumps(
                    {"path": path, "type": "impeller-number"}, separators=(",", ":")
                )
                return page.locator(f"input[id='{identifier}']")

            def open_ancestors(node):
                node.evaluate(
                    "node=>{for(let p=node.parentElement;p;p=p.parentElement)if(p.tagName==='DETAILS')p.open=true;}"
                )

            def settle():
                helpers["wait_geometry"](page)

            def edit(path, value):
                node = field(path)
                open_ancestors(node)
                revision = helpers["revision"](page)
                node.fill(str(value))
                node.press("Enter")
                helpers["wait_revision"](page, revision)
                settle()

            labels = {
                "ellipse": "Elliptic arcs",
                "cubic_bezier": "Cubic B\u00e9zier (4 points)",
                "quintic_bezier": "Quintic B\u00e9zier (6 points)",
                "smooth_bezier": "B\u00e9zier + bow (7 points, custom)",
            }

            def choose(family):
                selector = page.locator("#impeller-meridional-family")
                open_ancestors(selector)
                selector.scroll_into_view_if_needed()
                selector.click()
                page.get_by_text(labels[family], exact=True).last.click()
                page.wait_for_function(
                    "family=>window.__impellerDraftState?.config.meridional_family===family",
                    arg=family,
                )
                settle()

            def actual_lengths():
                native = helpers["state"](page)
                result = {}
                for wall in ("hub", "shroud"):
                    coords = native["objects"][wall]["geometry"]["parameters"][
                        "control_points"
                    ]["values"]
                    points = list(zip(*coords[:2]))
                    result[wall] = {
                        "inlet": math.dist(points[0], points[1]),
                        "outlet": math.dist(points[-1], points[-2]),
                    }
                return result

            def assert_actual_lengths(expected):
                actual = actual_lengths()
                for wall in ("hub", "shroud"):
                    for end in ("inlet", "outlet"):
                        assert math.isclose(
                            actual[wall][end], 1000 * expected[wall][end], abs_tol=1e-10
                        ), (actual, expected)

            def lengths():
                c = config()
                return {
                    wall: {
                        end: c[wall][end + "_tangent_length_m"]
                        for end in ["inlet", "outlet"]
                    }
                    for wall in ["hub", "shroud"]
                }

            try:
                page.goto(f"http://127.0.0.1:{server.server_port}")
                settle()
                expect(page.locator("#impeller-meridional-family")).to_be_visible()
                assert config()["meridional_family"] == "cubic_bezier"
                record(
                    "The app starts with four-point Bezier as its default parametrization"
                )
                assert page.locator("[id$='-bow-enabled']").count() == 0
                record(
                    "The channel parametrization selector is visible and bow checkboxes are removed"
                )
                for family, count, tangents, bows in [
                    ("ellipse", 2, 0, 0),
                    ("cubic_bezier", 4, 4, 0),
                    ("quintic_bezier", 6, 4, 0),
                    ("smooth_bezier", 7, 4, 2),
                ]:
                    choose(family)
                    page.wait_for_function(
                        "count=>document.querySelectorAll('#wall-parameter-handles [data-control-point]:is([data-wall=hub],[data-wall=shroud])').length===2*count",
                        arg=count,
                    )
                    assert (
                        page.locator(
                            "#wall-parameter-handles [data-kind=tangent]:is([data-wall=hub],[data-wall=shroud])"
                        ).count()
                        == tangents
                    )
                    assert (
                        page.locator(
                            "#wall-parameter-handles [data-kind=bow]:is([data-wall=hub],[data-wall=shroud])"
                        ).count()
                        == bows
                    )
                    assert (
                        page.locator(".wall-angle-handle, .wall-angle-dot").count() == 0
                    )
                    assert (
                        page.locator(
                            "#wall-parameter-handles :is([data-wall=hub],[data-wall=shroud]) .wall-angle-glyph"
                        ).count()
                        == tangents
                    )
                    polygons = page.locator(
                        "#wall-parameter-handles .wall-control-polygon:is([data-wall=hub],[data-wall=shroud])"
                    )
                    assert polygons.count() == (0 if family == "ellipse" else 2)
                    for polygon in polygons.all():
                        assert polygon.get_attribute("stroke-dasharray") == "1 4"
                        assert len(polygon.get_attribute("points").split()) == count
                    if family == "ellipse":
                        expect(
                            page.locator("#impeller-hub-wall-controls")
                        ).to_be_hidden()
                        native = helpers["state"](page)
                        weights = native["objects"]["hub"]["geometry"]["parameters"][
                            "weights"
                        ]["values"]
                        assert abs(weights[1] - 2**-0.5) < 1e-15
                    else:
                        open_ancestors(field("hub.inlet_angle_deg"))
                        expect(field("hub.inlet_angle_deg")).to_be_visible()
                    if family != "smooth_bezier":
                        expect(page.locator("#impeller-hub-bow-controls")).to_be_hidden()
                        expect(page.locator("#impeller-shroud-bow-controls")).to_be_hidden()
                    if family == "quintic_bezier":
                        assert page.locator("#wall-parameter-handles [data-kind=derived][data-wall=hub]").count() == 2
                        assert page.locator("#wall-parameter-handles [data-kind=derived][data-wall=shroud]").count() == 2
                    if family == "smooth_bezier":
                        open_ancestors(field("hub.bow"))
                        expect(field("hub.bow")).to_be_visible()
                        assert config()["hub"]["bow"] == 0
                    page.screenshot(path=str(output / (family + ".png")))
                    record(
                        f"{labels[family]} renders the correct Python curve, controls, and point count"
                    )
                choose("cubic_bezier")
                precise = {
                    "hub.inlet_tangent_length_m": 35.59529299577094,
                    "hub.outlet_tangent_length_m": 45.4823456789012,
                    "shroud.inlet_tangent_length_m": 30.431234567891,
                    "shroud.outlet_tangent_length_m": 40.523456789123,
                }
                for path, value in precise.items():
                    edit(path, value)
                before = lengths()
                for wall in ["hub", "shroud"]:
                    for end in ["inlet", "outlet"]:
                        old = config()[wall][end + "_angle_deg"]
                        if old is None:
                            old = config()["dimensions"][end + "_flow_angle_deg"]
                        edit(wall + "." + end + "_angle_deg", old + 3)
                        assert lengths() == before, (before, lengths())
                        assert_actual_lengths(before)
                record(
                    "All four precise tangent lengths remain unchanged after sidebar angle edits"
                )
                for family in ("quintic_bezier", "smooth_bezier"):
                    choose(family)
                    for wall in ("hub", "shroud"):
                        for end in ("inlet", "outlet"):
                            edit(
                                wall + "." + end + "_angle_deg",
                                config()[wall][end + "_angle_deg"] + 3,
                            )
                            assert lengths() == before
                            assert_actual_lengths(before)
                choose("cubic_bezier")
                record(
                    "All three Bezier families preserve actual Cartesian handle distances when angles rotate"
                )
                polygon = page.locator(".wall-control-polygon[data-wall=hub]")
                old_polygon = polygon.get_attribute("points")
                dot = page.locator(
                    ".wall-parameter-handle[data-wall=hub][data-kind=tangent][data-index='1'] .wall-handle-dot"
                )
                dot.scroll_into_view_if_needed()
                b = dot.bounding_box()
                revision = helpers["revision"](page)
                page.mouse.move(b["x"] + b["width"] / 2, b["y"] + b["height"] / 2)
                page.mouse.down(button="right")
                page.mouse.move(
                    b["x"] + b["width"] / 2 + 7, b["y"] + b["height"] / 2 - 5, steps=16
                )
                assert lengths() == before
                page.wait_for_function(
                    "old=>document.querySelector('.wall-control-polygon[data-wall=hub]').getAttribute('points')!==old",
                    arg=old_polygon,
                )
                page.mouse.up(button="right")
                helpers["wait_revision"](page, revision)
                settle()
                assert lengths() == before
                assert_actual_lengths(before)
                record(
                    "Right-dragging the tangent control point preserves Cartesian distance and updates the dotted polygon"
                )
                # A real slider interaction must still edit the length after synchronization.
                slider_toggle = page.locator("#impeller-inspector-sliders")
                if slider_toggle.get_attribute("aria-pressed") != "true":
                    slider_toggle.click()
                slider_id = json.dumps(
                    {"path": "hub.inlet_tangent_length_m", "type": "impeller-slider"},
                    separators=(",", ":"),
                )
                slider = page.locator(f"[id='{slider_id}'] [role=slider]")
                slider.focus()
                revision = helpers["revision"](page)
                slider.press("ArrowRight")
                helpers["wait_revision"](page, revision)
                settle()
                assert lengths()["hub"]["inlet"] != before["hub"]["inlet"]
                record(
                    "A deliberate slider edit still changes the length after programmatic synchronization"
                )
                choose("smooth_bezier")
                edit("hub.bow", 0.0123)
                edit("shroud.bow", -0.004321)
                retained = lengths()
                for family in ["ellipse", "cubic_bezier", "quintic_bezier", "smooth_bezier"]:
                    choose(family)
                assert lengths() == retained
                assert (
                    config()["hub"]["bow"] == 0.0123
                    and config()["shroud"]["bow"] == -0.004321
                )
                record(
                    "Switching families retains independent tangent and bow settings"
                )
                choose("quintic_bezier")
                with page.expect_download() as download:
                    page.locator("#impeller-yaml-download-button").click()
                target = output / "selected_family.yaml"
                download.value.save_as(target)
                saved = yaml.safe_load(target.read_text(encoding="utf-8"))
                assert saved == config()
                assert saved["meridional_family"] == "quintic_bezier"
                record(
                    "YAML export records the selected parametrization and its precise parameters"
                )
                assert not errors, errors
            except Exception as error:
                failure = str(error)
                page.screenshot(path=str(output / "failure.png"), full_page=True)
                print("FAIL", failure, flush=True)
                raise
            finally:
                (output / "validation.json").write_text(
                    json.dumps(
                        {"checks": checks, "page_errors": errors, "failure": failure},
                        indent=2,
                    ),
                    encoding="utf-8",
                )
                browser.close()
    finally:
        server.shutdown()


if __name__ == "__main__":
    main()
