"""Browser audit for the simplified thickness and five-point angle controls."""

import json
from pathlib import Path
import sys

from playwright.sync_api import sync_playwright
import yaml

ROOT = Path(__file__).resolve().parents[2]
OUTPUT = ROOT / "development/impeller/output/two_law_controls"


def main(url="http://127.0.0.1:8056/"):
    OUTPUT.mkdir(parents=True, exist_ok=True)
    checks, errors, calls = [], [], {"geometry": 0}
    with sync_playwright() as pw:
        browser = pw.chromium.launch(
            channel="msedge",
            headless=True,
            args=["--use-angle=swiftshader", "--enable-unsafe-swiftshader"],
        )
        page = browser.new_page(viewport={"width": 1600, "height": 1100})
        page.on("pageerror", lambda error: errors.append(str(error)))

        def record(request):
            if request.method == "POST" and "_dash-update-component" in request.url:
                data = request.post_data_json
                if data and data.get("output") == "impeller-evaluation.data":
                    calls["geometry"] += 1

        page.on("request", record)

        def value(js):
            return page.evaluate(js)

        def config():
            return value("window.__impellerAccepted.config")

        def revision():
            return value("window.__impellerAccepted.revision")

        def prop(identifier, new_value):
            page.evaluate(
                "([id,value])=>window.dash_clientside.set_props(id,{value})",
                [identifier, new_value],
            )

        def settle(old=None):
            if old is not None:
                page.wait_for_function(
                    "old=>window.__impellerAccepted.revision>old",
                    arg=old,
                    timeout=45000,
                )
            page.wait_for_function(
                "window.__impellerAccepted && window.__impellerAccepted.revision===(window.__impellerDraftState?.revision ?? window.__impellerAccepted.revision) && !window.__impellerWallPending",
                timeout=45000,
            )
            page.wait_for_timeout(180)

        def change(identifier, new_value):
            old = revision()
            prop(identifier, new_value)
            settle(old)

        def check(message):
            checks.append(message)
            print(message, flush=True)

        def choose_section(kind, section):
            prop(f"impeller-{kind}-section", section)
            page.wait_for_function(
                "section=>window.__impellerSection===section", arg=section
            )
            page.wait_for_timeout(150)

        def drag(kind, index, dx, dy, button="left"):
            state = "angles" if kind == "angle" else "thickness"
            marker = page.locator(
                f'#impeller-{kind}-plot .impeller-three-handle[data-section="hub"][data-index="{index}"]'
            ).last
            marker.scroll_into_view_if_needed()
            box = marker.bounding_box()
            assert box
            old, before = revision(), calls["geometry"]
            page.mouse.move(box["x"] + box["width"] / 2, box["y"] + box["height"] / 2)
            page.mouse.down(button=button)
            page.mouse.move(
                box["x"] + box["width"] / 2 + dx,
                box["y"] + box["height"] / 2 + dy,
                steps=20,
            )
            page.wait_for_timeout(300)
            assert revision() == old
            assert calls["geometry"] == before, "Dragging rebuilt complete geometry"
            page.mouse.up(button=button)
            settle(old)
            page.wait_for_function(
                "kind=>!window[kind==='angles'?'__impellerMetalAngleEditing':'__impellerThicknessEditing'].pending",
                arg=state,
                timeout=45000,
            )
            assert calls["geometry"] == before + 1

        failure = None
        try:
            page.goto(url, wait_until="networkidle")
            page.wait_for_function(
                "window.__impellerAccepted && window.__impellerGeometryPlots?.plots.thickness && window.__impellerGeometryPlots?.plots.angles",
                timeout=45000,
            )
            settle()
            layout = page.request.get(url.rstrip("/") + "/_dash-layout").json()

            def find(component, identity):
                if isinstance(component, dict):
                    if component.get("props", {}).get("id") == identity:
                        return component["props"]
                    for child in component.values():
                        found = find(child, identity)
                        if found is not None:
                            return found
                elif isinstance(component, list):
                    for child in component:
                        found = find(child, identity)
                        if found is not None:
                            return found
                return None

            assert [
                item["value"]
                for item in find(layout, "impeller-thickness-family")["options"]
            ] == ["naca", "denton"]
            assert [
                item["value"]
                for item in find(layout, "impeller-metal-angle-family")["options"]
            ] == ["turning", "quartic_bezier"]
            assert all(
                section["thickness"]["family"] == "naca"
                for section in config()["sections"]
            )
            assert all(
                section["thickness"].get("trailing_edge_shape", "cut_off") == "cut_off"
                for section in config()["sections"]
            )
            check(
                "Exactly two thickness and two angle families are exposed; NACA cut-off is the default"
            )

            page.locator("#impeller-inspector-tab-thickness").click()
            choose_section("thickness", "hub")
            change("impeller-naca-trailing-edge-shape", "rounded")
            assert (
                config()["sections"][0]["thickness"]["trailing_edge_shape"] == "rounded"
            )
            assert (
                config()["sections"][-1]["thickness"].get(
                    "trailing_edge_shape", "cut_off"
                )
                == "rounded"
            )
            handles = value(
                "window.__impellerGeometryPlots.plots.thickness.data.handles"
            )
            trailing = next(
                item
                for item in handles
                if item["section"] == "hub" and item["kind"] == "trailing"
            )
            assert trailing["sourcePosition"][0] == 1
            before = config()["sections"][0]["thickness"]["trailing_edge_thickness_m"]
            drag("thickness", trailing["index"], 0, -12)
            assert (
                config()["sections"][0]["thickness"]["trailing_edge_thickness_m"]
                > before
            )
            page.locator("#impeller-thickness-plot").screenshot(
                path=str(OUTPUT / "rounded_thickness.png")
            )
            check(
                "NACA trailing finish is shared; the body-end thickness handle previews in Python and commits once on release"
            )

            choose_section("thickness", "shroud")
            assert (
                config()["sections"][-1]["thickness"]["trailing_edge_shape"]
                == "rounded"
            )
            choose_section("thickness", "hub")
            change("impeller-thickness-specification", "normalized")
            assert config()["sections"][0]["thickness"]["specification"] == "normalized"
            assert (
                config()["sections"][0]["thickness"]["trailing_edge_thickness_ratio"]
                > 0
            )
            change("impeller-include-splitters", ["enabled"])
            prop("impeller-profile-span", 0.53)
            page.wait_for_function(
                "window.__impellerProfileView?.display?.span===.53 && !window.__impellerProfileView.fetching",
                timeout=45000,
            )
            assert value(
                "Object.keys(window.__impellerProfileView.display.curves)"
            ) == ["section", "splitter"]
            page.wait_for_function(
                "()=>{const w=document.getElementById('impeller-3d-frame')?.contentWindow;return w?.impellerReport?.fingerprint===window.__impellerAccepted.fingerprint && !!w.impellerReport.splitter}",
                timeout=45000,
            )
            check(
                "Rounded NACA works with normalized thickness, intermediate span views and splitter blades in 3D"
            )

            with page.expect_download() as download:
                page.locator("#impeller-yaml-download-button").click()
            saved = yaml.safe_load(download.value.path().read_text())
            assert saved["construction"]["splitters"] is True
            assert saved["sections"][0]["thickness"]["trailing_edge_shape"] == "rounded"
            assert (
                saved["sections"][-1]["thickness"]["trailing_edge_shape"] == "rounded"
            )
            check("YAML saves the shared trailing-edge finish and splitter settings")

            page.locator("#impeller-inspector-tab-angles").click()
            choose_section("angle", "hub")
            change("impeller-metal-angle-family", "quartic_bezier")
            handles = value(
                "window.__impellerGeometryPlots.plots.angles.data.handles.filter(item=>item.section==='hub')"
            )
            assert len(handles) == 5
            for item in handles[1:-1]:
                assert item["gestures"]["left"]["direction"] == [0, 1]
                assert item["gestures"]["right"]["direction"] == [1, 0]
            for item, endpoint in zip((handles[0], handles[-1]), (0, 1)):
                assert item["sourcePosition"][0] == endpoint
                assert "right" not in item["gestures"]
            before = config()["sections"][0]["camberline"]
            drag("angle", 2, 0, -10)
            changed = config()["sections"][0]["camberline"]
            assert changed["control_2_angle_deg"] != before["control_2_angle_deg"]
            assert changed["control_2_location"] == before["control_2_location"]
            before = changed
            drag("angle", 2, 14, 0, button="right")
            changed = config()["sections"][0]["camberline"]
            assert changed["control_2_location"] != before["control_2_location"]
            assert changed["control_2_angle_deg"] == before["control_2_angle_deg"]
            drag("angle", 0, 18, -8)
            assert (
                value(
                    "window.__impellerGeometryPlots.plots.angles.data.handles.find(item=>item.section==='hub'&&item.index===0).sourcePosition[0]"
                )
                == 0
            )
            page.locator("#impeller-angle-plot").screenshot(
                path=str(OUTPUT / "five_point_angles.png")
            )
            check(
                "Five-point angle handles expose both directions; left/right drags are independent and endpoints stay fixed horizontally"
            )

            page.evaluate("window.scrollTo(0,0)")
            page.screenshot(path=str(OUTPUT / "desktop.png"))
            page.set_viewport_size({"width": 390, "height": 1000})
            page.wait_for_timeout(400)
            assert value("document.documentElement.scrollWidth<=window.innerWidth+1")
            page.screenshot(path=str(OUTPUT / "mobile.png"), full_page=True)
            assert not errors
            check(
                "Desktop and mobile views render without JavaScript errors or horizontal overflow"
            )
        except Exception as error:
            failure = str(error)
            page.screenshot(path=str(OUTPUT / "failure.png"), full_page=True)
            raise
        finally:
            report = dict(checks=checks, errors=errors, calls=calls, failure=failure)
            (OUTPUT / "report.json").write_text(json.dumps(report, indent=2) + "\n")
            browser.close()
            print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "http://127.0.0.1:8056/")
