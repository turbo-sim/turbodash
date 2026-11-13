"""Browser acceptance of shared laws, independent values and Denton grouping."""

import json
from pathlib import Path
import sys

from playwright.sync_api import sync_playwright
import yaml

ROOT = Path(__file__).resolve().parents[2]
OUTPUT = ROOT / "development/impeller/output/shared_families"


def main(url="http://127.0.0.1:8052/"):
    OUTPUT.mkdir(parents=True, exist_ok=True)
    checks, errors, evaluations = [], [], []
    failure = None
    with sync_playwright() as pw:
        browser = pw.chromium.launch(
            headless=True,
            channel="msedge",
            args=["--use-angle=swiftshader", "--enable-unsafe-swiftshader"],
        )
        page = browser.new_page(viewport={"width": 1500, "height": 1100})
        page.on("pageerror", lambda error: errors.append(str(error)))

        def record(request):
            if request.method == "POST" and "_dash-update-component" in request.url:
                body = request.post_data_json
                if body and body.get("output") == "impeller-evaluation.data":
                    evaluations.append(body)

        page.on("request", record)

        def value(expression):
            return page.evaluate(expression)

        def accepted():
            return value("window.__impellerAccepted")

        def config():
            return accepted()["config"]

        def prop(identifier, new_value):
            page.evaluate(
                "([id,value])=>window.dash_clientside.set_props(id,{value})",
                [identifier, new_value],
            )

        def settle(old=None):
            if old is not None:
                page.wait_for_function(
                    "old=>window.__impellerAccepted?.revision>old",
                    arg=old,
                    timeout=45000,
                )
            page.wait_for_function(
                "window.__impellerAccepted && window.__impellerAccepted.revision===(window.__impellerDraftState?.revision??window.__impellerAccepted.revision)",
                timeout=45000,
            )
            page.wait_for_timeout(150)

        def change(identifier, new_value):
            old = accepted()["revision"]
            prop(identifier, new_value)
            settle(old)

        def check(text):
            checks.append(text)
            print(text, flush=True)

        try:
            page.goto(url, wait_until="networkidle")
            page.wait_for_function(
                "window.__impellerAccepted && window.__impellerGeometryPlots?.plots.thickness",
                timeout=45000,
            )
            settle()
            assert page.locator('[id$="-mixed-families"]').count() == 0
            assert page.locator('[id$="-family-advanced"]').count() == 0
            assert (
                "Overall thickness shaping"
                not in page.locator(".impeller-sidebar").inner_text()
            )
            check(
                "Different-family options and the empty overall-thickness section are absent"
            )

            before = config()
            change("impeller-metal-angle-family", "quartic_bezier")
            assert all(
                s["camberline"]["family"] == "quartic_bezier"
                for s in config()["sections"]
            )
            assert [
                s["camberline"]["inlet_metal_angle_deg"] for s in config()["sections"]
            ] == [s["camberline"]["inlet_metal_angle_deg"] for s in before["sections"]]
            prop("impeller-angle-section", "shroud")
            page.wait_for_timeout(100)
            change("impeller-metal-angle-family", "turning")
            assert all(
                s["camberline"]["family"] == "turning" for s in config()["sections"]
            )
            check(
                "Angle family selection stays shared from either section without copying numerical inputs"
            )

            page.evaluate(
                "window.__impellerRevealParameter({panel:'angles',path:'sections.0.camberline.inlet_metal_angle_deg',section:'hub'})"
            )
            shroud = config()["sections"][-1]["camberline"]["inlet_metal_angle_deg"]
            old = accepted()["revision"]
            field = page.locator(
                '[data-parameter="sections.0.camberline.inlet_metal_angle_deg"] input[type=number]'
            )
            field.fill("-35.12345")
            field.press("Tab")
            settle(old)
            assert (
                config()["sections"][0]["camberline"]["inlet_metal_angle_deg"]
                == -35.12345
            )
            assert (
                config()["sections"][-1]["camberline"]["inlet_metal_angle_deg"]
                == shroud
            )
            check("Hub and shroud numerical angle values remain independent")

            page.locator("#impeller-inspector-tab-thickness").click()
            change("impeller-thickness-family", "denton")
            assert all(
                s["thickness"]["family"] == "denton" for s in config()["sections"]
            )
            prop("impeller-thickness-section", "hub")
            page.wait_for_timeout(100)
            exponent = page.locator(
                "#impeller-thickness-field-sections-0-thickness-shape_exponent"
            )
            assert exponent.is_visible()
            assert exponent.locator("xpath=ancestor::details").count() == 0
            assert not page.locator("#impeller-naca-wedge-controls").is_visible()
            page.screenshot(path=str(OUTPUT / "denton_controls.png"), full_page=True)
            prop("impeller-thickness-section", "shroud")
            page.wait_for_timeout(100)
            assert page.locator(
                "#impeller-thickness-field-sections--1-thickness-shape_exponent"
            ).is_visible()
            change("impeller-thickness-family", "naca")
            assert all(s["thickness"]["family"] == "naca" for s in config()["sections"])
            assert not exponent.is_visible()
            check(
                "Denton exponent is a regular Denton-only field; no empty section remains for NACA"
            )

            change("impeller-naca-trailing-edge-shape", "rounded")
            assert all(
                s["thickness"]["trailing_edge_shape"] == "rounded"
                for s in config()["sections"]
            )
            change("impeller-naca-trailing-edge-shape", "cut_off")
            assert all(
                s["thickness"]["trailing_edge_shape"] == "cut_off"
                for s in config()["sections"]
            )
            check("Rounded and cut-off NACA finishes are shared across hub and shroud")

            loaded = config()
            loaded["sections"][0]["camberline"]["family"] = "turning"
            loaded["sections"][-1]["camberline"]["family"] = "quartic_bezier"
            loaded["sections"][0]["thickness"]["family"] = "naca"
            loaded["sections"][0]["thickness"]["trailing_edge_shape"] = "rounded"
            loaded["sections"][-1]["thickness"]["family"] = "denton"
            old = accepted()["revision"]
            page.locator("#impeller-yaml-upload input[type=file]").set_input_files(
                {
                    "name": "mixed.yaml",
                    "mimeType": "application/yaml",
                    "buffer": yaml.safe_dump(loaded, sort_keys=False).encode(),
                }
            )
            settle(old)
            assert all(
                s["camberline"]["family"] == "turning" for s in config()["sections"]
            )
            assert all(s["thickness"]["family"] == "naca" for s in config()["sections"])
            assert all(
                s["thickness"]["trailing_edge_shape"] == "rounded"
                for s in config()["sections"]
            )
            assert [
                s["camberline"]["inlet_metal_angle_deg"] for s in config()["sections"]
            ] == [s["camberline"]["inlet_metal_angle_deg"] for s in loaded["sections"]]
            check(
                "Loading older mixed settings selects shared hub families and preserves numerical inputs"
            )

            page.screenshot(path=str(OUTPUT / "desktop.png"), full_page=True)
            page.set_viewport_size({"width": 430, "height": 930})
            page.wait_for_timeout(300)
            assert value("document.documentElement.scrollWidth<=window.innerWidth")
            page.screenshot(path=str(OUTPUT / "mobile.png"), full_page=True)
            assert not errors, errors
            check("Desktop and mobile layouts remain bounded, with no browser errors")
        except Exception as error:
            failure = str(error)
            page.screenshot(path=str(OUTPUT / "failure.png"), full_page=True)
        finally:
            browser.close()
    report = {
        "checks": checks,
        "errors": errors,
        "geometry_requests": len(evaluations),
        "failure": failure,
    }
    (OUTPUT / "validation.json").write_text(
        json.dumps(report, indent=2), encoding="utf-8"
    )
    print(json.dumps(report, indent=2), flush=True)
    if failure is not None:
        raise AssertionError(failure)


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "http://127.0.0.1:8052/")
