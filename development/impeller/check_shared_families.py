"""Browser acceptance of shared families and explicit advanced mixed editing."""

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
    with sync_playwright() as pw:
        browser = pw.chromium.launch(
            headless=True,
            channel="msedge",
            args=["--use-angle=swiftshader", "--enable-unsafe-swiftshader"],
        )
        page = browser.new_page(viewport={"width": 1500, "height": 1000})
        page.on("pageerror", lambda error: errors.append(str(error)))

        def request(req):
            if req.method == "POST" and "_dash-update-component" in req.url:
                data = req.post_data_json
                if data and data.get("output") == "impeller-evaluation.data":
                    evaluations.append(data)

        page.on("request", request)

        def accepted():
            return page.evaluate("window.__impellerAccepted")

        def config():
            return accepted()["config"]

        def prop(identifier, value):
            page.evaluate(
                "([id,value])=>window.dash_clientside.set_props(id,{value})",
                [identifier, value],
            )

        def settle(old):
            page.wait_for_function(
                "(old)=>window.__impellerAccepted.revision>old", arg=old
            )

        def mixed(kind):
            return page.locator(f"#impeller-{kind}-mixed-families input")

        page.goto(url, wait_until="networkidle")
        page.wait_for_function(
            "window.__impellerAccepted && window.__impellerFieldSpecs"
        )
        assert not mixed("angle").is_checked() and not mixed("thickness").is_checked()
        assert "Shared" in page.locator("#impeller-angle-family-label").inner_text()
        assert "Shared" in page.locator("#impeller-thickness-family-label").inner_text()
        checks.append("Uniform designs start with shared angle and thickness families")
        before = config()
        old = accepted()["revision"]
        prop("impeller-metal-angle-family", "quartic_bezier")
        settle(old)
        after = config()
        assert all(
            s["camberline"]["family"] == "quartic_bezier" for s in after["sections"]
        )
        assert [
            s["camberline"]["inlet_metal_angle_deg"] for s in after["sections"]
        ] == [s["camberline"]["inlet_metal_angle_deg"] for s in before["sections"]]
        old = accepted()["revision"]
        prop("impeller-thickness-family", "denton")
        settle(old)
        assert all(s["thickness"]["family"] == "denton" for s in config()["sections"])
        assert [
            s["thickness"]["maximum_thickness_m"] for s in config()["sections"]
        ] == [s["thickness"]["maximum_thickness_m"] for s in before["sections"]]
        checks.append(
            "Normal family selections apply to both sections without copying numeric inputs"
        )
        page.evaluate(
            "window.__impellerRevealParameter({panel:'angles',path:'sections.0.camberline.inlet_metal_angle_deg',section:'hub'})"
        )
        old = accepted()["revision"]
        shroud = config()["sections"][-1]["camberline"]["inlet_metal_angle_deg"]
        field = page.locator(
            '[data-parameter="sections.0.camberline.inlet_metal_angle_deg"] input[type=number]'
        )
        field.fill("-35.12345")
        field.press("Tab")
        settle(old)
        assert (
            config()["sections"][0]["camberline"]["inlet_metal_angle_deg"] == -35.12345
        )
        assert config()["sections"][-1]["camberline"]["inlet_metal_angle_deg"] == shroud
        checks.append(
            "Hub numerical edits remain independent while the family is shared"
        )
        old = accepted()["revision"]
        calls = len(evaluations)
        fingerprint = accepted()["fingerprint"]
        prop("impeller-angle-mixed-families", ["independent"])
        page.wait_for_function(
            "document.querySelector('#impeller-angle-mixed-families input').checked"
        )
        page.wait_for_timeout(200)
        assert (
            accepted()["revision"] == old
            and accepted()["fingerprint"] == fingerprint
            and len(evaluations) == calls
        )
        prop("impeller-angle-section", "shroud")
        page.wait_for_timeout(100)
        prop("impeller-metal-angle-family", "turning")
        settle(old)
        assert config()["sections"][0]["camberline"]["family"] == "quartic_bezier"
        assert config()["sections"][-1]["camberline"]["family"] == "turning"
        checks.append(
            "Advanced mixed mode enables section-specific families and enabling it alone never rebuilds"
        )
        before = config()
        old = accepted()["revision"]
        prop("impeller-angle-mixed-families", [])
        settle(old)
        assert all(s["camberline"]["family"] == "turning" for s in config()["sections"])
        for original, result in zip(before["sections"], config()["sections"]):
            assert (
                original["camberline"]["inlet_metal_angle_deg"]
                == result["camberline"]["inlet_metal_angle_deg"]
            )
        assert not mixed("angle").is_checked()
        checks.append(
            "Disabling mixed mode adopts the active family while retaining independent numbers"
        )
        loaded = config()
        loaded["sections"][0]["camberline"]["family"] = "quartic_bezier"
        loaded["sections"][-1]["camberline"]["family"] = "turning"
        loaded["sections"][0]["thickness"]["family"] = "naca"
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
        page.wait_for_timeout(150)
        assert mixed("angle").is_checked() and mixed("thickness").is_checked()
        assert (
            page.locator("#impeller-angle-family-advanced").get_attribute("open")
            is not None
        )
        assert (
            page.locator("#impeller-thickness-family-advanced").get_attribute("open")
            is not None
        )
        for original, result in zip(loaded["sections"], config()["sections"]):
            assert original["camberline"]["family"] == result["camberline"]["family"]
            assert original["thickness"]["family"] == result["thickness"]["family"]
        checks.append(
            "Loading a mixed-family file preserves the design and reveals advanced mode automatically"
        )
        page.screenshot(path=str(OUTPUT / "desktop.png"), full_page=True)
        old = accepted()["revision"]
        page.evaluate('window.dash_clientside.set_props("impeller-reset",{n_clicks:1})')
        settle(old)
        page.wait_for_timeout(150)
        assert not mixed("angle").is_checked() and not mixed("thickness").is_checked()
        checks.append("Reset returns the standard design to shared-family editing")
        page.set_viewport_size({"width": 430, "height": 930})
        page.wait_for_timeout(300)
        assert page.evaluate("document.documentElement.scrollWidth<=window.innerWidth")
        page.screenshot(path=str(OUTPUT / "mobile.png"), full_page=True)
        assert not errors, errors
        browser.close()
    report = {"checks": checks, "errors": errors, "geometry_requests": len(evaluations)}
    (OUTPUT / "validation.json").write_text(
        json.dumps(report, indent=2), encoding="utf-8"
    )
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "http://127.0.0.1:8052/")
