"""Browser audit of engineering plot layout, slider and independent drag axes."""

import json
from pathlib import Path
import sys
from playwright.sync_api import sync_playwright

ROOT = Path(__file__).resolve().parents[2]
OUTPUT = ROOT / "development/impeller/output/plot_style"


def main(url="http://127.0.0.1:8052/"):
    OUTPUT.mkdir(parents=True, exist_ok=True)
    checks, errors, evaluations = [], [], []
    with sync_playwright() as pw:
        browser = pw.chromium.launch(
            headless=True,
            channel="msedge",
            args=["--use-angle=swiftshader", "--enable-unsafe-swiftshader"],
        )
        page = browser.new_page(viewport={"width": 1600, "height": 1100})
        page.on("pageerror", lambda error: errors.append(str(error)))

        def request(req):
            if req.method == "POST" and "_dash-update-component" in req.url:
                data = req.post_data_json
                if data and data.get("output") == "impeller-evaluation.data":
                    evaluations.append(data)

        page.on("request", request)

        def accepted():
            return page.evaluate("window.__impellerAccepted")

        def settle(revision):
            page.wait_for_function(
                "(r)=>window.__impellerAccepted.revision>r", arg=revision
            )

        def drag(selector, dx, dy, button="left"):
            target = page.locator(selector).last
            target.scroll_into_view_if_needed()
            box = target.bounding_box()
            x, y = box["x"] + box["width"] / 2, box["y"] + box["height"] / 2
            old = accepted()["revision"]
            page.mouse.move(x, y)
            page.mouse.down(button=button)
            page.mouse.move(x + dx, y + dy, steps=20)
            page.wait_for_timeout(200)
            assert accepted()["revision"] == old
            page.mouse.up(button=button)
            settle(old)
            page.wait_for_function("!window.__impellerMetalAngleEditing.pending")

        page.goto(url, wait_until="networkidle")
        page.wait_for_function(
            "window.__impellerAccepted && window.__impellerMeridionalState?.plot?.data?.patches?.length>0"
        )
        page.wait_for_timeout(300)
        before = accepted()["fingerprint"]
        slider = page.locator("#impeller-profile-blades [role=slider]")
        assert slider.get_attribute("aria-valuemin") == "1"
        assert slider.get_attribute("aria-valuemax") == "20"
        baseline = len(evaluations)
        slider.focus()
        page.keyboard.press("End")
        page.wait_for_timeout(250)
        assert page.evaluate("window.__impellerGeometryPlots.options.bladeCount") == 20
        assert page.locator("#impeller-profile-blades-value").inner_text() == "20 of 20"
        assert accepted()["fingerprint"] == before and len(evaluations) == baseline
        slider.focus()
        page.keyboard.press("Home")
        page.wait_for_timeout(150)
        assert page.evaluate("window.__impellerGeometryPlots.options.bladeCount") == 1
        checks.append(
            "Blade slider spans one to the complete row without rebuilding geometry"
        )
        slider.focus()
        page.keyboard.press("End")
        revision = accepted()["revision"]
        field = page.locator('[data-parameter="blade_count"] input[type=number]')
        field.fill("4")
        field.press("Tab")
        settle(revision)
        page.wait_for_timeout(150)
        assert slider.get_attribute("aria-valuemax") == "4"
        assert slider.get_attribute("aria-valuenow") == "4"
        assert page.locator("#impeller-profile-blades-value").inner_text() == "4 of 4"
        checks.append(
            "Changing row blade count updates the slider limit and clamps its value"
        )
        assert page.locator("#impeller-profile-fit").evaluate(
            '(e)=>e.parentElement===document.getElementById("impeller-profile-view").parentElement'
        )
        assert page.locator(".impeller-three-toolbar").count() == 0
        assert page.locator("#impeller-engineering-grid p").count() == 0
        assert page.locator(".impeller-inspector-note").count() == 0
        assert page.locator(".impeller-metric small").count() == 0
        assert (
            page.locator("#impeller-engineering-grid .impeller-three-frame").count()
            == 4
        )
        assert page.locator(".gesture-mouse").count() == 0
        checks.append(
            "Compact control bars, boxed axes, no explanatory paragraphs or mouse icons"
        )
        revision = accepted()["revision"]
        page.evaluate(
            'window.dash_clientside.set_props("impeller-metal-angle-family",{value:"quartic_bezier"})'
        )
        settle(revision)
        before = accepted()["config"]["sections"][0]["camberline"]
        selector = '#impeller-angle-plot .impeller-three-handle[data-section="hub"][data-index="1"]'
        drag(selector, 12, -12)
        changed = accepted()["config"]["sections"][0]["camberline"]
        assert changed["control_1_angle_deg"] != before["control_1_angle_deg"]
        assert changed["control_1_location"] == before["control_1_location"]
        before = changed
        drag(selector, 10, 9, "right")
        changed = accepted()["config"]["sections"][0]["camberline"]
        assert changed["control_1_location"] != before["control_1_location"]
        assert changed["control_1_angle_deg"] == before["control_1_angle_deg"]
        checks.append(
            "Free angle point: left-drag changes only angle, right-drag changes only location"
        )
        page.screenshot(path=str(OUTPUT / "desktop_final.png"), full_page=True)
        page.set_viewport_size({"width": 430, "height": 930})
        page.wait_for_timeout(400)
        assert page.evaluate("document.documentElement.scrollWidth<=window.innerWidth")
        page.screenshot(path=str(OUTPUT / "mobile_final.png"), full_page=True)
        checks.append(
            "Engineering controls fit the mobile viewport without horizontal overflow"
        )
        browser.close()
    report = {"checks": checks, "errors": errors, "geometry_requests": len(evaluations)}
    (OUTPUT / "layout_validation.json").write_text(
        json.dumps(report, indent=2), encoding="utf-8"
    )
    assert not errors, errors
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "http://127.0.0.1:8052/")
