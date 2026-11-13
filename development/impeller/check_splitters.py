"""Browser acceptance for optional splitter blades and Python section views."""

import json
from pathlib import Path
import sys

from playwright.sync_api import sync_playwright
import yaml

ROOT = Path(__file__).resolve().parents[2]
OUTPUT = ROOT / "development/impeller/output/splitters"


def main(url="http://127.0.0.1:8055/"):
    OUTPUT.mkdir(parents=True, exist_ok=True)
    checks, errors, requests = [], [], {"geometry": 0, "section": 0}
    with sync_playwright() as pw:
        browser = pw.chromium.launch(
            headless=True,
            channel="msedge",
            args=["--use-angle=swiftshader", "--enable-unsafe-swiftshader"],
        )
        page = browser.new_page(viewport={"width": 1600, "height": 1100})
        page.on("pageerror", lambda error: errors.append(str(error)))

        def record(request):
            if request.method != "POST":
                return
            if "/_impeller_profiles/section" in request.url:
                requests["section"] += 1
            elif "_dash-update-component" in request.url:
                payload = request.post_data_json
                if payload and payload.get("output") == "impeller-evaluation.data":
                    requests["geometry"] += 1

        page.on("request", record)

        def check(text):
            checks.append(text)
            print(text, flush=True)

        def accepted():
            return page.evaluate("window.__impellerAccepted")

        def prop(identifier, value):
            page.evaluate(
                "([id,value])=>window.dash_clientside.set_props(id,{value})",
                [identifier, value],
            )

        def settle(old=None):
            if old is not None:
                page.wait_for_function(
                    "old=>window.__impellerAccepted?.revision>old",
                    arg=old,
                    timeout=60000,
                )
            page.wait_for_function(
                "window.__impellerAccepted && window.__impellerAccepted.revision === (window.__impellerDraftState?.revision ?? window.__impellerAccepted.revision) && !window.__impellerWallPending",
                timeout=60000,
            )
            frame.wait_for_function(
                "window.impellerViewer && document.getElementById('impeller-viewer').dataset.fingerprint === window.parent.__impellerAccepted.fingerprint",
                timeout=60000,
            )

        def profile_span(span):
            prop("impeller-profile-span", span)
            page.wait_for_function(
                "span=>window.__impellerProfileView.display?.span===span && window.__impellerProfileView.display?.fingerprint===window.__impellerAccepted.fingerprint",
                arg=span,
                timeout=60000,
            )

        page.goto(url, wait_until="networkidle")
        page.wait_for_function(
            "!!window.__impellerAccepted && !!window.ImpellerGeometryPlot"
        )
        frame = page.locator("#impeller-3d-frame").element_handle().content_frame()
        settle()
        toggle = page.locator("#impeller-include-splitters input")
        assert not toggle.is_checked()
        assert page.locator("#impeller-splitter-length-controls").is_hidden()
        count = accepted()["config"]["blade_count"]
        assert (
            frame.evaluate("window.impellerViewer.bladeGroup.children.length") == count
        )
        camera = frame.evaluate("window.impellerViewer.camera.position.toArray()")
        old = accepted()["revision"]
        toggle.check()
        settle(old)
        assert accepted()["config"]["construction"]["splitters"] is True
        assert page.locator("#impeller-splitter-length-controls").is_visible()
        assert (
            frame.evaluate("window.impellerViewer.bladeGroup.children.length")
            == 2 * count
        )
        assert (
            frame.evaluate("window.impellerViewer.camera.position.toArray()") == camera
        )
        assert page.locator("#impeller-profile-blades [role=slider]").get_attribute(
            "aria-valuemax"
        ) == str(2 * count)
        check("Enabling splitters adds one per main blade and preserves the 3D camera")

        field = page.locator(
            '[data-parameter="construction.splitter_length_fraction"] input[type=number]'
        ).first
        old = accepted()["revision"]
        field.fill("0.45")
        field.press("Enter")
        settle(old)
        assert accepted()["config"]["construction"]["splitter_length_fraction"] == 0.45
        check("The splitter length input updates accepted Python geometry")

        before = requests["geometry"]
        profile_span(0.37)
        for view in ("conformal", "local_circumference", "xy", "yz", "zx"):
            prop("impeller-profile-view", view)
            page.wait_for_function(
                "view=>window.__impellerGeometryPlots.options.profileView===view",
                arg=view,
            )
            for displayed in (1, 3, 2 * count):
                prop("impeller-profile-blades", displayed)
                page.wait_for_function(
                    "count=>window.__impellerGeometryPlots.plots.profiles.data.curves.length===count",
                    arg=displayed,
                )
                if displayed == 3:
                    assert page.evaluate(
                        "window.__impellerGeometryPlots.plots.profiles.data.curves.map(c=>c.bladeFamily)"
                    ) == ["section", "splitter", "section"]
            page.locator("#impeller-profile-plot").screenshot(
                path=str(OUTPUT / f"view_{view}.png")
            )
        assert requests["geometry"] == before
        assert (
            page.locator("#impeller-profile-plot .impeller-three-legend").count() == 0
        )
        check(
            "All five projections repeat main and splitter sections without rebuilding geometry"
        )

        frame.locator("#blade-mode").select_option("single")
        assert (
            frame.evaluate(
                "window.impellerViewer.bladeGroup.children.filter(o=>o.visible).length"
            )
            == 2
        )
        assert (
            frame.evaluate(
                "window.impellerViewer.edgeGroup.children.filter(o=>o.visible).length"
            )
            == 2
        )
        frame.locator("summary", has_text="Blade sampling").click()
        frame.locator("#show-sample-grid").check()
        frame.locator("#show-sample-points").check()
        assert (
            frame.evaluate(
                "window.impellerViewer.sampleGridGroup.children.filter(o=>o.visible).length"
            )
            == 2
        )
        assert (
            frame.evaluate(
                "window.impellerViewer.samplePointGroup.children.filter(o=>o.visible).length"
            )
            == 2
        )
        frame.locator("#blade-mode").select_option("row")
        assert (
            frame.evaluate(
                "window.impellerViewer.bladeGroup.children.filter(o=>o.visible).length"
            )
            == 2 * count
        )
        check(
            "Single-pair and full-row modes include splitter edges, grids, and sample points"
        )

        with page.expect_download() as download_info:
            page.locator("#impeller-yaml-download-button").click()
        saved_path = OUTPUT / "splitter_design.yaml"
        download_info.value.save_as(saved_path)
        saved = yaml.safe_load(saved_path.read_text(encoding="utf-8"))
        assert saved["construction"]["splitters"] is True
        assert saved["construction"]["splitter_length_fraction"] == 0.45
        old = accepted()["revision"]
        toggle.uncheck()
        settle(old)
        assert page.locator("#impeller-splitter-length-controls").is_hidden()
        assert accepted()["config"]["construction"]["splitter_length_fraction"] == 0.45
        assert (
            frame.evaluate("window.impellerViewer.bladeGroup.children.length") == count
        )
        old = accepted()["revision"]
        toggle.check()
        settle(old)
        assert accepted()["config"]["construction"]["splitter_length_fraction"] == 0.45
        old = accepted()["revision"]
        page.locator("#impeller-yaml-upload input[type=file]").set_input_files(
            saved_path
        )
        settle(old)
        assert accepted()["config"]["construction"] == saved["construction"]
        check("YAML round trips and disable/re-enable preserve splitter settings")

        for family, edge in (
            ("denton", None),
            ("naca", "cut_off"),
            ("naca", "rounded"),
        ):
            if (
                accepted()["config"]["sections"][0]["thickness"].get("family", "denton")
                != family
            ):
                old = accepted()["revision"]
                prop("impeller-thickness-family", family)
                settle(old)
            if (
                edge is not None
                and accepted()["config"]["sections"][0]["thickness"].get(
                    "trailing_edge_shape", "cut_off"
                )
                != edge
            ):
                old = accepted()["revision"]
                prop("impeller-naca-trailing-edge-shape", edge)
                settle(old)
            assert frame.evaluate("!!window.impellerReport.splitter")
            assert (
                frame.evaluate("window.impellerViewer.bladeGroup.children.length")
                == 2 * count
            )
            profile_span(0.53)
            assert set(
                page.evaluate(
                    "Object.keys(window.__impellerProfileView.display.curves)"
                )
            ) == {"section", "splitter"}
        check(
            "Both thickness laws and both NACA trailing-edge options display splitters"
        )

        prop("impeller-profile-view", "conformal")
        prop("impeller-profile-blades", 3)
        frame.locator("#show-sample-grid").uncheck()
        frame.locator("#show-sample-points").uncheck()
        page.wait_for_timeout(250)
        page.locator("#impeller-3d-frame").screenshot(path=str(OUTPUT / "geometry.png"))
        page.locator(".impeller-main").evaluate("node=>node.scrollTop=0")
        page.evaluate("window.scrollTo(0,0)")
        page.screenshot(path=str(OUTPUT / "desktop.png"), full_page=False)
        page.set_viewport_size({"width": 430, "height": 960})
        page.wait_for_timeout(350)
        assert page.evaluate("document.documentElement.scrollWidth-innerWidth") <= 1
        page.screenshot(path=str(OUTPUT / "mobile.png"), full_page=True)
        assert not errors, errors
        check("Desktop and mobile views have no JavaScript errors or page overflow")
        browser.close()

    report = dict(checks=checks, errors=errors, requests=requests)
    (OUTPUT / "report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2), flush=True)


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "http://127.0.0.1:8055/")
