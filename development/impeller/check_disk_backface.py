"""Browser acceptance of physical disk-backface controls and local previews."""

import json
from pathlib import Path
import sys

import yaml
from playwright.sync_api import sync_playwright

ROOT = Path(__file__).resolve().parents[2]
OUTPUT = ROOT / "development/impeller/output/disk_backface"
FIELDS = ("back_thickness_m", "backface_center_depth_m", "backface_transition_radius_m")


def main(url="http://127.0.0.1:8052/"):
    OUTPUT.mkdir(parents=True, exist_ok=True)
    checks, errors = [], []
    calls = {"geometry": 0, "backface_preview": 0}
    with sync_playwright() as pw:
        browser = pw.chromium.launch(
            headless=True,
            channel="msedge",
            args=["--use-angle=swiftshader", "--enable-unsafe-swiftshader"],
        )
        page = browser.new_page(
            viewport={"width": 1600, "height": 1100}, accept_downloads=True
        )
        page.on("pageerror", lambda error: errors.append(str(error)))

        def record(request):
            if request.method != "POST":
                return
            body = request.post_data_json
            if (
                "_dash-update-component" in request.url
                and body
                and body.get("output") == "impeller-evaluation.data"
            ):
                calls["geometry"] += 1
            elif (
                request.url.endswith("/_impeller_walls/parameter")
                and body.get("name") == "backface"
            ):
                calls["backface_preview"] += 1

        page.on("request", record)

        def value(expression):
            return page.evaluate(expression)

        def config():
            return value("window.__impellerAccepted.config")

        def revision():
            return value("window.__impellerAccepted.revision")

        def settle(old=None):
            if old is not None:
                page.wait_for_function(
                    "old=>window.__impellerAccepted.revision>old",
                    arg=old,
                    timeout=45000,
                )
            page.wait_for_function(
                "window.__impellerAccepted && window.__impellerAccepted.revision===(window.__impellerDraftState?.revision??window.__impellerAccepted.revision) && !window.__impellerMeridionalState?.pending",
                timeout=45000,
            )
            page.wait_for_function(
                "()=>{const f=document.getElementById('impeller-3d-frame');return f?.contentWindow?.impellerReport?.fingerprint===window.__impellerAccepted.fingerprint}",
                timeout=45000,
            )
            page.wait_for_timeout(150)

        def check(text):
            checks.append(text)
            print(text, flush=True)

        def camera():
            return value(
                "()=>{const v=document.getElementById('impeller-3d-frame').contentWindow.impellerViewer;return {position:v.camera.position.toArray(),target:v.controls.target.toArray(),up:v.camera.up.toArray()}}"
            )

        def drag(index, dx, dy):
            marker = page.locator(
                f'#impeller-meridional-plot .impeller-three-handle[data-section="backface"][data-index="{index}"]'
            )
            marker.scroll_into_view_if_needed()
            box = marker.bounding_box()
            assert box
            before, old, before_calls = config(), revision(), calls["geometry"]
            before_camera = camera()
            accepted_fill = value(
                "window.__impellerMeridionalState.scene.patches[0].vertices"
            )
            before_3d = value(
                "document.getElementById('impeller-3d-frame').contentWindow.impellerReport.fingerprint"
            )
            page.mouse.move(box["x"] + box["width"] / 2, box["y"] + box["height"] / 2)
            page.mouse.down()
            page.mouse.move(
                box["x"] + box["width"] / 2 + dx,
                box["y"] + box["height"] / 2 + dy,
                steps=22,
            )
            page.wait_for_function(
                "window.__impellerMeridionalState.preview?.backface_handles?.length===3",
                timeout=15000,
            )
            assert revision() == old and calls["geometry"] == before_calls
            assert (
                value(
                    "document.getElementById('impeller-3d-frame').contentWindow.impellerReport.fingerprint"
                )
                == before_3d
            )
            assert (
                value("window.__impellerMeridionalState.preview.patches[0].vertices")
                != accepted_fill
            )
            assert (
                value(
                    "document.querySelector('.impeller-sidebar').dataset.inspectorActive"
                )
                == "row"
            )
            assert value("window.__impellerInspectorPath") == "disk." + FIELDS[index]
            assert (
                value("window.__impellerMeridionalState.plot.data.patches[0].vertices")
                != accepted_fill
            )
            page.mouse.up()
            settle(old)
            assert revision() == old + 1
            assert calls["geometry"] == before_calls + 1
            after = config()
            assert after["disk"][FIELDS[index]] != before["disk"][FIELDS[index]]
            for other in set(FIELDS) - {FIELDS[index]}:
                assert after["disk"][other] == before["disk"][other]
            assert after["sections"] == before["sections"]
            assert camera() == before_camera

        failure = None
        try:
            page.goto(url, wait_until="networkidle")
            page.wait_for_function(
                "window.__impellerMeridionalState?.scene?.backface_handles?.length===3",
                timeout=45000,
            )
            settle()
            page.locator("#impeller-inspector-tab-row").click()
            for field in FIELDS:
                assert page.locator(
                    f'[data-parameter="disk.{field}"] input[type="number"]'
                ).is_visible()
            assert (
                page.locator(
                    '#impeller-meridional-plot .impeller-three-handle[data-section="backface"]'
                ).count()
                == 3
            )
            check(
                "Three physical backface dimensions have compact one-direction plot handles and sidebar inputs"
            )
            for index, delta in enumerate(((14, 6), (12, -6), (9, -16))):
                drag(index, *delta)
            check(
                "Rim, central depth and transition radius update the grey meridional fill during dragging; each release rebuilds once"
            )
            check(
                "Backface gestures reveal the disk menu while preserving blade laws, independent dimensions and the 3D camera"
            )
            final_disk = config()["disk"]
            old = revision()
            page.locator("#impeller-wall-undo").click()
            settle(old)
            assert (
                config()["disk"]["backface_transition_radius_m"]
                != final_disk["backface_transition_radius_m"]
            )
            old = revision()
            page.locator("#impeller-wall-redo").click()
            settle(old)
            assert config()["disk"] == final_disk
            check("Backface edits participate in the existing undo and redo history")
            page.locator("#impeller-inspector-tab-row").click()
            field = page.locator(
                '[data-parameter="disk.backface_center_depth_m"] input[type="number"]'
            )
            exact = 1000 * config()["disk"]["backface_center_depth_m"] + 0.123456789
            before = revision()
            field.fill(str(exact))
            field.press("Enter")
            settle(before)
            assert (
                abs(config()["disk"]["backface_center_depth_m"] - exact / 1000) < 1e-15
            )
            with page.expect_download() as pending:
                page.locator("#impeller-yaml-download-button").click()
            download = pending.value
            parsed = yaml.safe_load(Path(download.path()).read_text(encoding="utf-8"))
            assert all(
                parsed["disk"][name] == config()["disk"][name] for name in FIELDS
            )
            check(
                "Exact typed dimensions and all backface parameters are retained by YAML export"
            )
            assert value(
                "()=>{const context=window.__impellerMeridionalState.scene.backface_context,s=window.__impellerAccepted.config.disk,points=document.getElementById('impeller-3d-frame').contentWindow.impellerReport.disk.vertices;const rear=points.filter(p=>p[2]>context.hub_reference_z_m+Math.min(s.back_thickness_m,s.backface_center_depth_m)-1e-9);return new Set(rear.map(p=>p[2].toPrecision(9))).size>5}"
            )
            value(
                "()=>{const v=document.getElementById('impeller-3d-frame').contentWindow.impellerViewer,target=v.controls.target.clone(),distance=v.camera.position.distanceTo(target),direction=v.camera.position.clone().set(.8,-.8,.65).normalize().multiplyScalar(distance);v.camera.position.copy(target).add(direction);v.camera.up.set(0,0,1);v.controls.update();v.draw();}"
            )
            page.locator("#impeller-3d-frame").scroll_into_view_if_needed()
            page.wait_for_timeout(200)
            page.locator("#impeller-3d-frame").screenshot(
                path=str(OUTPUT / "backface_3d.png")
            )
            check("The accepted 3D disk contains the sampled curved rear surface")
            page.locator("#impeller-meridional-plot").scroll_into_view_if_needed()
            page.locator("#impeller-meridional-plot").screenshot(
                path=str(OUTPUT / "meridional.png")
            )
            page.screenshot(path=str(OUTPUT / "desktop.png"), full_page=True)
            page.set_viewport_size({"width": 430, "height": 930})
            page.wait_for_timeout(250)
            assert value("document.documentElement.scrollWidth<=window.innerWidth")
            page.screenshot(path=str(OUTPUT / "mobile.png"), full_page=True)
            check(
                "Desktop and mobile backface controls render without JavaScript errors or horizontal overflow"
            )
            assert not errors, errors
        except Exception as error:
            failure = str(error)
            page.screenshot(path=str(OUTPUT / "failure.png"), full_page=True)
            raise
        finally:
            report = dict(checks=checks, errors=errors, calls=calls, failure=failure)
            (OUTPUT / "report.json").write_text(
                json.dumps(report, indent=2), encoding="utf-8"
            )
            print(json.dumps(report, indent=2), flush=True)
            browser.close()


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "http://127.0.0.1:8052/")
