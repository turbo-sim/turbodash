"""Check native wall dragging and its full impeller update in a running app.

Run the app first, then pass its --url. An isolated headless browser is used.
"""

import argparse
import json
from pathlib import Path
import time

from playwright.sync_api import expect, sync_playwright
import yaml


def state(page):
    deadline = time.monotonic() + 30
    while time.monotonic() < deadline:
        snapshot = page.evaluate("""async () => { try {
          const {figureState}=await import('/_impeller_walls/assets/figure.js');
          return JSON.parse(JSON.stringify(figureState('wall-editor-viewport')));
        } catch {return null;} }""")
        if isinstance(snapshot, dict) and isinstance(snapshot.get("objects"), dict):
            return snapshot
        page.wait_for_timeout(25)
    raise AssertionError("The native wall editor did not settle for a snapshot.")


def point_value(snapshot, name="hub", axis=0, index=3):
    return snapshot["objects"][name]["geometry"]["parameters"]["control_points"][
        "values"
    ][axis][index]


def wait_point(page, expected, *, changed=False):
    deadline = time.monotonic() + 30
    while time.monotonic() < deadline:
        snapshot = state(page)
        value = point_value(snapshot)
        matches = value != expected if changed else value == expected
        if matches:
            return snapshot
        page.wait_for_timeout(25)
    raise AssertionError(
        "The native wall control point did not reach its expected state."
    )


def revision(page):
    return page.evaluate("window.__impellerDraftRevision ?? 0")


def wait_revision(page, previous):
    page.wait_for_function(
        "previous=>(window.__impellerDraftRevision ?? 0)>previous", arg=previous
    )


def wait_geometry(page):
    expect(page.locator("#impeller-status")).to_have_text(
        "Geometry up to date", timeout=45000
    )
    expect(page.locator("#wall-apply")).to_be_enabled(timeout=30000)
    page.wait_for_function(
        """() => {
          const accepted=window.__impellerAccepted;
          const revision=window.__impellerDraftRevision ?? 0;
          const host=document.querySelector('#impeller-3d-frame')?.contentDocument
            ?.querySelector('#impeller-viewer');
          return accepted && accepted.revision===revision && host?.dataset.ready==='true'
            && host.dataset.fingerprint===accepted.fingerprint;
        }""",
        timeout=45000,
    )
    deadline = time.monotonic() + 30
    while time.monotonic() < deadline:
        captured = page.evaluate("""async () => { try {
          const {capture}=await import('/_impeller_walls/host.mjs');
          return await capture();
        } catch {return null;} }""")
        if isinstance(captured, dict) and not captured.get("error"):
            return
        page.wait_for_timeout(25)
    raise AssertionError("The current wall-editor generation did not become ready.")


def fingerprint(page):
    return page.evaluate(
        "document.querySelector('#impeller-3d-frame').contentDocument.querySelector('#impeller-viewer').dataset.fingerprint"
    )


def drag(page, index=3, dx=8, dy=-4):
    page.locator("#wall-editor-viewport canvas").scroll_into_view_if_needed()
    point = page.evaluate(
        """async index => {
      const {figureState}=await import('/_impeller_walls/assets/figure.js');
      const {planarFrame}=await import('/_impeller_walls/assets/display.js');
      const T=await import('/_impeller_walls/assets/vendor/three.module.js');
      const s=figureState('wall-editor-viewport'),c=s.camera;
      const canvas=document.querySelector('#wall-editor-viewport canvas'),b=canvas.getBoundingClientRect();
      const rect=planarFrame(b.width,b.height),aspect=s.rendering.width/s.rendering.height;
      const fw=Math.min(rect.width,rect.height*aspect),fh=fw/aspect;
      rect.left+=(rect.width-fw)/2;rect.top+=(rect.height-fh)/2;rect.width=fw;rect.height=fh;
      const half=c.ortho_half,a=rect.width/rect.height;
      const camera=new T.OrthographicCamera(-half*a,half*a,half,-half,c.near,c.far);
      camera.position.fromArray(c.position);camera.up.fromArray(c.up);camera.zoom=c.zoom;
      camera.lookAt(new T.Vector3(...c.target));camera.updateProjectionMatrix();camera.updateMatrixWorld();
      const p=s.objects.hub.geometry.parameters.control_points.values;
      const v=new T.Vector3(p[0][index],p[1][index],p[2]?.[index]||0).project(camera);
      return {x:b.left+rect.left+(v.x+1)*rect.width/2,y:b.top+rect.top+(1-v.y)*rect.height/2};
    }""",
        index,
    )
    page.mouse.move(point["x"], point["y"])
    page.mouse.down()
    page.mouse.move(point["x"] + dx, point["y"] + dy, steps=6)
    page.mouse.up()


def download(page, output):
    with page.expect_download() as downloaded:
        page.locator("#impeller-yaml-download-button").click()
    downloaded.value.save_as(output)
    return yaml.safe_load(output.read_text(encoding="utf-8"))


def run(url, output):
    output.mkdir(parents=True, exist_ok=True)
    with sync_playwright() as playwright:
        browser = playwright.chromium.launch(
            headless=True,
            channel="msedge",
            args=["--use-angle=swiftshader", "--enable-unsafe-swiftshader"],
        )
        page = browser.new_page(
            viewport={"width": 1600, "height": 1300}, accept_downloads=True
        )
        errors = []
        page.on("pageerror", lambda error: errors.append(str(error)))
        try:
            page.goto(url)
            page.wait_for_selector("#wall-editor-viewport canvas", timeout=45000)
            wait_geometry(page)
            initial = state(page)
            initial_fingerprint = fingerprint(page)
            initial_channel = page.locator(
                "#impeller-channel-plot .js-plotly-plot"
            ).evaluate("g=>JSON.stringify(g.data)")
            drag(page)
            wait_point(page, point_value(initial), changed=True)
            assert (
                fingerprint(page) == initial_fingerprint
            ), "Unapplied wall edits changed accepted 3D geometry."
            previous_revision = revision(page)
            page.locator("#wall-apply").click()
            wait_revision(page, previous_revision)
            expect(page.locator("#wall-notice")).to_have_text(
                "Wall edits applied to the complete impeller.", timeout=30000
            )
            page.wait_for_function(
                "previous=>document.querySelector('#impeller-3d-frame').contentDocument.querySelector('#impeller-viewer').dataset.fingerprint!==previous",
                arg=initial_fingerprint,
                timeout=45000,
            )
            wait_geometry(page)
            assert (
                page.locator("#impeller-channel-plot .js-plotly-plot").evaluate(
                    "g=>JSON.stringify(g.data)"
                )
                != initial_channel
            )
            edited = download(page, output / "dragged.yaml")
            assert "3" in {str(i) for i in edited["control_point_displacements"]["hub"]}
            assert edited["rake"]["mode"] == "trailing_edge"
            page.locator("#impeller-wall-editor").screenshot(
                path=str(output / "dragged.png")
            )

            # A no-op Apply preserves float64 offsets, including JSON key conversion.
            previous_revision = revision(page)
            page.locator("#wall-apply").click()
            wait_revision(page, previous_revision)
            wait_geometry(page)
            assert download(page, output / "noop.yaml") == edited
            previous_revision = revision(page)
            page.locator("#wall-clear").click()
            wait_revision(page, previous_revision)
            expect(page.locator("#wall-notice")).to_have_text(
                "Wall refinements cleared.", timeout=30000
            )
            page.wait_for_function(
                "expected=>document.querySelector('#impeller-3d-frame').contentDocument.querySelector('#impeller-viewer').dataset.fingerprint===expected",
                arg=initial_fingerprint,
                timeout=45000,
            )
            wait_geometry(page)
            assert (
                download(page, output / "cleared.yaml")["control_point_displacements"]
                == {}
            )

            # Reset and Clear must also discard local edits that were never applied.
            for button, notice in (
                (
                    "impeller-reset",
                    "Example restored, including the original wall control points.",
                ),
                ("wall-clear", "Wall refinements cleared."),
            ):
                current = state(page)
                drag(page)
                wait_point(page, point_value(current), changed=True)
                previous_revision = revision(page)
                page.locator("#" + button).click()
                wait_revision(page, previous_revision)
                expect(page.locator("#wall-notice")).to_have_text(notice, timeout=30000)
                wait_point(page, point_value(initial))
                wait_geometry(page)

            # The native point inspector must reject locked engineering stations.
            editor = page.locator("#wall-editor")
            editor.get_by_role(
                "button", name="Open editing controls", exact=True
            ).click()
            page.get_by_label("Selected control point", exact=True).select_option("0")
            coordinate = page.get_by_label("X coordinate", exact=True)
            coordinate.fill(str(point_value(initial, index=0) + 1))
            coordinate.press("Enter")
            expect(
                page.locator("#wall-editor-viewport .nrb-status.nrb-error")
            ).to_contain_text("fixed", timeout=30000)
            assert point_value(state(page), index=0) == point_value(initial, index=0)
            assert fingerprint(page) == initial_fingerprint

            # Keep an unapplied native drag while an unrelated blade angle
            # changes. This must neither request a wall scene nor remount it.
            drag(page)
            dragged = wait_point(page, point_value(initial), changed=True)
            page.evaluate(
                "window.__wallCanvasBeforeAngleEdit=document.querySelector('#wall-editor-viewport canvas')"
            )
            wall_requests = []

            def track_wall_scene(request):
                if request.url.endswith("/_dash-update-component"):
                    packet = request.post_data_json
                    if packet and packet.get("output") == "wall-editor-scene.data":
                        wall_requests.append(packet)

            page.on("request", track_wall_scene)
            angle = -35.123456789
            field = page.locator(
                '[data-parameter="sections.0.camberline.inlet_metal_angle_deg"] input[type="number"]'
            )
            previous_revision = revision(page)
            field.fill(str(angle))
            field.press("Enter")
            wait_revision(page, previous_revision)
            page.wait_for_function(
                """expected=>Math.abs(Number(document.querySelector(
                  '#impeller-angle-plot .js-plotly-plot')?.data?.[0]?.y?.[0])-expected)<1e-10""",
                arg=angle,
            )
            wait_geometry(page)
            assert (
                not wall_requests
            ), "A blade-angle edit requested a wall-editor rebuild."
            assert page.evaluate(
                "document.querySelector('#wall-editor-viewport canvas')===window.__wallCanvasBeforeAngleEdit"
            ), "A blade-angle edit remounted the native wall editor."
            assert point_value(state(page)) == point_value(dragged)
            angle_only_fingerprint = fingerprint(page)
            assert angle_only_fingerprint != initial_fingerprint
            angle_only = download(page, output / "unapplied_angle_edit.yaml")
            assert (
                angle_only["sections"][0]["camberline"]["inlet_metal_angle_deg"]
                == angle
            )
            assert angle_only["control_point_displacements"] == {}

            previous_revision = revision(page)
            page.locator("#wall-apply").click()
            wait_revision(page, previous_revision)
            expect(page.locator("#wall-notice")).to_have_text(
                "Wall edits applied to the complete impeller.", timeout=30000
            )
            wait_geometry(page)
            combined = download(page, output / "angle_and_wall_edits.yaml")
            assert (
                combined["sections"][0]["camberline"]["inlet_metal_angle_deg"] == angle
            )
            assert "3" in {
                str(index) for index in combined["control_point_displacements"]["hub"]
            }
            assert abs(point_value(state(page)) - point_value(dragged)) < 1e-10
            assert fingerprint(page) != angle_only_fingerprint
            assert not errors, errors
            summary = {
                "checks": [
                    "actual pointer drag",
                    "unapplied edits retain accepted 3D",
                    "apply updates engineering plot and 3D",
                    "float64 no-op apply",
                    "clear offsets",
                    "reset unapplied edits",
                    "clear unapplied edits",
                    "locked station rejection",
                    "unapplied drag survives unrelated angle edit without wall request/remount",
                    "wall Apply preserves newer blade angle and applies offsets",
                ],
                "page_errors": errors,
            }
            (output / "validation.json").write_text(
                json.dumps(summary, indent=2), encoding="utf-8"
            )
            print(json.dumps(summary, indent=2))
        except Exception:
            page.screenshot(path=str(output / "failure.png"), full_page=True)
            print("Page errors:", errors)
            raise
        finally:
            browser.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--url", default="http://127.0.0.1:8052")
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("development/impeller/output/app_wall_checks"),
    )
    args = parser.parse_args()
    run(args.url, args.output)
