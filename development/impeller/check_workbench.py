"""Verify the physical-coordinate workbench in an isolated headless browser.

With no --url, this starts and stops an ephemeral local app server. It does not
touch a user's browser, profile or running app. Requires Playwright and Edge.
"""

import argparse
import json
from pathlib import Path
import runpy
import sys
import threading
import time

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))


def main():
    from playwright.sync_api import expect, sync_playwright

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--url", help="Use an already running app instead of a temporary server."
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=ROOT / "development/impeller/output/app_workbench_checks",
    )
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    server = thread = None
    if args.url:
        url = args.url
    else:
        from werkzeug.serving import WSGIRequestHandler, make_server
        from turbodash.apps.app_impeller.app import create_app

        class QuietHandler(WSGIRequestHandler):
            def log_request(self, *args, **kwargs):
                pass

        server = make_server(
            "127.0.0.1",
            0,
            create_app().server,
            threaded=True,
            request_handler=QuietHandler,
        )
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        url = f"http://127.0.0.1:{server.server_port}"

    helpers = runpy.run_path(str(ROOT / "tests/browser_impeller_walls.py"))
    checks, errors, bad_responses = [], [], []
    evaluations, wall_scenes = [], []
    expected_profile = "Hub"
    expect.set_options(timeout=45000)
    try:
        with sync_playwright() as p:
            browser = p.chromium.launch(
                headless=True,
                channel="msedge",
                args=["--use-angle=swiftshader", "--enable-unsafe-swiftshader"],
            )
            page = browser.new_page(
                viewport={"width": 1440, "height": 1100}, accept_downloads=True
            )
            page.set_default_timeout(45000)
            page.on("pageerror", lambda error: errors.append(str(error)))
            page.on(
                "response",
                lambda response: (
                    bad_responses.append(
                        {"status": response.status, "url": response.url}
                    )
                    if response.status >= 500
                    else None
                ),
            )

            def request_seen(request):
                if not request.url.endswith("/_dash-update-component"):
                    return
                packet = request.post_data_json or {}
                output = packet.get("output", "")
                if "impeller-evaluation" in output:
                    evaluations.append(packet)
                if "wall-editor-scene" in output:
                    wall_scenes.append(packet)

            def selected_profile(section):
                page.wait_for_function(
                    """section => {
                      const g=document.querySelector('#impeller-profile-plot .js-plotly-plot');
                      const visible=g?.data?.filter(t=>t.visible!==false && t.visible!=='legendonly') || [];
                      return visible.length===3 && visible.every(t=>t.meta.section===section);
                    }""",
                    arg=section,
                )

            def accepted():
                page.wait_for_function(
                    """() => window.__impellerAccepted
                    && window.__impellerAccepted.revision===(window.__impellerDraftRevision ?? 0)
                    && document.getElementById('impeller-status')?.textContent==='Geometry up to date'"""
                )
                selected_profile(expected_profile)

            def field(path):
                container = page.locator(f'[data-parameter="{path}"]')
                box = container.locator('input[type="number"]')
                details = container.locator("xpath=ancestor::details[1]")
                if details.count() and details.get_attribute("open") is None:
                    details.locator(":scope > summary").click()
                expect(box).to_be_visible()
                return box

            def edit(path, value):
                previous = page.evaluate("window.__impellerDraftRevision ?? 0")
                box = field(path)
                box.fill(str(value))
                box.press("Tab")
                page.wait_for_function(
                    "previous=>(window.__impellerDraftRevision ?? 0)>previous",
                    arg=previous,
                )
                accepted()

            try:
                page.goto(url)
                accepted()
                page.wait_for_function(
                    """() =>
                    document.querySelector('#impeller-profile-plot .js-plotly-plot')?.data?.length===6
                    && document.querySelector('#impeller-angle-plot .js-plotly-plot')?.data?.length===2
                    && document.querySelector('#impeller-thickness-plot .js-plotly-plot')?.data?.length===2
                    && document.getElementById('wall-editor-overlay')?.dataset.fingerprint===window.__impellerAccepted.fingerprint"""
                )
                helpers["state"](page)
                assert page.evaluate("""() => ['profile','angle','thickness'].every(key=>{
                    const g=document.querySelector('#impeller-'+key+'-plot .js-plotly-plot');
                    return g.layout.meta.coordinate_kind==='m_prime_normalized'
                      && g.data.every(t=>t.meta.x_kind==='m_prime_normalized'
                        && t.x.every((value,index)=>value===t.meta.coordinates.m_prime_normalized[index]))
                      && g.data.filter(t=>t.meta.section==='Shroud').every(t=>
                        t.line.color==='#d16b27' && (!t.line.dash || t.line.dash==='solid'));
                })""")
                page.on("request", request_seen)

                assert page.locator("#impeller-channel-plot").count() == 0
                assert (
                    page.locator(
                        "#impeller-channel-panel #wall-editor-viewport canvas"
                    ).count()
                    == 1
                )
                assert page.evaluate("""() => {
                    const ids=['impeller-channel-panel','impeller-profile-plot','impeller-angle-plot','impeller-thickness-plot'];
                    return ids.every((id,i)=>!i || !!(document.getElementById(ids[i-1])
                        .compareDocumentPosition(document.getElementById(id)) & Node.DOCUMENT_POSITION_FOLLOWING));
                }""")
                assert page.evaluate("""() => {
                    const ids=['impeller-channel-panel','impeller-profile-plot','impeller-angle-plot','impeller-thickness-plot'];
                    const r=ids.map(id=>document.getElementById(id).closest('section').getBoundingClientRect());
                    return Math.abs(r[0].top-r[1].top)<3 && Math.abs(r[2].top-r[3].top)<3
                      && r[1].left>r[0].right && r[2].top>=r[0].bottom
                      && Math.abs(r[0].left-r[2].left)<3 && Math.abs(r[1].left-r[3].left)<3;
                }""")
                assert (
                    abs(
                        page.locator(".impeller-sidebar").bounding_box()["width"]
                        - 397.5
                    )
                    < 1
                )
                assert (
                    page.locator("#impeller-disk-settings").get_attribute("open")
                    is None
                )
                assert (
                    page.locator(
                        '#impeller-channel-panel [data-parameter="disk.nose_length_m"]'
                    ).count()
                    == 1
                )
                checks.append(
                    "desktop 2×2 grid places channel/profiles above angle/thickness, with 25% wider sidebar and collapsed disk settings"
                )
                page.locator("#impeller-engineering-grid").screenshot(
                    path=str(args.output / "engineering_grid.png")
                )

                assert page.evaluate("""() => {
                    const g=document.querySelector('#impeller-profile-plot .js-plotly-plot');
                    const n=window.__impellerAccepted.config.blade_count,pitch=2*Math.PI/n;
                    return g.data.length===6 && [0,3].every(start=>{
                      const group=g.data.slice(start,start+3),center=group[1];
                      return group.every((t,i)=>t.meta.blade_index===i-1 && t.x.length>=1201
                        && t.x[0]===t.x.at(-1) && t.y[0]===t.y.at(-1)
                        && t.y.every((v,j)=>Math.abs(v-center.y[j]-(i-1)*pitch)<1e-12));
                    });
                }""")
                checks.append(
                    "both section profiles are cached with exactly three closed adjacent blades at actual angular pitch"
                )

                before = len(evaluations)
                revision = page.evaluate("window.__impellerDraftRevision ?? 0")
                selected_profile("Hub")
                page.locator('#impeller-profile-section input[type="radio"]').nth(
                    1
                ).check()
                expected_profile = "Shroud"
                selected_profile(expected_profile)
                assert len(evaluations) == before
                assert page.evaluate("window.__impellerDraftRevision ?? 0") == revision
                checks.append(
                    "profile Hub/Shroud toggle shows exactly three selected-span traces and makes no design API request"
                )
                for key in ("profile", "angle", "thickness"):
                    graph = f"impeller-{key}-plot"
                    selector = page.locator(f"#impeller-{key}-coordinate")
                    expect(selector.locator('input[type="radio"]')).to_have_count(4)
                    for index, kind in (
                        (1, "m"),
                        (2, "m_prime_normalized"),
                        (3, "m_normalized"),
                        (0, "m_prime"),
                    ):
                        selector.locator('input[type="radio"]').nth(index).check()
                        page.wait_for_function(
                            """({id,kind}) => {
                            const g=document.querySelector('#'+id+' .js-plotly-plot');
                            return g.layout.meta.coordinate_kind===kind
                              && g.data.every(t=>t.x.length===t.meta.coordinates[kind].length
                              && t.x.every((v,i)=>v===t.meta.coordinates[kind][i]));
                        }""",
                            arg={"id": graph, "kind": kind},
                        )
                        if key == "profile":
                            assert page.locator(f"#{graph} .js-plotly-plot").evaluate(
                                "(g,prime)=>(g.layout.yaxis.scaleanchor==='x')===prime",
                                kind == "m_prime",
                            )
                            selected_profile(expected_profile)
                assert len(evaluations) == before
                assert page.evaluate("window.__impellerDraftRevision ?? 0") == revision
                checks.append(
                    "all 12 actual/normalized axis selections switch cached coordinates clientside and preserve the selected profile span"
                )

                hub = "sections.0.camberline.inlet_metal_angle_deg"
                shroud = "sections.-1.camberline.inlet_metal_angle_deg"
                assert field(hub).is_visible()
                assert not page.locator(f'[data-parameter="{shroud}"]').is_visible()
                edit(hub, -34.125123456)
                page.locator('#impeller-section-choice input[type="radio"]').nth(
                    1
                ).check()
                expect(page.locator("#impeller-shroud-controls")).to_be_visible()
                expect(page.locator("#impeller-hub-controls")).to_be_hidden()
                edit(shroud, -51.375987654)
                page.locator('#impeller-section-choice input[type="radio"]').nth(
                    0
                ).check()
                expect(field(hub)).to_have_value("-34.125123456")
                assert (
                    page.evaluate(
                        "window.__impellerAccepted.config.sections[1].camberline.inlet_metal_angle_deg"
                    )
                    == -51.375987654
                )
                checks.append(
                    "hub/shroud selector preserves independent exact typed values"
                )

                label = page.locator(f'[data-parameter="{hub}"] label[data-tooltip]')
                page.mouse.move(800, 100)
                plain = label.evaluate(
                    "e=>{const s=getComputedStyle(e);return [s.textDecorationLine,s.backgroundColor,s.color,s.fontWeight]}"
                )
                assert plain[0] == "none"
                page.evaluate(
                    """path => {
                    const label=document.querySelector('[data-parameter="'+path+'"] label[data-tooltip]');
                    const tip=document.getElementById('impeller-tooltip');
                    window.__tipStart=null;window.__tipShown=null;
                    label.addEventListener('pointerenter',()=>window.__tipStart=performance.now(),{once:true});
                    const observer=new MutationObserver(()=>{
                      if(window.__tipStart && !window.__tipShown && tip.getBoundingClientRect().width>0
                         && getComputedStyle(tip).visibility!=='hidden') {
                        window.__tipShown=performance.now();observer.disconnect();
                      }
                    });
                    observer.observe(tip,{attributes:true,childList:true,subtree:true});
                }""",
                    hub,
                )
                label.hover()
                page.wait_for_timeout(450)
                expect(page.locator("#impeller-tooltip")).to_be_hidden()
                page.wait_for_function("window.__tipShown!==null")
                tooltip_ms = page.evaluate("window.__tipShown-window.__tipStart")
                assert 700 <= tooltip_ms < 1600, tooltip_ms
                assert (
                    label.evaluate(
                        "e=>{const s=getComputedStyle(e);return [s.textDecorationLine,s.backgroundColor,s.color,s.fontWeight]}"
                    )
                    == plain
                )
                expect(page.locator("#impeller-tooltip")).not_to_be_empty()
                page.screenshot(path=str(args.output / "tooltip.png"))
                page.mouse.move(800, 100)
                checks.append(
                    "label help appears after approximately 750 ms, with no underline or hover highlight"
                )

                overlay = page.locator("#wall-editor-overlay")
                page.wait_for_function(
                    "document.getElementById('wall-editor-overlay')?.dataset.patchesReady==='true'"
                )
                disk_patch = overlay.locator('polygon[data-name="Impeller disk"]')
                expect(disk_patch).to_have_count(1)
                assert (
                    disk_patch.get_attribute("data-render-layer") == "native-reference"
                )
                assert disk_patch.get_attribute("points")
                for name in ("Hub nose", "Leading edge", "Trailing edge"):
                    line = overlay.locator(f'polyline[data-name="{name}"]')
                    expect(line).to_have_count(1)
                    points = line.get_attribute("points")
                    assert points and "NaN" not in points and "Infinity" not in points
                native_object = page.locator("#impeller-wall-editor select").first
                before_eval = len(evaluations)
                for name in ("shroud", "hub"):
                    native_object.select_option(name)
                    deadline = time.monotonic() + 30
                    while time.monotonic() < deadline:
                        if helpers["state"](page).get("active") == name:
                            break
                        page.wait_for_timeout(25)
                    else:
                        raise AssertionError(
                            f"The native editor did not activate {name}."
                        )
                    page.wait_for_function(
                        "document.getElementById('wall-editor-overlay')?.dataset.fingerprint===window.__impellerAccepted.fingerprint"
                    )
                    assert (
                        page.locator(
                            '#wall-editor-overlay polyline[data-name="Hub nose"]'
                        ).count()
                        == 1
                    )
                assert len(evaluations) == before_eval
                checks.append(
                    "native hub/shroud object activation retains the current meridional overlays without an API rebuild"
                )
                before_nose = overlay.locator(
                    'polyline[data-name="Hub nose"]'
                ).get_attribute("points")
                before_walls = len(wall_scenes)
                page.evaluate(
                    "window.__checkedWallCanvas=document.querySelector('#wall-editor-viewport canvas')"
                )
                edit("disk.nose_length_m", 45)
                page.wait_for_function(
                    "document.getElementById('wall-editor-overlay')?.dataset.fingerprint===window.__impellerAccepted.fingerprint"
                )
                assert (
                    overlay.locator('polyline[data-name="Hub nose"]').get_attribute(
                        "points"
                    )
                    != before_nose
                )
                assert len(wall_scenes) == before_walls
                assert page.evaluate(
                    "window.__checkedWallCanvas===document.querySelector('#wall-editor-viewport canvas')"
                )
                checks.append(
                    "nose, LE and TE overlays track accepted geometry without rebuilding unchanged native walls"
                )
                flat_disk = None
                for path, value in (
                    ("disk.nose_length_m", 0),
                    ("disk.bore_radius_m", 5),
                    ("disk.bore_radius_m", 0),
                    ("disk.nose_length_m", 45),
                ):
                    before_eval = len(evaluations)
                    before_walls = len(wall_scenes)
                    edit(path, value)
                    page.wait_for_function("""() => {
                        const svg=document.getElementById('wall-editor-overlay');
                        return svg?.dataset.patchesReady==='true'
                          && svg.dataset.fingerprint===window.__impellerAccepted.fingerprint;
                    }""")
                    points = disk_patch.get_attribute("points")
                    assert points and "NaN" not in points and "Infinity" not in points
                    if path == "disk.nose_length_m" and value == 0:
                        flat_disk = points
                        expect(field("disk.bore_radius_m")).to_be_enabled()
                    if path == "disk.bore_radius_m" and value == 5:
                        assert points != flat_disk
                        assert (
                            page.evaluate(
                                "window.__impellerAccepted.config.disk.bore_radius_m"
                            )
                            == 0.005
                        )
                    assert len(evaluations) == before_eval + 1
                    assert len(wall_scenes) == before_walls
                    assert page.evaluate(
                        "window.__checkedWallCanvas===document.querySelector('#wall-editor-viewport canvas')"
                    )
                expect(field("disk.bore_radius_m")).to_be_disabled()
                checks.append(
                    "filled disk reference updates rounded/flat/bored material boundaries without rebuilding native walls"
                )

                # Complete one actual pointer drag; no Apply button is clicked.
                assert not page.locator("#wall-apply").is_visible()
                helpers["state"](page)
                previous = page.evaluate("window.__impellerDraftRevision ?? 0")
                before_eval = len(evaluations)
                helpers["drag"](page, dx=6, dy=-3)
                page.wait_for_function(
                    "previous=>(window.__impellerDraftRevision ?? 0)>previous",
                    arg=previous,
                )
                accepted()
                page.wait_for_function("""() => {
                    const c=window.__impellerAccepted.config;
                    return c.control_point_displacements?.hub?.['3']
                      && document.getElementById('wall-editor-overlay')?.dataset.fingerprint===window.__impellerAccepted.fingerprint;
                }""")
                helpers["state"](page)
                page.wait_for_timeout(250)
                assert len(evaluations) == before_eval + 1
                assert page.evaluate(
                    "window.__checkedWallCanvas===document.querySelector('#wall-editor-viewport canvas')"
                )
                assert (
                    page.evaluate(
                        "window.__impellerAccepted.config.sections[0].camberline.inlet_metal_angle_deg"
                    )
                    == -34.125123456
                )
                checks.append(
                    "one completed native wall drag automatically updates the blade once, retaining canvas and independent blade edits"
                )
                dragged_fingerprint = page.evaluate(
                    "window.__impellerAccepted.fingerprint"
                )
                editor = page.locator("#impeller-wall-editor")
                for action, has_offsets in (("Undo", False), ("Redo", True)):
                    previous = page.evaluate("window.__impellerDraftRevision ?? 0")
                    before_eval = len(evaluations)
                    editor.get_by_role(
                        "button", name=action + " geometry edit", exact=True
                    ).click(timeout=10000)
                    page.wait_for_function(
                        "previous=>(window.__impellerDraftRevision ?? 0)>previous",
                        arg=previous,
                    )
                    accepted()
                    page.wait_for_function(
                        """expected=>!!window.__impellerAccepted.config.control_point_displacements?.hub?.['3']===expected""",
                        arg=has_offsets,
                    )
                    helpers["state"](page)
                    page.wait_for_timeout(250)
                    assert len(evaluations) == before_eval + 1
                    assert page.evaluate(
                        "window.__checkedWallCanvas===document.querySelector('#wall-editor-viewport canvas')"
                    )
                assert (
                    page.evaluate("window.__impellerAccepted.fingerprint")
                    == dragged_fingerprint
                )
                checks.append(
                    "native Undo and Redo each automatically publish once and retain the native canvas/history"
                )

                previous = page.evaluate("window.__impellerDraftRevision ?? 0")
                before_eval = len(evaluations)
                page.locator("#wall-clear").click()
                page.wait_for_function(
                    "previous=>(window.__impellerDraftRevision ?? 0)>previous",
                    arg=previous,
                )
                accepted()
                page.wait_for_function(
                    "!window.__impellerAccepted.config.control_point_displacements?.hub?.['3']"
                )
                helpers["state"](page)
                page.wait_for_timeout(250)
                assert len(evaluations) == before_eval + 1
                checks.append(
                    "Clear removes refinements while mounted with one accepted geometry update"
                )

                # A valid local channel edit may fail the full blade draft's
                # checks. Correcting that draft must retry the retained edit.
                page.evaluate(
                    "window.__checkedWallCanvas=document.querySelector('#wall-editor-viewport canvas')"
                )
                last_valid = page.evaluate("window.__impellerAccepted.fingerprint")
                previous = page.evaluate("window.__impellerDraftRevision ?? 0")
                invalid = field(hub)
                invalid.fill("100")
                invalid.press("Tab")
                page.wait_for_function(
                    "previous=>(window.__impellerDraftRevision ?? 0)>previous",
                    arg=previous,
                )
                expect(page.locator("#impeller-status")).to_contain_text(
                    "Invalid draft"
                )
                helpers["state"](page)
                helpers["drag"](page, dx=4, dy=-2)
                expect(page.locator("#wall-notice")).to_contain_text(
                    "inlet_metal_angle_deg"
                )
                assert (
                    page.evaluate("window.__impellerAccepted.fingerprint") == last_valid
                )
                expect(page.locator("#impeller-yaml-download-button")).to_be_disabled()
                edit(hub, -34.125123456)
                page.wait_for_function(
                    """() => !!window.__impellerAccepted.config.control_point_displacements?.hub?.['3']
                    && !window.__impellerWallPending
                    && document.getElementById('wall-editor-overlay')?.dataset.fingerprint===window.__impellerAccepted.fingerprint"""
                )
                accepted()
                assert page.evaluate(
                    "window.__checkedWallCanvas===document.querySelector('#wall-editor-viewport canvas')"
                )
                checks.append(
                    "a rejected full-blade draft retains its local wall drag and automatically retries after the invalid input is corrected"
                )
                page.locator("#impeller-channel-panel").screenshot(
                    path=str(args.output / "channel.png")
                )

                page.set_viewport_size({"width": 1180, "height": 1100})
                page.wait_for_function(
                    "Math.abs(document.querySelector('.impeller-sidebar').getBoundingClientRect().width-356.25)<1"
                )
                page.wait_for_function(
                    """() => ['profile','angle','thickness'].every(key=>{
                    const graph=document.querySelector('#impeller-'+key+'-plot .js-plotly-plot');
                    return graph && Math.abs(graph._fullLayout.width-graph.getBoundingClientRect().width)<3;
                })"""
                )
                checks.append(
                    "smaller desktop sidebar retains the requested 25% width increase"
                )
                page.set_viewport_size({"width": 390, "height": 844})
                page.locator("#impeller-channel-panel").scroll_into_view_if_needed()
                page.wait_for_function(
                    """() => ['profile','angle','thickness'].every(key=>{
                    const graph=document.querySelector('#impeller-'+key+'-plot .js-plotly-plot');
                    return graph && Math.abs(graph._fullLayout.width-graph.getBoundingClientRect().width)<3;
                })"""
                )
                assert page.evaluate(
                    "document.documentElement.scrollWidth <= innerWidth"
                )
                assert page.evaluate("""() => {
                    const a=document.getElementById('impeller-channel-panel').getBoundingClientRect();
                    const b=document.getElementById('impeller-profile-plot').closest('section').getBoundingClientRect();
                    return Math.abs(a.left-b.left)<2 && b.top>=a.bottom;
                }""")
                page.screenshot(path=str(args.output / "mobile.png"), full_page=True)
                checks.append(
                    "mobile workbench uses one column with correctly resized plots and no horizontal overflow"
                )
                assert not errors, errors
                assert not bad_responses, bad_responses
                result = {
                    "browser": browser.version,
                    "checks": checks,
                    "tooltip_delay_ms": tooltip_ms,
                    "geometry_evaluation_requests": len(evaluations),
                    "page_errors": errors,
                    "server_errors": bad_responses,
                }
                (args.output / "validation.json").write_text(
                    json.dumps(result, indent=2) + "\n", encoding="utf-8"
                )
                print(json.dumps(result, indent=2))
            except Exception:
                page.screenshot(path=str(args.output / "failure.png"), full_page=True)
                print(
                    json.dumps(
                        {
                            "passed_checks": checks,
                            "page_errors": errors,
                            "server_errors": bad_responses,
                        },
                        indent=2,
                    )
                )
                raise
            finally:
                browser.close()
    finally:
        if server:
            server.shutdown()
            thread.join(timeout=10)


if __name__ == "__main__":
    main()
