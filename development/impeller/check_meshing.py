"""Exercise the mesh workbench in isolated headless Edge, never a user's tab."""

import argparse
import json
from pathlib import Path
import sys
import threading
import time

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))


def main():
    from playwright.sync_api import sync_playwright, expect
    from werkzeug.serving import make_server, WSGIRequestHandler
    from turbodash.apps.app_impeller.app import create_app

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output",
        type=Path,
        default=ROOT / "development/impeller/output/meshing_checks",
    )
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)

    class Quiet(WSGIRequestHandler):
        def log_request(self, *args, **kwargs):
            pass

    server = make_server(
        "127.0.0.1", 0, create_app().server, threaded=True, request_handler=Quiet
    )
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    errors, bad_responses, checks = [], [], []
    packets = []
    started = time.perf_counter()
    try:
        with sync_playwright() as p:
            browser = p.chromium.launch(
                headless=True,
                channel="msedge",
                args=["--use-angle=swiftshader", "--enable-unsafe-swiftshader"],
            )
            page = browser.new_page(
                viewport={"width": 1600, "height": 1100}, accept_downloads=True
            )
            page.set_default_timeout(45000)
            expect.set_options(timeout=45000)
            page.on("pageerror", lambda e: errors.append(str(e)))
            page.on(
                "response",
                lambda r: (
                    bad_responses.append({"url": r.url, "status": r.status})
                    if r.status >= 500
                    else None
                ),
            )
            page.on(
                "request",
                lambda r: (
                    packets.append(r.post_data_json)
                    if r.url.endswith("/_dash-update-component")
                    else None
                ),
            )

            def tab(label):
                page.locator("#impeller-workbench-tab").get_by_text(
                    label, exact=True
                ).click()

            def select(identifier, label):
                page.locator(f"#{identifier}").click()
                page.locator(f"#{identifier}").get_by_text(
                    label, exact=True
                ).last.click()

            def figure(identifier):
                return page.evaluate(
                    "id=>{const g=document.querySelector('#'+id+' .js-plotly-plot'); return {meta:g?.layout?.meta,traces:g?.data?.length,x:g?.layout?.xaxis?.title?.text}}",
                    identifier,
                )

            try:
                page.goto(f"http://127.0.0.1:{server.server_port}")
                page.wait_for_function(
                    "()=>window.__impellerAccepted && document.getElementById('impeller-status').textContent==='Geometry up to date'"
                )
                original = page.evaluate("window.__impellerAccepted.fingerprint")
                tab("Meshing")
                expect(page.locator("#impeller-meshing-pane")).to_be_visible()
                expect(page.locator("#impeller-engineering-grid")).to_be_hidden()
                expect(page.locator("#impeller-mesh-generate")).to_be_enabled()
                expect(
                    page.locator("#impeller-mesh-inflation_enabled input")
                ).to_be_checked()
                expect(page.locator("#impeller-mesh-recombine input")).to_be_checked()
                checks.append(
                    "Geometry and mesh tabs remain mounted; switch without recomputation"
                )
                page.screenshot(
                    path=str(args.output / "mesh_initial.png"), full_page=True
                )
                mesh_start = time.perf_counter()
                page.locator("#impeller-mesh-generate").click()
                expect(page.locator("#impeller-mesh-cancel")).to_be_enabled()
                page.wait_for_function(
                    "()=>['complete','failed'].includes(window.__impellerMeshStatus?.state)",
                    timeout=600000,
                )
                assert (
                    page.evaluate("window.__impellerMeshStatus.state") == "complete"
                ), page.locator("#impeller-mesh-status-text").inner_text()
                expect(page.locator("#impeller-mesh-download-button")).to_be_enabled()
                expect(page.locator("#impeller-mesh-download-button")).to_have_text(
                    "Download 3D mesh ZIP"
                )
                mesh_elapsed = time.perf_counter() - mesh_start
                page.wait_for_function(
                    "()=>document.querySelector('#impeller-mesh-profile .js-plotly-plot')?.layout?.meta?.section_cells>0"
                )
                page.wait_for_function(
                    "()=>window.dash_clientside.studio.scenes.mesh?.active && document.querySelector('#mesh-scene canvas')"
                )
                assert (
                    figure("impeller-mesh-profile")["meta"]["coordinate_kind"]
                    == "m_prime_normalized"
                )
                assert figure("impeller-mesh-meridional")["meta"]["span_layers"] > 0
                assert (
                    page.evaluate("window.__impellerAccepted.fingerprint") == original
                )
                checks.append(
                    "Real midspan 2D and spanwise 3D meshes generated without changing geometry"
                )
                page.screenshot(
                    path=str(args.output / "mesh_complete.png"), full_page=True
                )
                page.locator("#mesh-scene").scroll_into_view_if_needed()
                page.wait_for_function(
                    "()=>window.dash_clientside.studio.scenes.mesh?.ready"
                )
                page.wait_for_timeout(500)
                page.locator("#mesh-scene").screenshot(
                    path=str(args.output / "mesh_surface.png")
                )
                page.locator("#impeller-mesh-coordinate").get_by_text(
                    "m′", exact=True
                ).click()
                page.wait_for_function(
                    "()=>document.querySelector('#impeller-mesh-profile .js-plotly-plot')?.layout?.meta?.coordinate_kind==='m_prime'"
                )
                checks.append(
                    "Midspan chart switches actual/normalized conformal distance"
                )
                inspection = page.locator(".impeller-mesh-viewer details").filter(
                    has=page.get_by_text("Mesh inspection", exact=True)
                )
                inspection.locator(":scope > summary").click()
                for label in [
                    "Worst quality cells",
                    "Quality threshold",
                    "Slice",
                    "Spanwise layer",
                ]:
                    select("mesh_view", label)
                    page.wait_for_function(
                        "()=>document.getElementById('mesh_inspection_message').textContent.includes('Selected cells:')"
                    )
                    assert (
                        "Could not"
                        not in page.locator("#mesh_inspection_message").inner_text()
                    )
                    checks.append(f"Imported TurboMoC inspection: {label}")
                    if label == "Worst quality cells":
                        expect(
                            page.locator(".impeller-mesh-cell-table tbody tr")
                        ).to_have_count(10)
                        page.locator("#mesh-scene").screenshot(
                            path=str(args.output / "mesh_worst_cells.png")
                        )
                select("mesh_view", "Boundary surfaces")
                with page.expect_download() as item:
                    page.locator("#impeller-mesh-download-button").click()
                item.value.save_as(str(args.output / "mesh.zip"))
                checks.append("Completed current mesh downloads as an artifact ZIP")
                page.locator("#impeller-mesh-span_layers").fill("18")
                page.locator("#impeller-mesh-span_layers").press("Tab")
                expect(page.locator("#impeller-mesh-download-button")).to_be_disabled()
                page.wait_for_function(
                    "()=>!(document.querySelector('#impeller-mesh-profile .js-plotly-plot')?.layout?.meta?.section_cells>0)"
                )
                checks.append(
                    "Changing mesh settings clears stale inspection and disables download"
                )
                tab("Geometry")
                expect(page.locator("#impeller-engineering-grid")).to_be_visible()
                assert (
                    page.evaluate("window.__impellerAccepted.fingerprint") == original
                )
                checks.append(
                    "Returning to geometry preserves accepted design and plots"
                )
                page.set_viewport_size({"width": 760, "height": 1100})
                tab("Meshing")
                page.screenshot(
                    path=str(args.output / "mesh_mobile.png"), full_page=True
                )
                assert not errors, errors
                assert not bad_responses, bad_responses
                report = {
                    "checks": checks,
                    "mesh_wall_seconds": mesh_elapsed,
                    "elapsed_seconds": time.perf_counter() - started,
                    "errors": errors,
                    "server_errors": bad_responses,
                    "mesh_summary": page.locator(
                        "#impeller-mesh-status-text"
                    ).inner_text(),
                }
                (args.output / "validation.json").write_text(
                    json.dumps(report, indent=2), encoding="utf-8"
                )
                print(json.dumps(report, indent=2))
            except Exception:
                page.screenshot(path=str(args.output / "failure.png"), full_page=True)
                print(
                    json.dumps(
                        {
                            "errors": errors,
                            "server_errors": bad_responses,
                            "checks": checks,
                            "status": page.locator(
                                "#impeller-mesh-status-text"
                            ).inner_text(),
                        },
                        indent=2,
                    )
                )
                raise
            finally:
                browser.close()
    finally:
        server.shutdown()
        thread.join(timeout=10)


if __name__ == "__main__":
    main()
