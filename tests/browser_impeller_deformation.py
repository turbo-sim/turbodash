"""One real app job: splitter caps, meridional methods and saved-volume views.

Run with the repository virtual environment. Artifacts and the private worker
cache stay in build/impeller_meshing_integration/browser.
"""

from pathlib import Path
import json
import os
import sys
import tempfile
import threading
import argparse
from zipfile import ZipFile

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "build/impeller_meshing_integration/browser"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--reuse-job",
        action="store_true",
        help="Reinspect the previous real worker result after presentation-only changes",
    )
    args = parser.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    private = OUT / "temp"
    private.mkdir(exist_ok=True)
    os.environ.update(TEMP=str(private), TMP=str(private))
    tempfile.tempdir = str(private)
    sys.path.insert(0, str(ROOT))
    from playwright.sync_api import sync_playwright
    from werkzeug.serving import make_server, WSGIRequestHandler
    from turbodash.apps.app_impeller.app import create_app
    from turbodash.apps.app_impeller.model import default_config
    from turbodash.apps.shared import mesh_jobs
    from turbodash.geometry.impeller.meshing import load_section
    from turbodash.meshing.deformation import METHODS, DEFAULT_METHOD

    previous = (
        json.loads((OUT / "verification.json").read_text(encoding="utf-8"))
        if args.reuse_job
        else None
    )
    if previous:
        # Reuse the exact saved inputs, including older omitted edge defaults.
        config = json.loads((Path(previous["job_directory"]) / "source_impeller.json").read_text(encoding="utf-8"))
    else:
        config = default_config()
        # This cap-treatment regression intentionally uses a cut-off case.
        for section in config["sections"]:
            section["thickness"]["trailing_edge_shape"] = "cut_off"
        config["construction"]["splitters"] = True
    app = create_app(config)

    class Quiet(WSGIRequestHandler):
        def log_request(self, *args, **kwargs):
            pass

    server = make_server(
        "127.0.0.1", 0, app.server, threaded=True, request_handler=Quiet
    )
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    prior_jobs = set(mesh_jobs.CACHE_ROOT.glob("*/identity.json"))
    evidence = {"checks": [], "errors": [], "reused_worker_result": args.reuse_job}
    if previous:
        evidence["job_directory"] = previous["job_directory"]

    def check(message):
        evidence["checks"].append(message)
        print("PASS", message, flush=True)

    def set_values(page, values):
        page.evaluate(
            "values=>{for(const[id,value]of Object.entries(values))window.dash_clientside.set_props(id,{value});}",
            values,
        )

    try:
        with sync_playwright() as engine:
            browser = engine.chromium.launch(
                channel="msedge",
                headless=True,
                args=[
                    "--use-gl=angle",
                    "--use-angle=swiftshader",
                    "--enable-unsafe-swiftshader",
                ],
            )
            page = browser.new_page(viewport={"width": 1720, "height": 1200})
            page.set_default_timeout(60000)
            page.on("pageerror", lambda error: evidence["errors"].append(str(error)))
            page.goto(f"http://127.0.0.1:{server.server_port}/")
            page.wait_for_function(
                "window.__impellerAccepted && window.__impellerMeshPlots"
            )
            assert not page.locator("#impeller-include-splitters").is_visible()
            page.locator("#impeller-inspector-tab-blades").click()
            page.locator("#impeller-include-splitters").wait_for(state="visible")
            main_count = page.evaluate("window.__impellerAccepted.config.blade_count")
            splitter_toggle = page.locator("#impeller-include-splitters input")
            splitter_toggle.uncheck()
            page.wait_for_function(
                "window.__impellerAccepted.config.construction.splitters===false"
            )
            page.wait_for_function(
                "count=>document.getElementById('impeller-exit-blade-count').textContent===String(count)",
                arg=2 * main_count,
            )
            assert (
                page.evaluate("window.__impellerAccepted.config.blade_count")
                == 2 * main_count
            )
            assert page.locator("[data-parameter='blade_count'] input[type='number']").input_value() == str(2 * main_count)
            splitter_toggle.check()
            page.wait_for_function(
                "window.__impellerAccepted.config.construction.splitters===true"
            )
            page.wait_for_function(
                "count=>document.getElementById('impeller-exit-blade-count').textContent===String(2*count)",
                arg=main_count,
            )
            assert (
                page.evaluate("window.__impellerAccepted.config.blade_count")
                == main_count
            )
            assert page.locator("[data-parameter='blade_count'] input[type='number']").input_value() == str(main_count)
            page.screenshot(path=str(OUT / "geometry_blade_group.png"))
            page.locator("#impeller-inspector-tab-channel").click()
            page.evaluate("window.__impellerRevealParameter('blade_count')")
            assert page.locator("#impeller-inspector-blades").is_visible()
            check(
                "Blade count and splitters live in their own category; toggling preserves the exit total and updates main count"
            )
            set_values(page, {"impeller-workbench-tab": "meshing"})
            page.locator("#impeller-meshing-controls").wait_for(state="visible")
            assert not page.locator("#impeller-geometry-controls").is_visible()
            assert page.locator("#impeller-mesh-target_size_mm").is_visible()
            assert page.locator("#impeller-mesh-section label").count() == 2
            assert not page.locator("#impeller-mesh-algorithm").is_visible()
            advanced_2d = page.locator("#impeller-mesh-reference-advanced-toggle")
            advanced_2d.click()
            page.locator("#impeller-mesh-profile_points").wait_for(state="visible")
            page.locator("#impeller-mesh-profile_points").fill("301")
            page.locator("#impeller-mesh-profile_points").press("Tab")
            advanced_2d.click()
            page.locator("#impeller-mesh-profile_points").wait_for(state="hidden")
            advanced_2d.click()
            page.locator("#impeller-mesh-profile_points").wait_for(state="visible")
            assert page.locator("#impeller-mesh-profile_points").input_value() == "301"
            advanced_2d.click()
            page.locator("#impeller-mesh-profile_points").wait_for(state="hidden")
            page.locator("#impeller-mesh-section label").filter(
                has_text="3D options"
            ).click()
            assert not page.locator("#impeller-mesh-deformation_method").is_visible()
            advanced_3d = page.locator("#impeller-mesh-spanwise-advanced-toggle")
            advanced_3d.click()
            page.locator("#impeller-mesh-deformation_method").wait_for(state="visible")
            selector = page.locator("#impeller-mesh-deformation_method")
            assert "recommended" in selector.inner_text()
            label = page.locator("label[for='impeller-mesh-deformation_method']")
            assert "Recommended default" in label.get_attribute("title")
            label.hover()
            page.locator(".impeller-mesh-settings").screenshot(
                path=str(OUT / "controls.png")
            )
            selector.click()
            for method in METHODS.values():
                assert page.get_by_text(method.label, exact=False).count() > 0
            assert page.locator("[title*='inverted an impeller cell']").count() > 0
            page.keyboard.press("Escape")
            check(
                "Six methods are exposed with default recommendation and per-method hover descriptions"
            )
            check(
                "Only 2D and 3D categories are shown; independent advanced buttons hide and retain mounted values without starting a job"
            )
            set_values(
                page,
                {
                    "impeller-mesh-target_size_mm": 30.0,
                    "impeller-mesh-first_height_mm": 0.24,
                    "impeller-mesh-profile_points": 201,
                    "impeller-mesh-span_layers": 12,
                    "impeller-mesh-endwall_hub_first_height_mm": 0.8,
                    "impeller-mesh-endwall_shroud_first_height_mm": 1.0,
                    "impeller-mesh-endwall_linked": [],
                },
            )
            page.wait_for_function(
                "!document.getElementById('impeller-mesh-generate').disabled"
            )
            if args.reuse_job:
                folder = Path(previous["job_directory"])
                identity = json.loads(
                    (folder / "identity.json").read_text(encoding="utf-8")
                )
                status = mesh_jobs.job_status(identity)
                handle = {
                    **identity,
                    "geometry_fingerprint": page.evaluate(
                        "window.__impellerAccepted.fingerprint"
                    ),
                }
                page.evaluate(
                    "([h,s])=>{const d=window.dash_clientside;d.set_props('impeller-mesh-job',{data:h});d.set_props('impeller-mesh-status',{data:s});d.set_props('impeller-mesh-current',{data:true});}",
                    [handle, status],
                )
            else:
                page.locator("#impeller-mesh-generate").click()
            page.wait_for_function(
                "window.__impellerMeshPlots?.scenes.profile?.meta?.section_cells>0",
                timeout=240000,
            )
            folder = max(
                mesh_jobs.CACHE_ROOT.glob("*/identity.json"),
                key=lambda p: p.stat().st_mtime_ns,
            ).parent
            identity = json.loads(
                (folder / "identity.json").read_text(encoding="utf-8")
            )
            section, design = load_section(folder)
            assert set(section["wall_names"]) == {"blade", "splitter"}
            assert (
                page.evaluate(
                    "window.__impellerMeshPlots.scenes.profile.patches.length"
                )
                == 2
            )
            page.locator(".impeller-mesh-plot-grid").screenshot(
                path=str(OUT / "reference.png")
            )
            check(
                "Worker publishes an actual two-wall reference mesh with both blade fills"
            )
            page.wait_for_function(
                "window.__impellerMeshStatus?.state!=='running'", timeout=300000
            )
            status = mesh_jobs.job_status(identity)
            assert status["state"] == "complete", status
            manifest = status["manifest"]
            assert manifest["deformation"]["method_id"] == DEFAULT_METHOD
            assert set(
                manifest["reference_summary"]["core_transition"]["cutoff_transition"][
                    "by_wall"
                ]
            ) == {"blade", "splitter"}
            assert manifest["summary"]["quality"]["min_determinant_jacobian"] > 0
            heights = manifest["summary"]["endwall_inflation"]["first_normal_height_mm"]
            for side, target in (("hub", 0.8), ("shroud", 1.0)):
                assert abs(heights[side]["median"] / target - 1) < 0.01
            evidence.update(
                job_directory=str(folder),
                summary=manifest["summary"],
                method=manifest["deformation"],
            )
            check(
                "Meridional RBF completes with both cut-off walls and independent physical endwall heights"
            )
            button = page.locator("#impeller-mesh-download-button")
            assert button.inner_text() == "Download CGNS mesh ZIP"
            with page.expect_download() as download_event:
                button.click()
            downloaded = OUT / download_event.value.suggested_filename
            download_event.value.save_as(downloaded)
            with ZipFile(downloaded) as archive:
                assert archive.read("impeller.cgns") == (folder / "impeller.cgns").read_bytes()
                assert json.loads(archive.read("cgns_export.json")) == manifest["export"]
            check("Browser downloads the generated CGNS and export audit in the mesh ZIP")
            page.wait_for_function(
                "window.dash_clientside.studio.scenes.mesh?.active===true"
            )
            actors = page.evaluate(
                "window.dash_clientside.studio.scenes.mesh.actors.filter(a=>a.props.actor.visibility).map(a=>a.props.id)"
            )
            assert any(name.endswith("-blade") for name in actors), actors
            assert any(name.endswith("-splitter") for name in actors), actors
            page.locator("#mesh-scene").scroll_into_view_if_needed()
            page.wait_for_function(
                "window.dash_clientside.studio.scenes.mesh.ready && window.dash_clientside.studio.scenes.mesh.fitted"
            )
            # Camera reset is scheduled 350 ms after the visible resize.
            page.wait_for_timeout(700)
            page.locator("#mesh-scene").screenshot(path=str(OUT / "volume.png"))
            from PIL import Image
            import numpy as np

            pixels = np.asarray(Image.open(OUT / "volume.png").convert("RGB"))
            assert (
                int((pixels.max(axis=2) < 230).sum()) > 10_000
            ), "The mesh canvas is blank"
            check("3D viewer displays both named blade-wall actors by default")
            page.evaluate("""()=>{
                window.__sidebarTest={
                    input:document.getElementById('impeller-mesh-target_size_mm'),
                    profile:document.querySelector('#impeller-mesh-profile canvas'),
                    volume:document.querySelector('#mesh-scene canvas')
                };
            }""")
            set_values(page, {"impeller-workbench-tab": "geometry"})
            page.locator("#impeller-geometry-controls").wait_for(state="visible")
            assert not page.locator("#impeller-meshing-controls").is_visible()
            assert page.locator("#impeller-engineering-grid").is_visible()
            set_values(page, {"impeller-workbench-tab": "meshing"})
            page.locator("#impeller-meshing-controls").wait_for(state="visible")
            assert page.locator("#impeller-mesh-section-spanwise").is_visible()
            assert page.evaluate("""()=>{
                const s=window.__sidebarTest;
                return s.input===document.getElementById('impeller-mesh-target_size_mm')
                    && s.input.value==='30'
                    && s.profile===document.querySelector('#impeller-mesh-profile canvas')
                    && s.volume===document.querySelector('#mesh-scene canvas');
            }""")
            assert page.locator("#impeller-mesh-generate").is_visible()
            page.evaluate(
                "()=>{scrollTo(0,0);document.querySelector('.impeller-main').scrollTop=0;}"
            )
            page.wait_for_timeout(400)
            page.screenshot(path=str(OUT / "workspace_3d_controls.png"))
            page.locator("#impeller-mesh-section label").filter(
                has_text="2D options"
            ).click()
            page.locator("#impeller-mesh-target_size_mm").wait_for(state="visible")
            page.evaluate("document.querySelector('.impeller-main').scrollTop=0")
            page.screenshot(path=str(OUT / "workspace_2d_controls.png"))
            check(
                "Geometry and Meshing switch their left panes while retaining inputs, selected section and rendered canvases"
            )
            set_values(
                page,
                {
                    "mesh_view": "worst",
                    "mesh_metric": "neighbor_volume_ratio",
                    "mesh_worst_count": 5,
                },
            )
            page.wait_for_function(
                "document.getElementById('mesh_inspection_message').textContent.includes('Selected cells: 5')",
                timeout=120000,
            )
            page.wait_for_function(
                "window.dash_clientside.studio.scenes.mesh.ready && window.dash_clientside.studio.scenes.mesh.actors.some(a=>a.props.actor.visibility && a.props.id.endsWith('-inspection'))"
            )
            page.wait_for_timeout(250)
            page.locator("#mesh-scene").screenshot(
                path=str(OUT / "neighbor_expansion.png")
            )
            set_values(
                page,
                {"mesh_view": "layer", "mesh_layer": 1, "mesh_metric": "orthogonality"},
            )
            page.wait_for_function(
                "document.getElementById('mesh_inspection_message').textContent.includes('Layer 1')",
                timeout=120000,
            )
            check(
                "Saved volume supports neighboring-volume and span-layer quality inspection"
            )
            set_values(page, {"impeller-mesh-deformation_method": "harmonic"})
            page.wait_for_function(
                "window.__impellerMeshPlots.scenes.profile.empty===true"
            )
            set_values(page, {"impeller-mesh-deformation_method": DEFAULT_METHOD})
            page.wait_for_function(
                "window.__impellerMeshPlots.scenes.profile.meta?.section_cells>0"
            )
            assert len(
                set(mesh_jobs.CACHE_ROOT.glob("*/identity.json")) - prior_jobs
            ) == (0 if args.reuse_job else 1)
            check(
                "Changing the deformation method marks saved results stale without launching another mesh job"
            )
            page.set_viewport_size({"width": 430, "height": 932})
            page.locator("#impeller-mesh-section label").filter(
                has_text="3D options"
            ).click()
            page.locator("#impeller-mesh-deformation_method").wait_for(state="visible")
            assert page.evaluate("document.documentElement.scrollWidth<=innerWidth+2")
            page.locator("#impeller-meshing-controls").evaluate(
                "element=>element.scrollIntoView()"
            )
            page.locator(".impeller-mesh-settings").screenshot(
                path=str(OUT / "mobile_controls.png")
            )
            page.evaluate("scrollTo(0,0)")
            page.screenshot(path=str(OUT / "mobile_workspace.png"))
            check("Method selector and compact mesh controls fit the mobile layout")
            assert not evidence["errors"], evidence["errors"]
            browser.close()
    except Exception as error:
        evidence["failure"] = repr(error)
        raise
    finally:
        (OUT / "verification.json").write_text(
            json.dumps(evidence, indent=2), encoding="utf-8"
        )
        for process in list(mesh_jobs._PROCESSES.values()):
            if process.poll() is None:
                process.terminate()
                process.wait(timeout=10)
        server.shutdown()
        thread.join(timeout=10)


if __name__ == "__main__":
    main()
