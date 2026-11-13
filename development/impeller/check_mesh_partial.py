"""Verify real 2D mesh retention after a forced 3D failure in isolated Edge.

The reference mesh uses the actual imported Gmsh pipeline with the current
default inflation and recombination settings. Only the volume stage is forced
to fail. The browser receives that real artifact through the normal job API;
it does not use a user's browser, profile, or running application.
"""

import argparse
import json
from pathlib import Path
import shutil
import sys
import threading
import time
from unittest.mock import patch
import uuid
from zipfile import ZipFile

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))


def main():
    from playwright.sync_api import sync_playwright, expect
    from werkzeug.serving import make_server, WSGIRequestHandler
    from turbo_moc.meshing import mesh_3d
    from turbodash.apps.app_impeller import model, meshing_view
    from turbodash.apps.app_impeller.app import create_app
    from turbodash.apps.shared import mesh_jobs
    from turbodash.geometry.impeller.config import config_fingerprint, normalize_config
    from turbodash.geometry.impeller.meshing import generate_mesh, resolve_options

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output",
        type=Path,
        default=ROOT / "development/impeller/output/mesh_revision_reference",
    )
    args = parser.parse_args()
    output = args.output / uuid.uuid4().hex[:10]
    output.mkdir(parents=True)
    reference_directory = output / "reference"
    config = model.validate_config(model.default_config()).config
    failure = "Forced validation-test failure after the real 2D reference mesh"
    started = time.perf_counter()
    with patch.object(mesh_3d, "volume_mesh", side_effect=RuntimeError(failure)):
        try:
            generate_mesh(config, reference_directory)
        except ValueError as error:
            assert failure in str(error), error
        else:
            raise AssertionError("The forced volume failure did not occur")
    elapsed = time.perf_counter() - started
    manifest = json.loads(
        (reference_directory / "manifest.json").read_text(encoding="utf-8")
    )
    assert manifest["stage"] == "reference" and manifest["reference_available"]
    assert not (reference_directory / "volume_data.npz").exists()
    numerics = json.loads(
        (reference_directory / "mesh_configuration.json").read_text(encoding="utf-8")
    )["mesh"]["numerics"]
    assert numerics["inflation_layers"]["enabled"] and numerics["recombine"]
    assert manifest["reference_summary"]["quadrilateral_fraction"] > 0
    for coordinate in ("m_prime_normalized", "m_prime", "m_normalized", "m"):
        profile, meridional = meshing_view.mesh_figures(reference_directory, coordinate)
        assert profile.layout.meta["section_cells"] > 0
        assert len(meridional.layout.meta["domain_interfaces"]) == 3
        assert len(profile.data[0].x) > 100

    class Quiet(WSGIRequestHandler):
        def log_request(self, *args, **kwargs):
            pass

    submissions = []

    def submit_reference(candidate, options):
        candidate = normalize_config(candidate)
        assert config_fingerprint(candidate) == config_fingerprint(config)
        resolved = resolve_options(candidate, options)
        assert resolved == manifest["metadata"]["options"]
        handle = {
            "id": uuid.uuid4().hex,
            "fingerprint": mesh_jobs.impeller_fingerprint(candidate, resolved),
            "geometry_fingerprint": config_fingerprint(candidate),
        }
        folder = mesh_jobs.CACHE_ROOT / handle["id"]
        shutil.copytree(reference_directory, folder)
        mesh_jobs._write_json(
            folder / "identity.json", {**handle, "created": time.time()}
        )
        mesh_jobs._write_json(
            folder / "status.json", {"state": "failed", "message": failure}
        )
        submissions.append(handle)
        return handle

    errors, server_errors, checks = (
        [],
        [],
        ["Real default reference mesh retains inflation and quad recombination"],
    )
    with patch.object(mesh_jobs, "CACHE_ROOT", output / "cache"), patch.object(
        mesh_jobs, "start_impeller_job", side_effect=submit_reference
    ):
        server = make_server(
            "127.0.0.1",
            0,
            create_app(config).server,
            threaded=True,
            request_handler=Quiet,
        )
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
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
                page.on("pageerror", lambda error: errors.append(str(error)))
                page.on(
                    "response",
                    lambda response: (
                        server_errors.append(
                            {"url": response.url, "status": response.status}
                        )
                        if response.status >= 500
                        else None
                    ),
                )
                try:
                    page.goto(f"http://127.0.0.1:{server.server_port}")
                    page.wait_for_function(
                        "()=>window.__impellerAccepted && document.getElementById('impeller-status').textContent==='Geometry up to date'"
                    )
                    page.locator("#impeller-workbench-tab").get_by_text(
                        "Meshing", exact=True
                    ).click()
                    expect(
                        page.locator("#impeller-mesh-inflation_enabled input")
                    ).to_be_checked()
                    expect(
                        page.locator("#impeller-mesh-recombine input")
                    ).to_be_checked()
                    expect(page.locator("#impeller-mesh-pinch_side")).to_contain_text(
                        "Shroud moves; hub fixed"
                    )
                    page.locator("#impeller-mesh-generate").click()
                    page.wait_for_function(
                        "()=>document.getElementById('impeller-mesh-status-text').textContent.includes('Forced validation-test failure')"
                    )
                    page.wait_for_function(
                        "()=>document.querySelector('#impeller-mesh-profile .js-plotly-plot')?.layout?.meta?.section_cells>0"
                    )
                    expect(page.locator("#impeller-mesh-plot-message")).to_contain_text(
                        "2D reference mesh retained"
                    )
                    expect(page.locator("#impeller-mesh-plot-message")).to_contain_text(
                        "3D generation failed"
                    )
                    checks.append(
                        "After a forced 3D failure, the real 2D blade-to-blade mesh remains visible with a separate error"
                    )
                    page.locator("#impeller-mesh-profile").screenshot(
                        path=str(output / "retained_2d.png")
                    )
                    page.locator("#impeller-mesh-meridional").screenshot(
                        path=str(output / "physical_meridional.png")
                    )
                    for index, coordinate in enumerate(
                        ("m_prime", "m", "m_prime_normalized", "m_normalized")
                    ):
                        page.locator("#impeller-mesh-coordinate input").nth(
                            index
                        ).check()
                        page.wait_for_function(
                            "key=>document.querySelector('#impeller-mesh-profile .js-plotly-plot')?.layout?.meta?.coordinate_kind===key",
                            arg=coordinate,
                        )
                    checks.append(
                        "All four coordinate modes work on the retained reference without a volume file"
                    )
                    interfaces = page.evaluate(
                        "document.querySelector('#impeller-mesh-meridional .js-plotly-plot').layout.meta.domain_interfaces"
                    )
                    assert len(interfaces) == 3
                    for interface in interfaces:
                        assert (
                            abs(interface["points"][0][1] - interface["points"][1][1])
                            < 1e-9
                        )
                    checks.append(
                        "Meridional view shows common-radius impeller, interspace and diffuser interfaces"
                    )
                    expect(
                        page.locator("#impeller-mesh-download-button")
                    ).to_be_enabled()
                    expect(page.locator("#impeller-mesh-download-button")).to_have_text(
                        "Download 2D mesh ZIP"
                    )
                    with page.expect_download() as item:
                        page.locator("#impeller-mesh-download-button").click()
                    archive_path = output / "reference_download.zip"
                    item.value.save_as(str(archive_path))
                    with ZipFile(archive_path) as archive:
                        names = set(archive.namelist())
                        assert {
                            "reference_mesh.msh",
                            "reference_mesh.npz",
                            "source_impeller.json",
                        } <= names
                        assert (
                            not {
                                "volume_data.npz",
                                "stator_mesh_3d.msh",
                                "browser_surfaces.json",
                            }
                            & names
                        )
                    checks.append(
                        "Reference ZIP remains downloadable and contains no unavailable 3D mesh files"
                    )
                    page.locator("#impeller-mesh-pinch_ratio").fill("0.9")
                    page.locator("#impeller-mesh-pinch_ratio").press("Tab")
                    expect(
                        page.locator("#impeller-mesh-download-button")
                    ).to_be_disabled()
                    page.wait_for_function(
                        "()=>!document.querySelector('#impeller-mesh-profile .js-plotly-plot')?.layout?.meta?.section_cells"
                    )
                    assert len(submissions) == 1
                    checks.append(
                        "Changing the physical channel invalidates the retained mesh and does not auto-remesh"
                    )
                    assert not errors and not server_errors, (errors, server_errors)
                except Exception:
                    page.screenshot(path=str(output / "failure.png"), full_page=True)
                    raise
                finally:
                    browser.close()
        finally:
            server.shutdown()
            thread.join(timeout=10)
    result = {
        "reference_directory": str(reference_directory),
        "reference_api_seconds": elapsed,
        "reference_summary": manifest["reference_summary"],
        "checks": checks,
        "forced_failure": failure,
        "page_errors": errors,
        "server_errors": server_errors,
    }
    (output / "validation.json").write_text(
        json.dumps(result, indent=2), encoding="utf-8"
    )
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
