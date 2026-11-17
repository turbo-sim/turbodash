"""Open the standalone report, exercise real Three.js meshes, save visual QA."""

from pathlib import Path
import json
import numpy as np
from PIL import Image
from playwright.sync_api import sync_playwright

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
OUT = ROOT / "build/impeller_cfd_validation/browser"
REPORT = HERE.parent / "impeller_cfd_readiness_validation.html"


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    evidence = {"errors": [], "external_requests": [], "checks": []}
    try:
        with sync_playwright() as p:
            browser = p.chromium.launch(
                channel="msedge",
                headless=True,
                args=[
                    "--use-gl=angle",
                    "--use-angle=swiftshader",
                    "--enable-unsafe-swiftshader",
                ],
            )
            page = browser.new_page(
                viewport={"width": 1720, "height": 1200}, device_scale_factor=1.25
            )
            page.on("pageerror", lambda e: evidence["errors"].append(str(e)))
            page.on(
                "request",
                lambda r: (
                    evidence["external_requests"].append(r.url)
                    if r.url.startswith(("http://", "https://"))
                    else None
                ),
            )
            page.goto(REPORT.as_uri())
            page.wait_for_function(
                'window.meshValidationViews?.length===6 && [...document.querySelectorAll(".mesh-host")].every(h=>h.dataset.rendered==="true")',
                timeout=60000,
            )
            page.screenshot(path=str(OUT / "overview.png"))
            for index, canvas in enumerate(page.locator(".mesh-host canvas").all()):
                filename = OUT / f"mesh_{index}.png"
                canvas.screenshot(path=str(filename))
                pixels = np.asarray(Image.open(filename).convert("RGB"))
                colored = (pixels.max(axis=2) - pixels.min(axis=2) > 20) & (
                    pixels.min(axis=2) < 235
                )
                assert colored.sum() > 1000, f"Blank mesh canvas {index}"
            evidence["checks"].append(
                "All six actual geometry canvases are rendered and nonblank"
            )
            page.locator("#meshes").scroll_into_view_if_needed()
            page.screenshot(path=str(OUT / "meshes.png"))
            before = page.evaluate("window.meshValidationViews[0].scale")
            page.locator(".mesh-host").first.hover()
            page.mouse.wheel(0, -350)
            page.wait_for_function(
                "before=>window.meshValidationViews[0].scale<before", arg=before
            )
            evidence["checks"].append("Wheel zoom changes the actual mesh camera")
            for location in ("0", "2", "1"):
                page.select_option("#section", location)
                assert page.locator(".slice-summary").first.inner_text()
            page.select_option("#metric", "neighbor_volume_ratio")
            page.locator("button.worst").first.click()
            page.locator(".mesh-host").first.screenshot(
                path=str(OUT / "expansion_closeup.png")
            )
            evidence["checks"].append(
                "Hub/middle/shroud, volume-ratio colors and worst-cell zoom work"
            )
            page.set_viewport_size({"width": 430, "height": 932})
            page.evaluate("scrollTo(0,0)")
            assert page.evaluate("document.documentElement.scrollWidth<=innerWidth+2")
            page.screenshot(path=str(OUT / "mobile.png"))
            evidence["checks"].append("The report fits a narrow mobile viewport")
            assert not evidence["errors"], evidence["errors"]
            assert not evidence["external_requests"], evidence["external_requests"]
            evidence["checks"].append(
                "The standalone file loads without external requests or browser errors"
            )
            browser.close()
    finally:
        (OUT / "verification.json").write_text(
            json.dumps(evidence, indent=2), encoding="utf-8"
        )
    print(json.dumps(evidence, indent=2))


if __name__ == "__main__":
    main()
