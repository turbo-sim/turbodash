"""Verify the offline report in an isolated browser; no desktop/UI control."""
import json
from pathlib import Path

from playwright.sync_api import sync_playwright

HERE = Path(__file__).resolve().parent


def main():
    with sync_playwright() as p:
        browser = p.chromium.launch(channel="msedge", headless=True)
        try:
            page = browser.new_page(viewport={"width": 1440, "height": 1050}, device_scale_factor=1)
            errors, external = [], []
            page.on("pageerror", lambda error: errors.append(str(error)))
            page.on("request", lambda request: external.append(request.url) if request.url.startswith(("http://", "https://")) else None)
            page.goto((HERE / "impeller_review_timing.html").as_uri())
            assert page.locator("#function-table tbody tr").count() > 10
            page.locator("#filter").fill("curves_intersect")
            assert page.locator("#function-table tbody tr").count() == 1
            assert "curves_intersect" in page.locator("#function-table tbody").inner_text()
            page.locator("#filter").fill("")
            page.locator("#profile").select_option("preserve")
            assert page.locator("#function-table tbody tr").count() > 10
            page.locator("#scope").select_option("all")
            page.locator("#sort").select_option("self_ms")
            page.locator("#profile").select_option("kernel")
            page.locator("#scope").select_option("project")
            page.locator("#sort").select_option("cumulative_ms")
            broken = page.evaluate("""() => [...document.querySelectorAll('a[href]')].map(a=>a.getAttribute('href')).filter(x=>x.startsWith('#')&&!document.querySelector(x))""")
            assert not broken, broken
            overflow = page.evaluate("document.documentElement.scrollWidth > innerWidth")
            assert not overflow
            page.evaluate("scrollTo(0,0)")
            page.screenshot(path=str(HERE / "report_checked_top.png"))
            page.locator("#api").scroll_into_view_if_needed()
            page.screenshot(path=str(HERE / "report_checked_api.png"))
            page.locator("#web").scroll_into_view_if_needed()
            page.screenshot(path=str(HERE / "report_checked_web.png"))
            page.set_viewport_size({"width": 390, "height": 844})
            page.evaluate("scrollTo(0,0)")
            assert not page.evaluate("document.documentElement.scrollWidth > innerWidth")
            page.screenshot(path=str(HERE / "report_checked_mobile.png"))
            assert not errors, errors
            assert not external, external
            record = {"javascript_errors": errors, "external_requests": external,
                      "desktop_horizontal_overflow": overflow,
                      "filter_sort_profile_switch": "passed", "anchor_targets": "passed",
                      "mobile_horizontal_overflow": False, "browser": browser.version}
            (HERE / "report_checks.json").write_text(json.dumps(record, indent=2), encoding="utf-8")
            print(json.dumps(record))
        finally:
            browser.close()


if __name__ == "__main__":
    main()
