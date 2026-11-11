"""Inspect the offline API benchmark report in an isolated headless browser."""
import json
from pathlib import Path

from playwright.sync_api import sync_playwright

HERE = Path(__file__).resolve().parent


def main():
    screenshots = HERE / "output/report_qa"
    screenshots.mkdir(parents=True, exist_ok=True)
    with sync_playwright() as p:
        browser = p.chromium.launch(channel="msedge", headless=True)
        try:
            page = browser.new_page(viewport={"width": 1440, "height": 1080})
            errors, external = [], []
            page.on("pageerror", lambda error: errors.append(str(error)))
            page.on("request", lambda request: external.append(request.url)
                    if request.url.startswith(("http://", "https://")) else None)
            page.goto((HERE / "api_benchmark.html").as_uri())
            assert page.locator("table").count() >= 8
            assert "Geometry equivalence" in page.locator("body").inner_text()
            page.screenshot(path=str(screenshots / "top.png"))
            desktop_overflow = page.evaluate("document.documentElement.scrollWidth>innerWidth")
            page.get_by_role("heading", name="Geometry equivalence").scroll_into_view_if_needed()
            page.screenshot(path=str(screenshots / "verification.png"))
            first = page.locator("details").first
            first.locator("summary").click()
            assert first.get_attribute("open") is not None
            local_links = page.locator("a[href]").evaluate_all("nodes=>nodes.map(n=>n.getAttribute('href'))")
            missing = [link for link in local_links if not link.startswith("#") and not (HERE / link).is_file()]
            assert not missing, missing
            page.set_viewport_size({"width": 390, "height": 844})
            page.evaluate("scrollTo(0,0)")
            page.screenshot(path=str(screenshots / "mobile.png"))
            mobile_overflow = page.evaluate("document.documentElement.scrollWidth>innerWidth")
            offending = page.evaluate("""[...document.querySelectorAll('body *')].filter(n=>n.getBoundingClientRect().right>innerWidth+1).slice(0,12).map(n=>({tag:n.tagName,width:n.getBoundingClientRect().width,text:n.textContent.slice(0,60)}))""")
            record = {"javascript_errors": errors, "external_requests": external,
                      "desktop_overflow": desktop_overflow, "mobile_overflow": mobile_overflow,
                      "missing_local_links": missing, "details_expand": "passed",
                      "browser": browser.version, "overflow_elements": offending}
            (HERE / "report_checks.json").write_text(json.dumps(record, indent=2), encoding="utf-8")
            print(json.dumps(record))
            assert not errors and not external and not desktop_overflow and not mobile_overflow
        finally:
            browser.close()


if __name__ == "__main__":
    main()
