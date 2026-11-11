"""Render and inspect the offline timing report in isolated headless Edge."""

import json
from pathlib import Path


def main():
    from playwright.sync_api import sync_playwright

    here = Path(__file__).resolve().parent
    errors, remote = [], []
    with sync_playwright() as p:
        browser = p.chromium.launch(headless=True, channel="msedge")
        try:
            page = browser.new_page(viewport={"width": 1440, "height": 1000})
            page.on("pageerror", lambda error: errors.append(str(error)))
            page.on(
                "request",
                lambda request: (
                    remote.append(request.url)
                    if request.url.startswith(("http:", "https:"))
                    else None
                ),
            )
            page.goto((here / "app_timing.html").as_uri())
            assert page.title() == "Impeller app refresh timing"
            assert page.locator(".bar-group").count() == 4
            assert page.locator("table").count() == 5
            for details in page.locator("details").all():
                details.locator("summary").click()
                assert details.get_attribute("open") is not None
            page.screenshot(path=str(here / "report_checked.png"), full_page=True)
            page.set_viewport_size({"width": 390, "height": 844})
            assert page.evaluate("document.documentElement.scrollWidth<=innerWidth")
            page.screenshot(path=str(here / "report_mobile.png"), full_page=True)
            assert not errors, errors
            assert not remote, remote
            (here / "report_checks.json").write_text(
                json.dumps(
                    {
                        "browser": browser.version,
                        "checks": [
                            "offline load",
                            "four timing comparisons",
                            "expandable stage tables",
                            "mobile fit",
                        ],
                        "page_errors": errors,
                        "remote_requests": remote,
                    },
                    indent=2,
                )
                + "\n",
                encoding="utf-8",
            )
        finally:
            browser.close()


if __name__ == "__main__":
    main()
