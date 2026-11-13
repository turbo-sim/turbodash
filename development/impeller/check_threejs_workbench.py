"""Live Three.js workbench audit: projections, buffers and Python-backed handles."""

import json
from pathlib import Path
import sys
import time
from playwright.sync_api import sync_playwright

ROOT = Path(__file__).resolve().parents[2]
OUTPUT = ROOT / "development/impeller/output/threejs_workbench"
OUTPUT.mkdir(parents=True, exist_ok=True)


def main(url="http://127.0.0.1:8052/"):
    checks = []
    errors = []
    calls = {"geometry": 0}
    started = time.monotonic()
    with sync_playwright() as pw:
        browser = pw.chromium.launch(
            channel="msedge",
            headless=True,
            args=["--use-angle=swiftshader", "--enable-unsafe-swiftshader"],
        )
        page = browser.new_page(
            viewport={"width": 1600, "height": 1100}, device_scale_factor=1
        )
        page.on("pageerror", lambda error: errors.append(str(error)))

        def request(req):
            if req.method == "POST" and "_dash-update-component" in req.url:
                data = req.post_data_json
                if data and data.get("output") == "impeller-evaluation.data":
                    calls["geometry"] += 1

        page.on("request", request)

        def check(text):
            checks.append(text)
            print(text, flush=True)

        def settle():
            page.wait_for_function(
                "window.__impellerAccepted && window.__impellerAccepted.revision === (window.__impellerDraftState?.revision ?? window.__impellerAccepted.revision) && !window.__impellerWallPending",
                timeout=30000,
            )

        def accepted():
            return page.evaluate("window.__impellerAccepted.config")

        def value(js):
            return page.evaluate(js)

        def setprop(identifier, val):
            page.evaluate(
                "([id,value])=>window.dash_clientside.set_props(id,{value})",
                [identifier, val],
            )

        def waitrevision(old):
            page.wait_for_function(
                "(old)=>window.__impellerAccepted.revision>old", arg=old, timeout=30000
            )
            settle()

        def family(identifier, family, group, section=0):
            old = value("window.__impellerAccepted.revision")
            setprop(identifier, family)
            page.wait_for_function(
                "([group,family,index])=>window.__impellerAccepted.config.sections.at(index)[group].family===family",
                arg=[group, family, section],
                timeout=30000,
            )
            settle()

        def drag(kind, selector, dx, dy, button="left"):
            node = page.locator(f"#impeller-{kind}-plot " + selector).last
            node.scroll_into_view_if_needed()
            box = node.bounding_box()
            assert box
            old = value("window.__impellerAccepted.revision")
            before = calls["geometry"]
            page.mouse.move(box["x"] + box["width"] / 2, box["y"] + box["height"] / 2)
            page.mouse.down(button=button)
            page.mouse.move(
                box["x"] + box["width"] / 2 + dx,
                box["y"] + box["height"] / 2 + dy,
                steps=24,
            )
            page.wait_for_timeout(350)
            state = "angles" if kind == "angle" else "thickness"
            assert (
                value("window.__impellerAccepted.revision") == old
            ), "Full geometry changed during dragging"
            assert calls["geometry"] == before, "Geometry request during curve preview"
            assert (
                value(
                    f"window.__impellerGeometryPlots.plots.{state}.data.handles.length"
                )
                > 0
            )
            page.mouse.up(button=button)
            waitrevision(old)
            page.wait_for_function(
                '(kind)=>!window.__impellerGeometryPlots.plots[kind] || !window[ kind==="angles" ? "__impellerMetalAngleEditing":"__impellerThicknessEditing"].pending',
                arg=state,
                timeout=30000,
            )
            assert calls["geometry"] == before + 1, (calls, before)

        failure = None
        try:
            page.goto(url, wait_until="networkidle")
            page.wait_for_function(
                "window.ImpellerGeometryPlot && Object.keys(window.__impellerGeometryPlots.plots).length===3 && window.__impellerAccepted"
            )
            settle()
            page.wait_for_timeout(250)
            assert (
                page.locator("#impeller-engineering-grid .js-plotly-plot").count() == 0
            )
            assert (
                page.locator(
                    "#impeller-engineering-grid canvas.impeller-three-canvas"
                ).count()
                == 4
            )
            check("All four geometry plots use Three.js with zero Plotly graph nodes")
            before = calls["geometry"]
            fingerprint = value("window.__impellerAccepted.fingerprint")
            views = ["conformal", "local_circumference", "xy", "yz", "zx"]
            for view in views:
                setprop("impeller-profile-view", view)
                page.wait_for_function(
                    "(view)=>window.__impellerGeometryPlots.options.profileView===view",
                    arg=view,
                )
                for count in (1, 5):
                    setprop("impeller-profile-blades", count)
                    page.wait_for_function(
                        "(count)=>window.__impellerGeometryPlots.options.bladeCount===count",
                        arg=count,
                    )
                    page.wait_for_timeout(80)
                    assert (
                        value(
                            "window.__impellerGeometryPlots.plots.profiles.data.curves.length"
                        )
                        == count
                    )
                page.locator("#impeller-profile-plot").screenshot(
                    path=str(OUTPUT / f"view_{view}.png")
                )
            assert (
                calls["geometry"] == before
                and value("window.__impellerAccepted.fingerprint") == fingerprint
            )
            check(
                "Five blade views and displayed-blade count switch without geometry evaluation"
            )
            beforeuuids = value(
                "window.__impellerGeometryPlots.plots.angles.content.children.map(o=>o.geometry.uuid)"
            )
            page.evaluate(
                "()=>{const p=window.__impellerGeometryPlots.plots.angles;p.setViewBounds(p.bounds.map(point=>point.map(v=>v*.98)))}"
            )
            page.wait_for_timeout(100)
            assert (
                value(
                    "window.__impellerGeometryPlots.plots.angles.content.children.map(o=>o.geometry.uuid)"
                )
                == beforeuuids
            )
            check("Camera updates preserve the plot GPU geometries")
            family("impeller-thickness-family", "denton", "thickness")
            initial = accepted()
            peak = '.impeller-three-handle[data-section="hub"][data-kind="peak"]'
            drag("thickness", peak, 25, -20)
            now = accepted()
            assert (
                now["sections"][0]["thickness"]["maximum_thickness_m"]
                != initial["sections"][0]["thickness"]["maximum_thickness_m"]
            )
            assert (
                now["sections"][0]["thickness"]["maximum_thickness_location"]
                == initial["sections"][0]["thickness"]["maximum_thickness_location"]
            )
            assert (
                now["sections"][-1]["thickness"] == initial["sections"][-1]["thickness"]
            )
            before = now
            drag("thickness", peak, 20, -15, "right")
            now = accepted()
            assert (
                now["sections"][0]["thickness"]["maximum_thickness_location"]
                != before["sections"][0]["thickness"]["maximum_thickness_location"]
            )
            assert (
                now["sections"][0]["thickness"]["maximum_thickness_m"]
                == before["sections"][0]["thickness"]["maximum_thickness_m"]
            )
            check(
                "Denton peak left-drag changes thickness and right-drag changes location independently; release rebuilds once"
            )
            assert (
                page.locator(
                    '#impeller-thickness-plot .impeller-three-handle[data-section="hub"]'
                ).count()
                >= 7
            )
            check("Denton shaping handles stay visible with sidebar linkage")
            setprop("impeller-thickness-mixed-families", ["independent"])
            page.wait_for_function(
                "document.querySelector('#impeller-thickness-mixed-families input').checked"
            )
            family("impeller-thickness-family", "naca", "thickness")
            assert (
                accepted()["sections"][-1]["thickness"].get("family", "denton")
                == "denton"
            )
            assert (
                page.locator(
                    '#impeller-thickness-plot .impeller-three-handle[data-section="hub"]'
                ).count()
                == 3
            )
            old = accepted()
            drag(
                "thickness",
                '.impeller-three-handle[data-section="hub"][data-kind="trailing"]',
                0,
                -7,
                "right",
            )
            now = accepted()
            assert (
                now["sections"][0]["thickness"]["trailing_edge_wedge_angle_deg"]
                != old["sections"][0]["thickness"]["trailing_edge_wedge_angle_deg"]
            )
            check(
                "Existing Turbodash modified NACA uses independent hub selection and exposes the wedge gesture"
            )
            old = value("window.__impellerAccepted.revision")
            setprop("impeller-thickness-specification", "normalized")
            waitrevision(old)
            assert (
                accepted()["sections"][0]["thickness"]["specification"] == "normalized"
            )
            old = accepted()
            drag("thickness", peak, 0, -12)
            now = accepted()
            assert (
                now["sections"][0]["thickness"]["maximum_thickness_ratio"]
                != old["sections"][0]["thickness"]["maximum_thickness_ratio"]
            )
            check(
                "Thickness handles update normalized meridional-length inputs through Python"
            )
            setprop("impeller-angle-mixed-families", ["independent"])
            page.wait_for_function(
                "document.querySelector('#impeller-angle-mixed-families input').checked"
            )
            family("impeller-metal-angle-family", "quartic_bezier", "camberline")
            assert (
                accepted()["sections"][-1]["camberline"].get("family", "turning")
                == "turning"
            )
            old = accepted()
            drag(
                "angle",
                '.impeller-three-handle[data-section="hub"][data-kind="endpoint"]',
                0,
                -10,
            )
            now = accepted()
            assert now["sections"][0]["camberline"] != old["sections"][0]["camberline"]
            assert (
                now["sections"][-1]["camberline"] == old["sections"][-1]["camberline"]
            )
            check("Angle handles retain Python previews and independent section laws")
            for kind in ("angle", "thickness"):
                before = calls["geometry"]
                setprop(f"impeller-{kind}-coordinate", "m")
                page.wait_for_timeout(150)
                name = "angles" if kind == "angle" else kind
                assert (
                    value(f"window.__impellerGeometryPlots.plots.{name}.data.xLabel")
                    == "Meridional distance [mm]"
                )
                assert calls["geometry"] == before
            check(
                "Distribution coordinate changes preserve geometry and fit the new displayed units"
            )
            page.set_viewport_size({"width": 430, "height": 930})
            page.wait_for_timeout(200)
            assert value("document.documentElement.scrollWidth<=window.innerWidth")
            page.screenshot(path=str(OUTPUT / "mobile.png"), full_page=True)
            check("Three.js plots and controls fit the mobile viewport")
            assert not errors, errors
        except Exception as error:
            failure = str(error)
            print(
                page.evaluate(
                    '({revision:window.__impellerAccepted?.revision,draft:window.__impellerDraftState?.revision,pending:!!window.__impellerThicknessEditing?.pending,previews:window.__impellerThicknessEditing?.previews,commits:window.__impellerThicknessEditing?.commits,status:document.getElementById("impeller-error")?.innerText})'
                )
            )
            page.screenshot(path=str(OUTPUT / "failure.png"), full_page=True)
            raise
        finally:
            report = dict(
                failure=failure,
                checks=checks,
                errors=errors,
                counts=calls,
                elapsed_s=time.monotonic() - started,
            )
            (OUTPUT / "validation.json").write_text(
                json.dumps(report, indent=2), encoding="utf-8"
            )
            browser.close()
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "http://127.0.0.1:8052/")
