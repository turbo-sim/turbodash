"""Exercise continuous Python wall previews, release, and cancellation in Edge."""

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
    from flask import g, request
    from playwright.sync_api import sync_playwright
    from werkzeug.serving import WSGIRequestHandler, make_server
    from turbodash.apps.app_impeller import model
    from turbodash.apps.app_impeller.app import create_app

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output", type=Path,
        default=ROOT / "development/impeller/output/drag_preview",
    )
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    helpers = runpy.run_path(str(ROOT / "tests/browser_impeller_walls.py"))
    checks, page_errors, cases, requests = [], [], [], []
    counters = {"build_impeller": 0, "preview_requests": 0,
                "preview_responses": 0, "active_previews": 0, "max_active_previews": 0}
    settings = {"delay_s": 0.0}
    lock = threading.Lock()
    original_build = model.build_impeller
    started = time.monotonic()
    failure = None

    def snapshot_counts():
        with lock:
            return dict(counters)

    def counted_build(*args, **kwargs):
        with lock:
            counters["build_impeller"] += 1
        return original_build(*args, **kwargs)

    class QuietHandler(WSGIRequestHandler):
        def log_request(self, *args, **kwargs):
            pass

    model.build_impeller = counted_build
    app = create_app()

    @app.server.before_request
    def preview_start():
        if not request.path.endswith("/_impeller_walls/parameter"):
            return
        body = request.get_json(silent=True) or {}
        if not body.get("preview_only"):
            return
        g.drag_preview_started = time.monotonic()
        g.drag_preview_body = body
        with lock:
            counters["preview_requests"] += 1
            counters["active_previews"] += 1
            counters["max_active_previews"] = max(
                counters["max_active_previews"], counters["active_previews"]
            )
            delay = settings["delay_s"]
        if delay:
            time.sleep(delay)

    @app.server.after_request
    def preview_finish(response):
        if hasattr(g, "drag_preview_started"):
            body = g.drag_preview_body
            with lock:
                counters["preview_responses"] += 1
                counters["active_previews"] -= 1
                requests.append({
                    "name": body.get("name"), "index": body.get("index"),
                    "position": body.get("position"), "status": response.status_code,
                    "elapsed_ms": (time.monotonic() - g.drag_preview_started) * 1000,
                })
        return response

    server = make_server(
        "127.0.0.1", 0, app.server, threaded=True, request_handler=QuietHandler,
    )
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        with sync_playwright() as playwright:
            browser = playwright.chromium.launch(
                headless=True, channel="msedge",
                args=["--use-angle=swiftshader", "--enable-unsafe-swiftshader"],
            )
            page = browser.new_page(viewport={"width": 1600, "height": 1250})
            page.set_default_timeout(30000)
            page.on("pageerror", lambda error: page_errors.append(str(error)))
            try:
                def record(message):
                    checks.append(message)
                    print(message, flush=True)

                def settled():
                    helpers["wait_geometry"](page)
                    page.wait_for_selector(
                        "#wall-parameter-handles [data-wall='hub'][data-index='1']"
                    )
                    deadline = time.monotonic() + 5
                    while snapshot_counts()["active_previews"]:
                        assert time.monotonic() < deadline, "A preview did not finish"
                        page.wait_for_timeout(10)

                def field(path):
                    identifier = json.dumps(
                        {"path": path, "type": "impeller-number"}, separators=(",", ":")
                    )
                    return page.locator(f"input[id='{identifier}']")

                def state():
                    return page.evaluate(r"""() => {
                      const d=window.__dragTest;
                      const host=document.querySelector('#impeller-3d-frame')?.contentDocument
                        ?.querySelector('#impeller-viewer');
                      const moves=d.moves.slice();
                      return {
                        revision:window.__impellerDraftRevision ?? 0,
                        accepted:window.__impellerAccepted?.fingerprint,
                        draft:JSON.stringify(window.__impellerDraftState?.config || window.__impellerAccepted?.config),
                        figures:JSON.stringify(window.__impellerFigures),
                        viewer:host?.dataset.fingerprint,
                        commits:d.commits,previewCount:d.previews.length,
                        previewPolylines:document.querySelectorAll('#wall-parameter-handles polyline:not(.wall-control-polygon)').length,
                        moves,
                      };
                    }""")

                def unchanged(before, during):
                    for key in ("revision", "accepted", "draft", "figures", "viewer", "commits"):
                        assert during[key] == before[key], f"{key} changed during dragging"

                def start_drag(index=1, wall="hub"):
                    dot = page.locator(
                        f"#wall-parameter-handles [data-wall='{wall}'][data-index='{index}'] .wall-handle-dot"
                    )
                    dot.scroll_into_view_if_needed()
                    box = dot.bounding_box()
                    point = {"x": box["x"] + box["width"] / 2,
                             "y": box["y"] + box["height"] / 2}
                    hit = page.evaluate(r"""point => {
                      const node=document.elementFromPoint(point.x,point.y)?.closest('[data-kind]');
                      return node?{wall:node.dataset.wall,index:node.dataset.index}:null;
                    }""", point)
                    assert hit == {"wall": wall, "index": str(index)}, hit
                    page.mouse.move(point["x"], point["y"])
                    page.mouse.down()
                    return point

                def move_continuously(point, dx=8, dy=0, steps=64):
                    # Playwright dispatches intermediate real mouse moves on
                    # successive frames; there is no deliberate pause between them.
                    page.mouse.move(point["x"] + dx, point["y"] + dy, steps=steps)

                path = "hub.inlet_tangent_length_m"
                page.goto(f"http://127.0.0.1:{server.server_port}")
                settled()
                field(path).evaluate(r"""node => {
                  for(let parent=node.parentElement;parent;parent=parent.parentElement)
                    if(parent.tagName==='DETAILS') parent.open=true;
                }""")
                page.evaluate(r"""() => {
                  window.__dragTest={commits:0,previews:[],moves:[]};
                  const original=window.dash_clientside.set_props;
                  window.dash_clientside.set_props=function(id,props) {
                    if(id==='wall-commit' && props?.data?.parameter_edit) window.__dragTest.commits++;
                    return original.apply(this,arguments);
                  };
                  const preview=window.__impellerPreviewFields;
                  if(typeof preview!=='function') throw new Error('Missing sidebar preview hook');
                  window.__impellerPreviewFields=function(packet,...args) {
                    if(packet?.config) window.__dragTest.previews.push({
                      at:performance.now(),value:packet.config.hub.inlet_tangent_length_m});
                    return preview.call(this,packet,...args);
                  };
                  document.getElementById('wall-editor-viewport').addEventListener('pointermove',event=>{
                    if(event.buttons===1) window.__dragTest.moves.push(performance.now());
                  },true);
                }""")
                before = state()
                counts_before = snapshot_counts()
                initial_value = float(field(path).input_value())
                point = start_drag()
                move_continuously(point)
                during = state()
                counts_during = snapshot_counts()
                unchanged(before, during)
                assert counts_during["build_impeller"] == counts_before["build_impeller"]
                assert during["previewCount"] >= before["previewCount"] + 3, {
                    "preview_count": during["previewCount"], "counts": counts_during,
                    "move_count": len(during["moves"]),
                }
                assert counts_during["preview_responses"] >= counts_before["preview_responses"] + 3
                assert during["previewPolylines"] >= 2
                dragged_value = float(field(path).input_value())
                assert dragged_value != initial_value, "Sidebar value did not follow Python preview"
                intervals = [b-a for a,b in zip(during["moves"], during["moves"][1:])]
                assert intervals and sorted(intervals)[len(intervals)//2] < 40, intervals
                cases.append({"case": "continuous", "counts_before": counts_before,
                              "counts_during": counts_during, "previews": during["previewCount"],
                              "median_move_interval_ms": sorted(intervals)[len(intervals)//2],
                              "initial_value": initial_value, "preview_value": dragged_value})
                record("Continuous movement updates both Python curves and the sidebar before release")
                record("Dragging leaves draft revision, engineering plots, 3D geometry, and full-build count unchanged")
                page.locator("#impeller-channel-panel").screenshot(
                    path=str(args.output / "during_drag.png")
                )
                page.mouse.up()
                helpers["wait_revision"](page, before["revision"])
                settled()
                after = state()
                counts_after = snapshot_counts()
                assert after["revision"] == before["revision"] + 1
                assert after["commits"] == before["commits"] + 1
                assert counts_after["build_impeller"] == counts_before["build_impeller"] + 1, counts_after
                assert after["accepted"] != before["accepted"]
                assert after["viewer"] == after["accepted"]
                assert after["figures"] != before["figures"]
                cases[-1]["counts_after_release"] = counts_after
                record("Release publishes one wall commit and one revision, rebuilds once, and updates the 3D view")

                # Add real server latency while pointer moves continue. Useful
                # responses from that gesture must still be shown immediately.
                with lock:
                    settings["delay_s"] = 0.12
                before = state()
                counts_before = snapshot_counts()
                original_value = float(field(path).input_value())
                point = start_drag()
                move_continuously(point, dx=6, steps=72)
                during = state()
                unchanged(before, during)
                assert during["previewCount"] >= before["previewCount"] + 3
                assert float(field(path).input_value()) != original_value
                assert snapshot_counts()["build_impeller"] == counts_before["build_impeller"]
                record("Slow Python responses remain visible during continuous movement without preview starvation")
                # Escape with one request still in flight must restore the last
                # committed values, and that stale response cannot restore them.
                page.keyboard.press("Escape")
                page.mouse.up()
                page.wait_for_timeout(300)
                after_cancel = state()
                unchanged(before, after_cancel)
                assert float(field(path).input_value()) == original_value
                assert snapshot_counts()["build_impeller"] == counts_before["build_impeller"]
                assert not page.evaluate("window.__impellerWallPending")
                cases.append({"case": "slow_and_cancel", "counts_before": counts_before,
                              "counts_after": snapshot_counts(),
                              "received_previews": during["previewCount"]-before["previewCount"]})
                record("Escape restores sidebar values and discards in-flight previews without rebuilding")
                with lock:
                    settings["delay_s"] = 0
                assert counters["max_active_previews"] == 1
                assert all(item["status"] == 200 for item in requests), requests
                assert not page_errors, page_errors
                page.mouse.move(15, 15)
                page.locator("#impeller-channel-panel").screenshot(
                    path=str(args.output / "settled.png")
                )
                record("Preview transport stays bounded to one Python request in flight with no browser errors")
            except Exception as error:
                failure = repr(error)
                page.screenshot(path=str(args.output / "failure.png"), full_page=True)
                raise
            finally:
                browser.close()
    finally:
        server.shutdown()
        thread.join(timeout=5)
        server.server_close()
        model.build_impeller = original_build
        report = {"checks": checks, "cases": cases, "counts": snapshot_counts(),
                  "requests": requests, "page_errors": page_errors,
                  "failure": failure, "elapsed_s": time.monotonic()-started}
        (args.output / "validation.json").write_text(
            json.dumps(report, indent=2), encoding="utf-8"
        )
        print(json.dumps({key: value for key, value in report.items() if key != "requests"}, indent=2), flush=True)


if __name__ == "__main__":
    main()
