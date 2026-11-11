"""Read-only app CPU attribution using a fresh, isolated headless browser.

Creates diagnostic artifacts only; the application is instrumented in memory.
Run from repository root with .venv/Scripts/python.exe.
"""
from collections import defaultdict
import json
from pathlib import Path
import sys
import threading

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))
from profile_app import INSTALL
from playwright.sync_api import sync_playwright
from werkzeug.serving import make_server, WSGIRequestHandler
from turbodash.apps.app_impeller.app import create_app


def main():
    class Quiet(WSGIRequestHandler):
        def log_request(self, *a, **kw):
            pass

    app = create_app()
    server = make_server("127.0.0.1", 0, app.server, threaded=True, request_handler=Quiet)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    result = {}
    try:
        with sync_playwright() as p:
            browser = p.chromium.launch(headless=True, channel="msedge", args=["--use-angle=swiftshader", "--enable-unsafe-swiftshader"])
            try:
                page = browser.new_page(viewport={"width": 1440, "height": 1000})
                page.set_default_timeout(90000)
                page.goto(f"http://127.0.0.1:{server.server_port}")
                page.wait_for_function("""() => document.getElementById('impeller-status')?.textContent==='Geometry up to date'
                  && document.querySelector('#impeller-angle-plot .js-plotly-plot')?.data?.length===2
                  && !document.getElementById('wall-apply')?.disabled
                  && document.getElementById('impeller-3d-frame')?.contentWindow.impellerReport?.fingerprint""")
                page.evaluate(INSTALL)
                box = page.locator('[data-parameter="sections.0.camberline.inlet_metal_angle_deg"] input[type=number]')
                if not box.is_visible():
                    page.locator('[data-parameter="sections.0.camberline.inlet_metal_angle_deg"]').locator('xpath=ancestor::details[1]').locator(':scope > summary').click()
                box.fill('-33')
                box.press('Tab')
                page.wait_for_function('window.__appProfile.active?.complete>0')
                previous = page.evaluate('window.__appProfile.active.revision')
                cdp = page.context.new_cdp_session(page)
                cdp.send('Debugger.enable')
                cdp.send('Profiler.enable')
                cdp.send('Profiler.setSamplingInterval', {'interval': 1000})
                before = page.evaluate('performance.now()')
                cdp.send('Profiler.start')
                after = page.evaluate('performance.now()')
                box.fill('-32.64557397044923')
                box.press('Tab')
                page.wait_for_function('previous=>window.__appProfile.active?.revision>previous && window.__appProfile.active?.complete>0', arg=previous)
                cpu = cdp.send('Profiler.stop')['profile']
                trace = page.evaluate('JSON.parse(JSON.stringify(window.__appProfile.active))')
                # This CPU-only run does not install Flask timing headers.
                for request in trace['requests']:
                    for key in ('server_ms', 'stages', 'output'):
                        request.pop(key, None)
                nodes = {n['id']: n for n in cpu['nodes']}
                parents = {child: n['id'] for n in cpu['nodes'] for child in n.get('children', [])}
                # Pair CDP profile start with bracketed page performance.now().
                anchor = (before+after)/2
                begin = trace['editReturn']-anchor
                end = min(r['start'] for r in trace['requests'])-anchor
                self_times = defaultdict(float)
                inclusive = defaultdict(float)
                sampled_time = 0
                delta = 0
                for node_id, dt in zip(cpu['samples'], cpu['timeDeltas']):
                    delta += dt/1000
                    if begin <= delta <= end:
                        sampled_time += dt/1000
                        self_times[node_id] += dt/1000
                        current = node_id
                        while current in nodes:
                            inclusive[current] += dt/1000
                            current = parents.get(current)

                def entry(node_id, milliseconds):
                    frame = nodes[node_id]['callFrame']
                    return {'node': node_id, 'ms': milliseconds, **frame}

                result = {
                    'method': 'One profiled committed inlet edit after a warm-up, production Dash JS bundle, 1 ms CDP sampling; absolute timing is perturbed by CPU profiling.',
                    'browser': browser.version, 'anchor_uncertainty_ms': (after-before)/2,
                    'trace': trace, 'prefetch_sampled_ms': sampled_time,
                    'top_self': [entry(n,t) for n,t in sorted(self_times.items(), key=lambda x:-x[1])[:20]],
                    'top_inclusive': [entry(n,t) for n,t in sorted(inclusive.items(), key=lambda x:-x[1])[:30]],
                }
                scripts = {}
                for item in result['top_self'][:12]:
                    script_id = item['scriptId']
                    if script_id and script_id not in scripts:
                        try:
                            scripts[script_id] = cdp.send('Debugger.getScriptSource', {'scriptId': script_id})['scriptSource']
                        except Exception:
                            pass
                    source = scripts.get(script_id, '')
                    lines = source.splitlines()
                    if 0 <= item['lineNumber'] < len(lines):
                        column = item['columnNumber']
                        item['source_near_function'] = lines[item['lineNumber']][max(0,column-80):column+500]
                result['store_summary'] = page.evaluate("""() => {const s=window.store.getState();return {history:s.history.past.length,layout_bytes:JSON.stringify(s.layout).length,input_count:document.querySelectorAll('[data-parameter]').length};}""")
                output = Path(__file__).with_name('cpu_profile_findings.json')
                output.write_text(json.dumps(result, indent=2)+'\n', encoding='utf-8')
                Path(__file__).with_name('app_client.cpuprofile').write_text(json.dumps(cpu), encoding='utf-8')
                print(json.dumps(result, indent=2), flush=True)
            finally:
                browser.close()
    finally:
        server.shutdown()
        thread.join(timeout=10)


if __name__ == '__main__':
    main()
