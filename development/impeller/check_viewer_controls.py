"""Check impeller projection/display controls in an isolated headless Edge.

Starts and stops its own temporary local viewer server. No user browser or
running app is controlled. Artifacts are saved under output/viewer_controls/.
"""

import json
from pathlib import Path
import sys
import threading

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from flask import Flask, Response
from playwright.sync_api import sync_playwright
from werkzeug.serving import make_server, WSGIRequestHandler
from turbodash.apps.app_impeller import viewer, model


def main():
    output = Path(__file__).parent / "output/viewer_controls"
    output.mkdir(parents=True, exist_ok=True)
    geometry = model.validate_config(model.default_config())
    packet = viewer.payload(geometry, disk=geometry._app_disk)
    html = viewer._frame_html().replace(
        "window.impellerReport=null;",
        "window.impellerReport=" + json.dumps(packet) + ";",
    )
    app = Flask(__name__)
    app.add_url_rule("/", view_func=lambda: Response(html, mimetype="text/html"))

    class Quiet(WSGIRequestHandler):
        def log_request(self, *args, **kwargs):
            pass

    server = make_server("127.0.0.1", 0, app, threaded=True, request_handler=Quiet)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        with sync_playwright() as p:
            browser = p.chromium.launch(
                headless=True,
                channel="msedge",
                args=["--use-angle=swiftshader", "--enable-unsafe-swiftshader"],
            )
            page = browser.new_page(viewport={"width": 1200, "height": 700})
            errors = []
            page.on("pageerror", lambda e: errors.append(str(e)))
            page.goto(f"http://127.0.0.1:{server.server_port}/")
            page.wait_for_function(
                "window.impellerViewer && document.getElementById('impeller-viewer').dataset.ready==='true'"
            )
            result = page.evaluate("""async () => {
              const v=window.impellerViewer, original=v.camera.position.toArray();
              const expected={
                '+xy':{dir:[0,0,1],up:[0,1,0],horizontal:[1,0,0]},
                '-xy':{dir:[0,0,-1],up:[0,1,0],horizontal:[1,0,0]},
                '+yz':{dir:[1,0,0],up:[0,0,1],horizontal:[0,1,0]},
                '-yz':{dir:[-1,0,0],up:[0,0,1],horizontal:[0,1,0]},
                '+zx':{dir:[0,1,0],up:[1,0,0],horizontal:[0,0,1]},
                '-zx':{dir:[0,-1,0],up:[1,0,0],horizontal:[0,0,1]},
              };
              const check=(condition,message)=>{if(!condition)throw Error(message);};
              for(const [mode,axes] of Object.entries(expected)) {
                document.getElementById('camera-view').value=mode;
                document.getElementById('camera-view').dispatchEvent(new Event('change'));
                check(v.camera.isOrthographicCamera,'Planar camera must be orthographic');
                check(v.controls.noRotate,'Planar view must lock rotation');
                const direction=v.camera.position.clone().sub(v.controls.target).normalize().toArray();
                check(direction.every((x,i)=>Math.abs(x-axes.dir[i])<1e-12),'Wrong planar direction');
                check(v.camera.up.toArray().every((x,i)=>Math.abs(x-axes.up[i])<1e-12),'Wrong planar up');
                const landmark=v.controls.target.clone();
                for(let i=0;i<3;i++) landmark.setComponent(i,landmark.getComponent(i)+axes.horizontal[i]);
                check(Math.sign(landmark.project(v.camera).x)===(mode[0]==='+'?1:-1),'Opposite view did not reverse horizontal orientation');
              }
              for(const alias of ['xy','yz','zx']) {
                v.setViewMode(alias);check(v.viewMode==='+'+alias,'Unsigned view alias changed direction');
              }
              v.setViewMode('-zx');
              const input=(id,value)=>{const e=document.getElementById(id);if(e.type==='checkbox')e.checked=value;else e.value=value;e.dispatchEvent(new Event('input'));};
              input('blade-color','#ab4523');input('disk-color','#c2ccdd');input('shroud-color','#12ab34');input('background-color','#f6f5f2');
              input('blade-opacity','.55');input('disk-opacity','.35');input('shroud-opacity','.23');
              input('show-sample-grid',true);input('show-sample-points',true);input('show-edges',true);input('blade-mode','single');
              input('sample-grid-color','#123456');input('sample-point-color','#654321');input('sample-point-size','5');
              check(v.sampleGridGroup.visible&&v.samplePointGroup.visible,'Sampling overlays not visible');
              check(v.sampleGridGroup.children.filter(x=>x.visible).length===1,'Single selection must apply to grid');
              check(v.samplePointGroup.children[0].material.size===5,'Point size not applied');
              const normal=v.bladeGroup.children[0].geometry.getAttribute('normal'), position=v.bladeGroup.children[0].geometry.getAttribute('position');
              const groups=new Map();
              for(let i=0;i<position.count;i++) {
                const key=[position.getX(i),position.getY(i),position.getZ(i)].join(',');
                const normals=groups.get(key)||[];
                normals.push([normal.getX(i),normal.getY(i),normal.getZ(i)]);groups.set(key,normals);
              }
              const creases=[...groups.values()].filter(ns=>ns.length>1&&ns.some(n=>Math.abs(n.reduce((s,x,i)=>s+x*ns[0][i],0))<.7));
              check(creases.length>20,'Blade cap crease normals are not distinct');
              v.camera.zoom=1.6;v.camera.updateProjectionMatrix();
              const camera=v.camera, positionBefore=v.camera.position.toArray(), target=v.controls.target.toArray();
              v.updateGeometry({...window.impellerReport,fingerprint:'changed-probe'});
              check(v.camera===camera&&v.camera.zoom===1.6,'Geometry update reset planar camera');
              check(v.viewMode==='-zx','Geometry update changed signed projection');
              check(v.camera.position.toArray().every((x,i)=>x===positionBefore[i]),'Geometry update moved camera');
              check(v.controls.target.toArray().every((x,i)=>x===target[i]),'Geometry update moved target');
              check(v.bladeGroup.children[0].material.color.getHexString()==='ab4523','Blade color not persistent');
              check(v.disk.material.opacity===.35&&v.shroud.material.opacity===.23,'Opacity not persistent');
              check(v.samplePointGroup.visible&&v.samplePointGroup.children[0].material.size===5,'Sample settings not persistent');
              input('show-blades',false);check(!v.bladeGroup.visible,'Blade visibility not applied');input('show-blades',true);
              v.setViewMode('3d');check(v.camera.isPerspectiveCamera,'3D camera must be perspective');
              check(v.camera.position.toArray().every((x,i)=>Math.abs(x-original[i])<1e-12),'3D camera not restored');
              await new Promise(resolve=>requestAnimationFrame(()=>requestAnimationFrame(resolve)));
              return {signed_views:Object.keys(expected),cap_crease_vertices:creases.length,grid_lines:v.sampleGridGroup.children[0].geometry.index.count/2,points:v.samplePointGroup.children[0].geometry.getAttribute('position').count};
            }""")
            page.screenshot(path=str(output / "viewer_controls.png"))
            assert not errors, errors
            result["page_errors"] = errors
            result["browser"] = browser.version
            result["checks"] = [
                "six signed orthographic XY/YZ/ZX projections and axis directions",
                "opposite views reverse horizontal orientation with stable up axis",
                "unsigned projection aliases retain their original viewing direction",
                "locked planar rotation",
                "3D camera restoration",
                "native color pickers and opacity",
                "structured sample-grid and sampled-point overlays",
                "single blade overlay visibility",
                "distinct sharp cap normals",
                "camera zoom and display settings survive geometry refresh",
            ]
            (output / "viewer_controls.json").write_text(
                json.dumps(result, indent=2), encoding="utf-8"
            )
            print(json.dumps(result))
            browser.close()
    finally:
        server.shutdown()
        thread.join(timeout=10)


if __name__ == "__main__":
    main()
