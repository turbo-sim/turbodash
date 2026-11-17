"""Verify the standalone 3D splitter report against its saved native arrays.

Generate development/meshing_controls/splitter_3d/run_prototype.py first.
Screenshots and evidence are written only under ignored build/.
"""
from __future__ import annotations

import argparse
import base64
import hashlib
import json
from pathlib import Path
import re
import shutil

import numpy as np
from playwright.sync_api import sync_playwright

ROOT = next(p for p in Path(__file__).resolve().parents if (p / "pyproject.toml").is_file() and (p / "turbodash").is_dir())
OUTPUT = ROOT / "build/splitter_volume_report_qa"
REPORT = ROOT / "development/meshing_controls/impeller_main_blade_splitter_volume.html"
DATA = ROOT / "development/meshing_controls/splitter_3d/data"


def _unpack(value, dtype):
    return np.frombuffer(base64.b64decode(value), dtype=dtype)


def verify_native(payload, directory):
    with np.load(directory / "volume_data.npz", allow_pickle=False) as saved:
        xyz = saved["xyz_sections"].copy()
        spans = saved["span_fractions"].copy()
    with np.load(directory / "reference_section.npz", allow_pickle=False) as saved:
        cells = {int(k[6:]): saved[k].copy() for k in saved.files if k.startswith("cells_")}
        bounds = {k[9:]: saved[k].copy() for k in saved.files if k.startswith("boundary_")}
    cells = dict(sorted(cells.items()))
    # Establish that the saved stations really are the native volume nodes and
    # swept cells, rather than a separate visualization-only geometry.
    with np.load(directory / "volume_mesh.npz", allow_pickle=False) as saved:
        np.testing.assert_array_equal(xyz.reshape(-1,3),saved["xyz"])
        for kind,block in cells.items():
            volume_kind=6 if kind==2 else 5
            lower=np.tile(block,(len(spans)-1,1))+np.repeat(np.arange(len(spans)-1)*xyz.shape[1],len(block))[:,None]
            np.testing.assert_array_equal(np.concatenate((lower,lower+xyz.shape[1]),axis=1),saved[f"cells_{volume_kind}"])
    polygons = [cell for block in cells.values() for cell in block]
    np.testing.assert_array_equal(_unpack(payload["xyz"], "<f8"), xyz.ravel())
    np.testing.assert_array_equal(payload["span_fractions"], spans)
    np.testing.assert_array_equal(_unpack(payload["indices"], "<u4"), np.concatenate(polygons))
    np.testing.assert_array_equal(_unpack(payload["offsets"], "<u4"), np.r_[0, np.cumsum([len(c) for c in polygons])])
    assert set(bounds) == set(payload["boundaries"])
    for name, edges in bounds.items():
        np.testing.assert_array_equal(_unpack(payload["boundaries"][name]["edges"], "<u4"), edges.ravel())
        owners={}
        for cell_id,polygon in enumerate(polygons):
            for a,b in zip(polygon,np.roll(polygon,-1)):
                owners.setdefault(tuple(sorted((int(a),int(b)))),[]).append(cell_id)
        wanted=[owners[tuple(sorted(map(int,edge)))][0] for edge in edges]
        np.testing.assert_array_equal(_unpack(payload["boundaries"][name]["owners"], "<u4"), wanted)
    with np.load(directory / "volume_quality.npz", allow_pickle=False) as saved:
        for name, packed in payload["quality"].items():
            expected = []
            for kind, block in cells.items():
                volume_kind = 6 if kind == 2 else 5
                expected.append(saved[f"{name}_{volume_kind}"].reshape(len(spans)-1, len(block)))
            np.testing.assert_array_equal(_unpack(packed, "<f4"), np.concatenate(expected, axis=1).astype("<f4").ravel())
    return {"span_stations": len(spans), "reference_cells": len(polygons),
            "volume_cells": (len(spans)-1)*len(polygons),
            "native_volume_coordinates_and_connectivity_match": True,
            "xyz_sha256": hashlib.sha256(xyz.astype("<f8").tobytes()).hexdigest(),
            "named_reference_boundaries": list(bounds)}


MEASURE = r'''() => {
 const v=splitterVolumeReport.view,c=v.renderer.domElement,r=c.getBoundingClientRect(),h=v.host.getBoundingClientRect(),gl=v.renderer.getContext();
 const pixels=new Uint8Array(gl.drawingBufferWidth*gl.drawingBufferHeight*4);gl.readPixels(0,0,gl.drawingBufferWidth,gl.drawingBufferHeight,gl.RGBA,gl.UNSIGNED_BYTE,pixels);
 let coloured=0;for(let i=0;i<pixels.length;i+=4)if(pixels[i]<249||pixels[i+1]<249||pixels[i+2]<249)coloured++;
 return {canvas:[r.x,r.y,r.width,r.height],host:[h.x,h.y,h.width,h.height],
 logical:[v.w,v.h],buffer:[gl.drawingBufferWidth,gl.drawingBufferHeight],ratio:v.renderer.getPixelRatio(),dpr:devicePixelRatio,
 viewport:[...gl.getParameter(gl.VIEWPORT)],coloured,contextLost:gl.isContextLost(),textures:v.renderer.info.memory.textures,
 renderTriangles:v.renderer.info.render.triangles,state:splitterVolumeReport.getState()};
}'''


def assert_measurement(value):
    # Border thickness is excluded from clientWidth/clientHeight.
    assert max(abs(a-b) for a,b in zip(value["canvas"][:2], value["host"][:2])) <= 1.1, value
    assert max(abs(a-b) for a,b in zip(value["canvas"][2:], value["logical"])) < .2, value
    assert max(abs(a-b*value["ratio"]) for a,b in zip(value["buffer"], value["logical"])) <= 1.1, value
    assert abs(value["ratio"]-value["dpr"]) < 1e-6, value
    assert max(abs(a-b) for a,b in zip(value["viewport"],[0,0,*value["buffer"]])) <= 1, value
    assert value["coloured"] > 500, value
    assert not value["contextLost"] and value["textures"] == 0, value
    assert value["renderTriangles"] > 100, value


def check_section_gpu(page, station):
    """Every section triangle must contain exactly the native node positions."""
    result = page.evaluate(r'''station => {
      const api=splitterVolumeReport,v=api.view,d=api.data,values=v.section.mesh.geometry.attributes.position.array;
      let at=0,error=0;for(let cell=0;cell<d.ncell;cell++){
       const nodes=api.indices.subarray(api.offsets[cell],api.offsets[cell+1]);
       for(let j=1;j<nodes.length-1;j++)for(const n of[nodes[0],nodes[j],nodes[j+1]])for(let a=0;a<3;a++){
        const expected=Math.fround(api.xyz[(station*d.nnode+n)*3+a]-v.origin[a]);error=Math.max(error,Math.abs(expected-values[at++]));
       }
      }
      return {error,consumed:at,length:values.length,triangles:v.section.mesh.geometry.attributes.position.count/3};
    }''', station)
    assert result["error"] == 0 and result["consumed"] == result["length"], result
    return result


def check_patch_gpu(page):
    measured=page.evaluate(r'''() => {
      const api=splitterVolumeReport,v=api.view,result={};
      for(const[name,patch]of Object.entries(v.patches)){
        const fill=patch.mesh.geometry.attributes.position.array,edges=patch.edges.geometry.attributes.position.array;let at=0,et=0,error=0;
        function compare(node,station,values,index){let local=0;for(let a=0;a<3;a++){const expected=Math.fround(api.xyz[(station*api.data.nnode+node)*3+a]-v.origin[a]);local=Math.max(local,Math.abs(expected-values[index+a]));}return local;}
        for(const face of patch.faces){
          for(let j=1;j<face.nodes.length-1;j++)for(const[node,station]of[face.nodes[0],face.nodes[j],face.nodes[j+1]]){error=Math.max(error,compare(node,station,fill,at));at+=3;}
          for(let j=0;j<face.nodes.length;j++)for(const[node,station]of[face.nodes[j],face.nodes[(j+1)%face.nodes.length]]){error=Math.max(error,compare(node,station,edges,et));et+=3;}
        }
        result[name]={error,fill:fill.length,consumed:at,edges:edges.length,edgeConsumed:et,polygons:patch.faces.length};
      }return result;
    }''')
    for value in measured.values():
        assert value["error"]==0 and value["fill"]==value["consumed"] and value["edges"]==value["edgeConsumed"],value
    return measured


def real_cell_pick(page):
    # Show only the actual section and choose a visible polygon centroid.
    for checkbox in page.locator("[data-patch]").all():
        checkbox.uncheck()
    page.locator("#show-section").check()
    page.locator("#volume-view").scroll_into_view_if_needed()
    point = page.evaluate(r'''() => {
      const api=splitterVolumeReport,v=api.view,c=v.renderer.domElement.getBoundingClientRect(),station=v.station;
      let best=null,score=Infinity;
      for(let cell=0;cell<api.data.ncell;cell++){
        const ns=api.indices.subarray(api.offsets[cell],api.offsets[cell+1]);let x=0,y=0,z=0;
        for(const n of ns){const at=(station*api.data.nnode+n)*3;x+=(api.xyz[at]-v.origin[0])/ns.length;y+=(api.xyz[at+1]-v.origin[1])/ns.length;z+=(api.xyz[at+2]-v.origin[2])/ns.length;}
        const p=new v.camera.position.constructor(x,y,z).project(v.camera),sx=c.left+(p.x+1)*c.width/2,sy=c.top+(1-p.y)*c.height/2;
        if(Math.abs(p.x)>.8||Math.abs(p.y)>.8||sy<100||sy>innerHeight-20)continue;
        const s=Math.hypot(sx-(c.left+c.width/2),sy-(Math.max(c.top,100)+Math.min(c.bottom,innerHeight-20))/2);
        if(s<score){score=s;best={x:sx,y:sy,cell};}
      }return best;
    }''')
    assert point is not None
    page.mouse.click(point["x"],point["y"])
    selected=page.evaluate("splitterVolumeReport.getState().selection")
    assert selected and selected["patch"] == "section" and selected["referenceCell"] == point["cell"], (point,selected)
    assert "reference cell" in page.locator("#cell-info").inner_text()
    page.evaluate("splitterVolumeReport.view.clearHighlight();splitterVolumeReport.view.render()")
    return selected


def inspect_worst_skewness(page):
    """The action must reveal the actual peak cell and its adjacent saved face."""
    for wall in ("main_blade","splitter"):
        if page.locator(f'[data-patch="{wall}"]').count():
            page.locator(f'[data-patch="{wall}"]').check()
    page.locator("#volume-view").scroll_into_view_if_needed()
    before=page.locator("#volume-view canvas").screenshot()
    page.locator("#worst-skewness").click()
    result=page.evaluate(r'''() => {
      const a=splitterVolumeReport,v=a.view,q=a.quality.skewness;let index=-1,maximum=-Infinity;
      for(let i=0;i<q.length;i++)if(Number.isFinite(q[i])&&q[i]>maximum){index=i;maximum=q[i];}
      const layer=Math.floor(index/a.data.ncell),cell=index%a.data.ncell,selection=a.getState().selection;
      const upper=[...a.indices.subarray(a.offsets[cell],a.offsets[cell+1])].map(node=>new v.camera.position.constructor(...v.position(node,layer+1))),normal=new v.camera.position.constructor();
      for(let j=1;j<upper.length-1;j++)normal.add(upper[j].clone().sub(upper[0]).cross(upper[j+1].clone().sub(upper[0])));
      const facing=Math.abs(normal.normalize().dot(v.camera.position.clone().sub(v.target).normalize()));
      let projected=0;for(const station of[layer,layer+1])for(const node of a.indices.subarray(a.offsets[cell],a.offsets[cell+1])){
        const p=new v.camera.position.constructor(...v.position(node,station)).project(v.camera);projected=Math.max(projected,Math.abs(p.x),Math.abs(p.y));
      }
      return{layer,cell,maximum,selection,state:a.getState(),shown:v.section.group.visible,
        highlightTriangles:v.highlight.geometry.attributes.position.count/3,
        polygonNodes:a.offsets[cell+1]-a.offsets[cell],projected,facing,
        cutLayers:[...new Set(v.section.mesh.userData.faceSlabs)]};
    }''')
    assert result["selection"]=={"patch":"section","referenceCell":result["cell"],"spanLayer":result["layer"],"station":result["layer"]+1},result
    assert result["state"]["station"]==result["layer"]+1 and result["state"]["colourMode"]=="skewness",result
    assert result["shown"] and result["cutLayers"]==[result["layer"]],result
    assert result["highlightTriangles"]==result["polygonNodes"]-2 and result["projected"]<.3,result
    assert result["facing"]>.99,result
    assert "Worst native volume skewness" in page.locator("#cell-info").inner_text()
    assert "reference cell" in page.locator("#cell-info").inner_text()
    assert hashlib.sha256(before).digest()!=hashlib.sha256(page.locator("#volume-view canvas").screenshot()).digest()
    check_section_gpu(page,result["layer"]+1)
    return result


def verify(report=REPORT, data=DATA, *, native=True):
    report=report.resolve();OUTPUT.mkdir(parents=True,exist_ok=True)
    original_hash=hashlib.sha256(report.read_bytes()).hexdigest()
    raw=report.read_text(encoding="utf-8")
    payload=json.loads(re.search(r'<script type="application/json" id="volume-data">(.*?)</script>',raw,re.S).group(1))
    truth=verify_native(payload,data) if native else {"rendering_smoke_only":True}
    isolated=OUTPUT/"isolated";isolated.mkdir(exist_ok=True)
    copy=isolated/"volume_report.html";shutil.copy2(report,copy)
    assert {p.name for p in isolated.iterdir()} == {copy.name}
    errors,rejected,results=[],[],[]
    with sync_playwright() as pw:
        browser=pw.chromium.launch(channel="msedge",headless=True,args=["--use-angle=swiftshader","--enable-unsafe-swiftshader"])
        for label,width,height,dpr in (("desktop",1650,1150,1),("hidpi",1650,1150,2.5),("mobile",390,844,2)):
            context=browser.new_context(viewport={"width":width,"height":height},device_scale_factor=dpr)
            page=context.new_page();page.on("pageerror",lambda error:errors.append(str(error)))
            def embedded_only(route):
                if route.request.url==copy.as_uri() or route.request.url.startswith(("data:","blob:")):
                    route.continue_()
                else:
                    rejected.append(route.request.url);route.abort()
            page.route("**/*",embedded_only)
            page.goto(copy.as_uri(),wait_until="load",timeout=90000)
            page.wait_for_function("window.splitterVolumeReportReady===true",timeout=90000)
            assert page.locator("canvas").count()==1
            assert page.locator("img,script[src],link[rel='stylesheet']").count()==0
            assert not page.evaluate("document.documentElement.innerHTML.includes('data:image/')")
            assert page.evaluate("document.documentElement.scrollWidth<=innerWidth+2")
            initial=page.evaluate(MEASURE);assert_measurement(initial)
            patch_checks=check_patch_gpu(page)
            # Fit must contain every native node in projected x/y.
            bounds=page.evaluate(r'''() => {
             const a=splitterVolumeReport,v=a.view;let x=0,y=0;
             for(let i=0;i<a.xyz.length;i+=3){const p=new v.camera.position.constructor(a.xyz[i]-v.origin[0],a.xyz[i+1]-v.origin[1],a.xyz[i+2]-v.origin[2]).project(v.camera);x=Math.max(x,Math.abs(p.x));y=Math.max(y,Math.abs(p.y));}return{x,y};
            }''')
            assert bounds["x"]<.99 and bounds["y"]<.99,bounds
            page.locator("#volume").screenshot(path=str(OUTPUT/f"{label}_volume.png"))
            stations=sorted({0,payload["nspan"]//2,payload["nspan"]-1})
            station_checks=[]
            for station in stations:
                page.locator("#span-station").fill(str(station));page.locator("#span-station").dispatch_event("input")
                assert page.evaluate("splitterVolumeReport.getState().station")==station
                station_checks.append(check_section_gpu(page,station))
            pick=real_cell_pick(page)
            for mode in payload["quality"]:
                page.locator("#colour-mode").select_option(mode)
                assert page.evaluate("splitterVolumeReport.getState().colourMode")==mode
                assert page.locator("#colour-legend").inner_text()
            worst=inspect_worst_skewness(page)
            page.locator("#volume").screenshot(path=str(OUTPUT/f"{label}_worst_skewness.png"))
            # Returning to ordinary browsing must restore that station's adjacent
            # layer instead of leaving the action's explicit peak-layer override.
            page.locator("#span-station").fill("0");page.locator("#span-station").dispatch_event("input")
            assert page.evaluate("[...new Set(splitterVolumeReport.view.section.mesh.userData.faceSlabs)]")==[0]
            page.locator("#colour-mode").select_option("patch")
            for name in ("main_blade","splitter","hub","shroud"):
                if page.locator(f'[data-patch="{name}"]').count():
                    page.locator(f'[data-patch="{name}"]').check()
                    assert name in page.evaluate("splitterVolumeReport.getState().visiblePatches")
                    page.locator(f'[data-patch="{name}"]').uncheck()
            page.locator("#volume-view").scroll_into_view_if_needed()
            box=page.locator("#volume-view canvas").bounding_box()
            page.mouse.move(box["x"]+box["width"]*.5,box["y"]+box["height"]*.5)
            before=page.locator("#volume-view canvas").screenshot()
            page.mouse.down();page.mouse.move(box["x"]+box["width"]*.5+75,box["y"]+box["height"]*.5+35,steps=5);page.mouse.up()
            assert hashlib.sha256(before).digest()!=hashlib.sha256(page.locator("#volume-view canvas").screenshot()).digest()
            page.locator("#fit-view").click()
            if label=="hidpi":
                cdp=context.new_cdp_session(page)
                for changed in (1,2.5):
                    cdp.send("Emulation.setDeviceMetricsOverride",{"width":width,"height":height,"deviceScaleFactor":changed,"mobile":False})
                    page.wait_for_function("r=>devicePixelRatio===r&&splitterVolumeReport.view.renderer.getPixelRatio()===r",arg=changed)
                    assert_measurement(page.evaluate(MEASURE))
            page.locator("#checks").screenshot(path=str(OUTPUT/f"{label}_checks.png"))
            page.locator("#span-checks").screenshot(path=str(OUTPUT/f"{label}_sanity.png"))
            results.append({"layout":label,"initial":initial,"whole_mesh_fit":bounds,"patch_gpu_checks":patch_checks,"section_gpu_checks":station_checks,"real_pick":pick,"worst_skewness_action":worst})
            context.close()
        browser.close()
    assert not errors,errors
    assert not rejected,rejected
    assert hashlib.sha256(report.read_bytes()).hexdigest()==original_hash
    evidence={"all_checks_passed":True,"native_arrays_match":native,"report_sha256":original_hash,
              "native":truth,"layouts":results,"page_errors":errors,"blocked_requests":rejected}
    (OUTPUT/"verification.json").write_text(json.dumps(evidence,indent=2),encoding="utf-8")
    print(json.dumps({"all_checks_passed":True,"report_sha256":original_hash,"layouts":len(results)}))
    return evidence


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--report",type=Path,default=REPORT)
    parser.add_argument("--data",type=Path,default=DATA)
    parser.add_argument("--rendering-smoke-only",action="store_true")
    args=parser.parse_args()
    verify(args.report,args.data,native=not args.rendering_smoke_only)
