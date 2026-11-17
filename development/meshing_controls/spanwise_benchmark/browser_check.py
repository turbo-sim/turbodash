"""Verify standalone payloads, actual GPU buffers and both geometry viewers offline."""
from __future__ import annotations
import base64,gzip,hashlib,json,re,shutil
from pathlib import Path
from time import perf_counter
import numpy as np
from cases import HERE,ROOT,load_case
from playwright.sync_api import sync_playwright

REPORT=HERE.parent/'spanwise_deformation_benchmark.html'
OUT=ROOT/'build/spanwise_benchmark_qa'


def unpack(text,dtype,shuffle=True):
    dtype=np.dtype(dtype);raw=np.frombuffer(base64.b64decode(text),dtype='u1')
    if shuffle and dtype.itemsize>1:raw=raw.reshape(dtype.itemsize,-1).T.copy().ravel()
    return raw.view(dtype)


def script(text,identifier):
    return re.search(r'<script\b[^>]*\bid="'+re.escape(identifier)+r'"[^>]*>(.*?)</script>',text,re.S).group(1)


def verify_native(text):
    records=[]
    for case in ['steam_twist','impeller_splitter']:
        document=gzip.decompress(base64.b64decode(script(text,'data-'+case))).decode()
        data=json.loads(script(document,'study-data'))
        design,section,_,_=load_case(case)
        cells=[c for k in sorted(section['cells']) for c in section['cells'][k]]
        for method in data['methods']:
            if not method['has_mesh']:continue
            packed=json.loads(gzip.decompress(base64.b64decode(script(document,method['blob_id']))))
            np.testing.assert_array_equal(unpack(packed['indices'],'<u4'),np.concatenate(cells))
            with np.load(HERE/'results'/case/method['name']/'mesh.npz',allow_pickle=False) as saved:
                expected=-saved['xy_sections'][...,::-1]/design.mapping.reference_radius
                np.testing.assert_array_equal(unpack(packed['xy'],'<f8'),expected.ravel())
                np.testing.assert_array_equal(unpack(packed['physical_skew'],'<f4'),saved['section_skewness'].astype('<f4').ravel())
                for field,source,minimum in [('volume_skew','skewness',False),('orthogonality','orthogonality',True),('volume_ratio','neighbor_volume_ratio',False),('condition','signed_inverse_condition',True)]:
                    values=saved['volume_'+source];op=np.minimum if minimum else np.maximum
                    expected=np.vstack((values[0],op(values[:-1],values[1:]),values[-1])).astype('<f4')
                    np.testing.assert_array_equal(unpack(packed['fields'][field],'<f4'),expected.ravel())
            records.append(dict(case=case,method=method['name'],nodes=len(section['xy']),cells=len(cells)))
        geom=json.loads(gzip.decompress(base64.b64decode(script(text,'geometry-'+case))))
        with np.load(HERE/'results'/case/'elastic'/'mesh.npz',allow_pickle=False) as saved:
            np.testing.assert_array_equal(unpack(geom['xyz'],'<f4'),saved['xyz_sections'].astype('<f4').ravel())
    return records


GPU=r'''()=>deformationStudy.panes.map(p=>{let error=0;const a=p.surface.geometry.attributes.position.array,m=p.method,s=deformationStudy.getState().station;for(let i=0;i<p.triangleNodes.length;i++){const n=p.triangleNodes[i],j=(s*m.nnode+n)*2;error=Math.max(error,Math.abs(a[3*i]-(m.xy[j]-p.origin[0])),Math.abs(a[3*i+1]-(m.xy[j+1]-p.origin[1])));}const r=p.renderer.domElement.getBoundingClientRect();return{name:m.name,error,triangles:p.faceCells.length,canvas:[p.renderer.domElement.width,p.renderer.domElement.height],css:[r.width,r.height],dpr:devicePixelRatio};})'''


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    target=OUT/'standalone.html';shutil.copyfile(REPORT,target)
    text=REPORT.read_text(encoding='utf-8');native=verify_native(text)
    evidence=dict(report_sha256=hashlib.sha256(REPORT.read_bytes()).hexdigest(),native=native,layouts=[])
    with sync_playwright() as engine:
        browser=engine.chromium.launch(channel='msedge',headless=True,args=['--disable-gpu-sandbox','--allow-file-access-from-files'])
        for name,width,height,dpr in [('desktop',1600,1100,1),('hidpi',1600,1100,2),('mobile',390,844,2)]:
            context=browser.new_context(viewport={'width':width,'height':height},device_scale_factor=dpr)
            page=context.new_page();errors=[];requests=[]
            page.on('pageerror',lambda error,items=errors:items.append(str(error)))
            page.on('request',lambda request,items=requests:items.append(request.url) if not(request.url.startswith(('data:','about:','blob:')) or request.url==target.as_uri()) else None)
            page.route(re.compile(r'^https?://'),lambda route:route.abort())
            started=perf_counter();page.goto(target.as_uri(),wait_until='load',timeout=120000)
            page.wait_for_function('window.benchmarkReady===true&&window.meshContextsReady===true',timeout=120000)
            assert not any(c in page.locator('body').inner_text() for c in ['\u00c2','\u00e2\u20ac','\ufffd'])
            print(name,'main viewers ready',round(perf_counter()-started,2),'s',flush=True)
            layout=dict(name=name,initial_ready_seconds=perf_counter()-started,cases={})
            for case in ['steam_twist','impeller_splitter']:
                iframe=page.locator('#frame-'+case);iframe.scroll_into_view_if_needed()
                frame=iframe.content_frame
                frame.locator('#viewer-status').wait_for(state='attached',timeout=120000)
                # Get the frame directly; avoid repeatedly serializing an
                # iframe's large HTML in remote-object element previews.
                inner=iframe.element_handle().content_frame()
                inner.wait_for_function('window.deformationStudyReady===true',timeout=120000)
                inner.evaluate('()=>deformationStudy.initializeAll().then(()=>window.allReady=true)')
                inner.wait_for_function('window.allReady===true',timeout=120000)
                assert not any(c in inner.locator('body').inner_text() for c in ['\u00c2','\u00e2\u20ac','\ufffd'])
                print(name,case,'six panes ready',round(perf_counter()-started,2),'s',flush=True)
                for station in [0,8,16]:
                    inner.evaluate('(i)=>deformationStudy.updateStation(i)',station)
                    for field in ['volume_skew','orthogonality','volume_ratio','regions']:
                        frame.locator('#colour').select_option(field)
                        rows=inner.evaluate(GPU)
                        assert len(rows)==6 and max(x['error'] for x in rows)<2e-6,rows
                        for row in rows:assert abs(row['canvas'][0]-row['css'][0]*dpr)<2,row
                inner.evaluate('()=>deformationStudy.updateStation(0)');frame.locator('#colour').select_option('volume_skew')
                frame.locator('#baseline-worst').click()
                frame.locator('#pane-0').screenshot(path=str(OUT/f'{name}_{case}_worst.png'))
                frame.locator('#colour').select_option('regions');frame.locator('#pane-0 .transition').click()
                frame.locator('#pane-0').screenshot(path=str(OUT/f'{name}_{case}_interface.png'))
                frame.locator('#midspan').click();frame.locator('#fit-all').click()
                # Pick a real, large core cell through the pointer/raycaster.
                first=frame.locator('#pane-0 canvas');first.scroll_into_view_if_needed();box=first.bounding_box()
                target_cell=inner.evaluate('''()=>{const p=deformationStudy.panes[0],m=p.method,s=deformationStudy.getState().station;let index=0,area=-1;for(let i=0;i<m.ncell;i++)if(m.areas[s*m.ncell+i]>area){area=m.areas[s*m.ncell+i];index=i;}const ns=m.indices.subarray(m.offsets[index],m.offsets[index+1]);let x=0,y=0;for(const n of ns){const q=p.xy(n);x+=q[0]/ns.length;y+=q[1]/ns.length;}p.selected=null;p.disposeGroup(p.highlight);return{index,x:p.pad.l+p.innerW/2+(x-p.view.cx)*p.innerW/p.view.width,y:p.pad.t+p.innerH/2-(y-p.view.cy)*p.innerW/p.view.width};}''')
                first.click(position={'x':target_cell['x'],'y':target_cell['y']})
                assert inner.evaluate('deformationStudy.panes[0].selected')==target_cell['index']
                # Zoom must change the actual camera.
                old=inner.evaluate('deformationStudy.panes[0].view.width')
                page.mouse.move(box['x']+box['width']/2,box['y']+box['height']/2);page.mouse.wheel(0,-220);page.wait_for_timeout(80)
                assert inner.evaluate('deformationStudy.panes[0].view.width')<old
                inner.evaluate('()=>deformationStudy.updateStation(0)');frame.locator('#fit-all').click()
                frame.locator('#explorer').screenshot(path=str(OUT/f'{name}_{case}_overview.png'))
                bounds=iframe.bounding_box();needed=inner.evaluate("document.getElementById('frame-content').offsetHeight")
                assert bounds['height']>=needed and bounds['height']-needed<30,(bounds,needed)
                layout['cases'][case]=dict(ready_panes=6,gpu=rows,height=needed,picked_cell=target_cell['index'])
                viewer=page.locator('#context-'+case);viewer.scroll_into_view_if_needed();viewer.screenshot(path=str(OUT/f'{name}_{case}_3d.png'))
                oldstate=page.evaluate('(n)=>meshContexts[n].getState()',case)
                b=viewer.bounding_box();page.mouse.move(b['x']+b['width']/2,b['y']+b['height']/2);page.mouse.down();page.mouse.move(b['x']+b['width']/2+40,b['y']+b['height']/2+15);page.mouse.up()
                newstate=page.evaluate('(n)=>meshContexts[n].getState()',case);assert oldstate['yaw']!=newstate['yaw']
            assert page.evaluate('document.documentElement.scrollWidth<=innerWidth+1')
            assert not errors and not requests,(errors,requests)
            layout.update(errors=errors,external_requests=requests);evidence['layouts'].append(layout)
            print(name,'passed',round(perf_counter()-started,2),'s',flush=True);context.close()
        browser.close()
    evidence['all_checks_passed']=True
    (HERE/'browser_verification.json').write_text(json.dumps(evidence,indent=2),encoding='utf-8')
    print('Verified standalone benchmark',evidence['report_sha256'],flush=True)


if __name__=='__main__':main()
