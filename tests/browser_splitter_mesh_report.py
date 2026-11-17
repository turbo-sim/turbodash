"""Verify the generated standalone blade-and-splitter report in local Edge.

Run development/meshing_controls/splitter_2d/run_study.py first. Browser
artifacts are written only to ignored build/splitter_report_qa.
"""
from pathlib import Path
import argparse,base64,hashlib,json,re,shutil
import numpy as np
from playwright.sync_api import sync_playwright

ROOT=next(p for p in Path(__file__).resolve().parents if (p/'pyproject.toml').is_file() and (p/'turbodash').is_dir())
OUT=ROOT/'build/splitter_report_qa'
DEFAULT=ROOT/'development/meshing_controls/impeller_main_blade_splitter_midspan.html'
COLLECT=r'''() => splitterReport.panes.map(p=>{
 const plot=p.host.getBoundingClientRect(),canvas=p.renderer.domElement.getBoundingClientRect(),gl=p.renderer.getContext(),ratio=p.renderer.getPixelRatio();
 const w=gl.drawingBufferWidth,h=gl.drawingBufferHeight,pixels=new Uint8Array(w*h*4);gl.readPixels(0,0,w,h,gl.RGBA,gl.UNSIGNED_BYTE,pixels);
 const frame={left:canvas.left+p.pad.l*canvas.width/p.w,top:canvas.top+p.pad.t*canvas.height/p.h,width:p.innerW*canvas.width/p.w,height:p.innerH*canvas.height/p.h};
 let inside=0,outside=0;for(let y=0;y<h;y++)for(let x=0;x<w;x++){const i=(y*w+x)*4;if(pixels[i]>249&&pixels[i+1]>249&&pixels[i+2]>249)continue;const cx=canvas.left+(x+.5)/w*canvas.width,cy=canvas.top+(h-y-.5)/h*canvas.height;if(cx<frame.left-1||cx>frame.left+frame.width+1||cy<frame.top-1||cy>frame.top+frame.height+1)outside++;else inside++;}
 return {label:p.mesh.label,plot:[plot.x,plot.y,plot.width,plot.height],canvas:[canvas.x,canvas.y,canvas.width,canvas.height],logical:[p.w,p.h],buffer:[w,h],ratio,dpr:devicePixelRatio,viewport:[...gl.getParameter(gl.VIEWPORT)],expected:[p.pad.l,p.pad.b,p.innerW,p.innerH].map(x=>Math.floor(x*ratio)),inside,outside,contextLost:gl.isContextLost(),textures:p.renderer.info.memory.textures};
})'''

def check_metrics(metrics):
 for m in metrics:
  assert max(abs(a-b) for a,b in zip(m['plot'],m['canvas']))<.2,m
  assert max(abs(a-b*m['ratio']) for a,b in zip(m['buffer'],m['logical']))<=1.1,m
  assert max(abs(a-b) for a,b in zip(m['viewport'],m['expected']))<=1,m
  assert abs(m['ratio']-m['dpr'])<1e-6,m
  assert m['outside']==0,m
  assert m['inside']>1000,m
  assert not m['contextLost'] and m['textures']==0,m

def verify(path):
 path=path.resolve();OUT.mkdir(parents=True,exist_ok=True);text=path.read_text(encoding='utf-8');original_hash=hashlib.sha256(path.read_bytes()).hexdigest()
 payload=json.loads(re.search(r'<script type="application/json" id="study-data">(.*?)</script>',text,re.S).group(1))
 comparison=payload.get('transition_comparison')
 if comparison:
  baseline=json.loads((ROOT/'development/meshing_controls/splitter_2d/baseline_transition_metrics.json').read_text(encoding='utf-8'))
  assert comparison['baseline']==baseline['levels']
  assert len(comparison['improved'])==3
 radius=payload['geometry']['reference_radius_mm']
 native=ROOT/'development/meshing_controls/splitter_2d/data'
 manifest=json.loads((native/'manifest.json').read_text(encoding='utf-8'))
 for i,m in enumerate(payload['levels']):
  with np.load(native/f'level_{i}/section.npz') as s:
   cells=[c for k in sorted(int(k[6:]) for k in s.files if k.startswith('cells_')) for c in s[f'cells_{k}']]
   for key,dtype,want in [('xy','<f8',(-s['xy'][:,::-1]/radius).ravel()),('offsets','<u4',np.r_[0,np.cumsum([len(c) for c in cells])]),('indices','<u4',np.concatenate(cells))]:
    actual=np.frombuffer(base64.b64decode(m[key]),dtype=dtype)
    np.testing.assert_array_equal(actual,np.asarray(want,dtype=dtype),err_msg=f'Native {i}/{key}')
  with np.load(native/f'level_{i}/cell_data.npz') as d:
   for key,dtype,source in [('area','<f8','area_mm2'),('tags','<u4','element_tag'),('family','<i2','inflation_wall')]:
    np.testing.assert_array_equal(np.frombuffer(base64.b64decode(m[key]),dtype=dtype),np.asarray(d[source],dtype=dtype))
  if comparison:
   report=json.loads((native/f'level_{i}/report.json').read_text(encoding='utf-8'))
   quality=report['validation']['transition_quality'];measured=quality['measured'];targets=quality['review_targets']
   assert quality['passed'] and manifest['levels'][i]['validation']['transition_quality']['passed']
   assert measured['minimum_scaled_jacobian']>=targets['minimum_scaled_jacobian_at_least']
   assert measured['maximum_skewness']<=targets['maximum_skewness_at_most']
   assert measured['exit_aspect_proxy_p95']<=targets['exit_aspect_proxy_p95_at_most']
   assert measured['interface_area_ratio_p95']<=targets['interface_area_ratio_p95_at_most']
   current=comparison['improved'][i]
   assert current['cells']==m['cells'] and current['label']==m['label']
   assert current['minimum_scaled_jacobian']==measured['minimum_scaled_jacobian']
   assert current['maximum_skewness']==measured['maximum_skewness']
   for wall,values in current['interface_by_wall'].items():
    pairs=[p for p in m['pairs'] if p['wall']==wall]
    assert abs(values['p95']-np.quantile([p['ratio'] for p in pairs],.95))<1e-10
    assert abs(values['exit_aspect_p95']-np.quantile([p['exit_aspect_proxy'] for p in pairs],.95))<1e-10
    assert abs(values['core_skew_p95']-np.quantile([p['core_skewness'] for p in pairs],.95))<1e-10
    assert values['p95']<=targets['interface_area_ratio_p95_at_most']
    assert values['exit_aspect_p95']<=targets['exit_aspect_proxy_p95_at_most']
 isolated=OUT/'isolated';isolated.mkdir(exist_ok=True);copy=isolated/'report.html';shutil.copy2(path,copy)
 results=[]
 with sync_playwright() as pw:
  browser=pw.chromium.launch(channel='msedge',headless=True,args=['--use-angle=swiftshader','--enable-unsafe-swiftshader'])
  for label,width,height,dpr in [('desktop',1700,1100,1),('hidpi',1700,1100,2.5),('mobile',390,844,2)]:
   ctx=browser.new_context(viewport={'width':width,'height':height},device_scale_factor=dpr)
   page=ctx.new_page();errors=[];blocked=[]
   page.on('pageerror',lambda e:errors.append(str(e)))
   def route(r):
    if r.request.url==copy.as_uri() or r.request.url.startswith(('data:','blob:')):r.continue_()
    else:blocked.append(r.request.url);r.abort()
   page.route('**/*',route);page.goto(copy.as_uri(),wait_until='load',timeout=90000)
   page.wait_for_function('window.splitterReportReady===true',timeout=90000)
   assert page.locator('canvas').count()==4
   assert page.locator('#phases .phase').count()==4
   assert page.locator('#phases .phase').first.locator('input:not(:checked)').count()==0
   assert page.locator('#phases .phase').nth(1).locator('input:checked').count()==0
   assert page.locator('img,script[src],link[rel="stylesheet"]').count()==0
   assert page.evaluate('document.documentElement.scrollWidth<=innerWidth+2')
   metrics=page.evaluate(COLLECT);check_metrics(metrics)
   g=page.evaluate('''()=>({objects:splitterReport.geometry.objects.map(o=>({name:o.name,type:o.type,vertices:o.geometry.attributes.position.count,triangles:o.geometry.index.count/3,textured:!!o.material.map})),lost:splitterReport.geometry.renderer.getContext().isContextLost()})''')
   assert len(g['objects'])>=2 and not g['lost']
   assert all(o['type']=='Mesh' and o['vertices']>100 and o['triangles']>100 and not o['textured'] for o in g['objects'])
   if label=='hidpi':
    session=ctx.new_cdp_session(page)
    for changed in (1,2.5):
     session.send('Emulation.setDeviceMetricsOverride',{'width':width,'height':height,'deviceScaleFactor':changed,'mobile':False})
     page.wait_for_function('r=>Math.abs(devicePixelRatio-r)<1e-6&&splitterReport.panes.every(p=>Math.abs(p.renderer.getPixelRatio()-r)<1e-6)',arg=changed)
     check_metrics(page.evaluate(COLLECT))
    session.detach()
   page.locator('#geometry').screenshot(path=str(OUT/f'{label}_geometry.png'))
   # Geometry interaction changes the camera and the actual pixels.
   gb=page.locator('#geometry-plot canvas');gb.scroll_into_view_if_needed();box=gb.bounding_box();before=gb.screenshot()
   page.mouse.move(box['x']+box['width']*.5,box['y']+box['height']*.5);page.mouse.down();page.mouse.move(box['x']+box['width']*.65,box['y']+box['height']*.57,steps=6);page.mouse.up()
   assert hashlib.sha256(before).digest()!=hashlib.sha256(gb.screenshot()).digest()
   page.locator('#geometry-fit').click()
   for i in range(3):
    canvas=page.locator(f'#mesh-{i} canvas');canvas.scroll_into_view_if_needed()
    point=page.evaluate('''i=>{const p=splitterReport.panes[i],m=p.mesh,r=p.renderer.domElement.getBoundingClientRect();let best=Infinity,out=null;for(let cell=0;cell<m.cells;cell++){const nodes=m.indices.subarray(m.offsets[cell],m.offsets[cell+1]);let x=0,y=0;for(const n of nodes){x+=m.xy[n*2]/nodes.length;y+=m.xy[n*2+1]/nodes.length;}const sx=r.left+p.pad.l+((x-p.view.cx)/p.view.width+.5)*p.innerW,sy=r.top+p.pad.t+(.5-(y-p.view.cy)/(p.view.width*p.innerH/p.innerW))*p.innerH;if(sx<r.left+p.pad.l+5||sx>r.right-p.pad.r-5||sy<Math.max(r.top+p.pad.t+5,160)||sy>Math.min(r.bottom-p.pad.b-5,innerHeight-20))continue;const d=Math.hypot(sx-(r.left+r.width/2),sy-(Math.max(r.top,160)+Math.min(r.bottom,innerHeight-20))/2);if(d<best){best=d;out={x:sx,y:sy,cell};}}return out;}''',i)
    assert point
    page.mouse.click(point['x'],point['y']);assert page.evaluate('i=>splitterReport.panes[i].selected',i)==point['cell']
    for wall in ('main_blade','splitter'):
     page.locator(f'#mesh-{i} .wall-select').select_option(wall)
     page.locator(f'#mesh-{i} .worst-button').click()
     assert wall.replace('_',' ').lower() in page.locator(f'#mesh-{i} .cell-info').inner_text().lower()
     check_metrics(page.evaluate(COLLECT))
     if label=='hidpi':page.locator(f'#mesh-{i} .plot').screenshot(path=str(OUT/f'{label}_{i}_{wall}_interface.png'))
    page.locator('#fit-all').click()
   for colour in ('area','neighbour','skew','region'):
    page.locator('#color-mode').select_option(colour);assert page.locator('#color-legend').inner_text()
   fitted=page.evaluate('splitterReport.getState()')
   page.locator('#sync-cameras').uncheck()
   page.locator('#transition-view').click()
   focused=page.evaluate('splitterReport.getState()')
   assert focused[0]['width']<fitted[0]['width']*.5
   assert all((v['cx'],v['cy'],v['width'])==(focused[0]['cx'],focused[0]['cy'],focused[0]['width']) for v in focused)
   assert all(v['selected'] is None for v in focused)
   check_metrics(page.evaluate(COLLECT))
   page.locator('#meshes').screenshot(path=str(OUT/f'{label}_blade_side_transition.png'),style='nav{visibility:hidden!important}')
   if label=='hidpi':
    for i in range(3):page.locator(f'#mesh-{i} .plot').screenshot(path=str(OUT/f'{label}_{i}_blade_side_transition.png'),style='nav{visibility:hidden!important}')
   page.locator('#sync-cameras').check();page.locator('#fit-all').click()
   page.locator('#meshes').screenshot(path=str(OUT/f'{label}_meshes.png'))
   if comparison:
    assert page.locator('#transition-comparison table').count()==2
    assert page.locator('#transition-comparison table').first.locator('tbody tr').count()==6
    assert page.locator('#transition-comparison table').nth(1).locator('tbody tr').count()==12
    page.locator('#transition-comparison').screenshot(path=str(OUT/f'{label}_transition_comparison.png'),style='nav{visibility:hidden!important}')
   page.locator('#measurements').screenshot(path=str(OUT/f'{label}_measurements.png'))
   page.locator('#phases .phase').first.screenshot(path=str(OUT/f'{label}_phase_1.png'))
   assert not errors and not blocked,(errors,blocked)
   results.append({'layout':label,'metrics':metrics,'geometry':g,'errors':errors,'blocked':blocked})
   ctx.close()
  browser.close()
 assert hashlib.sha256(path.read_bytes()).hexdigest()==original_hash==hashlib.sha256(copy.read_bytes()).hexdigest(), 'Report changed during verification; rerun on a stable artifact.'
 evidence={'all_checks_passed':True,'native_arrays_match':True,'report_sha256':hashlib.sha256(path.read_bytes()).hexdigest(),'results':results}
 (OUT/'verification.json').write_text(json.dumps(evidence,indent=2),encoding='utf-8')
 print(json.dumps({'all_checks_passed':True,'hash':evidence['report_sha256']}))

if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--report',type=Path,default=DEFAULT);a=p.parse_args();verify(a.report)
