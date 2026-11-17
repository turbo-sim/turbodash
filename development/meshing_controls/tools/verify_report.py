"""Independent numerical, WebGL and standalone verification of the final report."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import shutil
import sys

import numpy as np

ROOT = next(path for path in Path(__file__).resolve().parents
            if (path / 'pyproject.toml').is_file() and (path / 'turbodash').is_dir())
sys.path.insert(0, str(ROOT))
OUTPUT = ROOT / 'build/final_meshing_report_qa'
CASE_IDS = ('impulse', 'reaction', 'impeller')


def digest(value, dtype):
    return hashlib.sha256(np.ascontiguousarray(value, dtype=dtype).tobytes()).hexdigest()


def verify_display_scale(browser, standalone):
    """Check CSS/physical-pixel alignment, including fractional display scales.

    Numeric-buffer equality alone cannot catch a canvas stretched by its
    intrinsic high-DPI dimensions. These assertions compare the displayed
    canvas, its physical viewport and the SVG axes in the same coordinate frame.
    """
    measurements = []

    def inspect(page):
        metrics = page.evaluate('''() => window.meshReportViewer.panes.map(p => {
          const a=p.plot.getBoundingClientRect(),b=p.renderer.domElement.getBoundingClientRect();
          const gl=p.renderer.getContext(),ratio=p.renderer.getPixelRatio();
          return {plot:[a.x,a.y,a.width,a.height],canvas:[b.x,b.y,b.width,b.height],
            logical:[p.w,p.h],buffer:[gl.drawingBufferWidth,gl.drawingBufferHeight],
            ratio,deviceRatio:window.devicePixelRatio,
            viewport:[...gl.getParameter(gl.VIEWPORT)],
            expectedViewport:[p.pad.l,p.pad.b,p.innerW,p.innerH].map(x=>Math.floor(x*ratio))};
        })''')
        for item in metrics:
            assert max(abs(a-b) for a,b in zip(item['plot'],item['canvas'])) < .2, item
            assert max(abs(a-b*item['ratio']) for a,b in zip(item['buffer'],item['logical'])) <= 1.1, item
            assert max(abs(a-b) for a,b in zip(item['viewport'],item['expectedViewport'])) <= 1, item
            assert abs(item['ratio']-item['deviceRatio']) < 1e-6, item
        return metrics

    cases = [(1.,1600),(1.25,1480),(1.5,1480),(2.,1850),(2.5,1480),(3.,1233)]
    for ratio,width in cases:
        context = browser.new_context(viewport={'width':width,'height':1100},device_scale_factor=ratio)
        page = context.new_page()
        page.route('**/*',lambda route: route.continue_() if route.request.url==standalone.as_uri()
                   or route.request.url.startswith(('data:','blob:')) else route.abort())
        page.goto(standalone.as_uri(),wait_until='load',timeout=90000)
        page.wait_for_function('window.meshReportReady === true',timeout=90000)
        for case in CASE_IDS:
            for side in ('left', 'right'):
                page.locator(f'#{case}-{side}-pane .level-select').select_option('2')
            page.locator(f'#{case}-explorer .fit-all').click()
        page.wait_for_timeout(100)
        metrics=inspect(page)
        measurements.append({'device_scale':ratio,'viewport_width':width,'panes':metrics})
        if ratio in (2.,2.5):
            page.screenshot(path=str(OUTPUT/f'display_scale_{ratio:g}.png'))
        if ratio == 1.:
            session=context.new_cdp_session(page)
            for changed in (2.5,1.):
                session.send('Emulation.setDeviceMetricsOverride',{'width':1480,'height':1100,
                             'deviceScaleFactor':changed,'mobile':False})
                page.wait_for_function('r=>window.devicePixelRatio===r && window.meshReportViewer.panes.every(p=>Math.abs(p.renderer.getPixelRatio()-r)<1e-6)',arg=changed)
                page.wait_for_timeout(100)
                measurements.append({'post_load_device_scale':changed,'panes':inspect(page)})
            session.detach()
        context.close()
    return measurements


def ground_truth(data):
    from turbodash.geometry.blade_parametrization import load_case, resolve_parameters, build_section
    from turbodash.geometry.blade_parametrization.turbomoc_adapter import build_design
    from turbodash.geometry.impeller import load_config
    from turbodash.geometry.impeller.meshing import build_design as impeller_design

    expected = {}
    for case in CASE_IDS:
        source = data / case / 'source_case.yaml'
        design = (impeller_design(load_config(source)) if case == 'impeller' else
                  build_design(build_section(resolve_parameters(load_case(source)).values)))
        radius = design.meridional_channel.reference_radius
        expected[case] = {}
        for level in range(3):
            folder = data / case / f'new_level_{level}'
            report = json.loads((folder / 'report.json').read_text(encoding='utf-8'))
            with np.load(folder / 'section.npz') as saved:
                xy = -saved['xy'][:, ::-1] / radius
                cells = [cell.copy() for kind in (2, 3) if f'cells_{kind}' in saved
                         for cell in saved[f'cells_{kind}']]
            with np.load(folder / 'cell_data.npz') as saved:
                area = saved['area_mm2'].copy()
                tags = saved['element_tag'].copy()
            lengths = np.array([len(cell) for cell in cells], dtype=np.uint32)
            offsets = np.r_[0, np.cumsum(lengths)].astype(np.uint32)
            indices = np.concatenate(cells).astype(np.uint32)
            origin=(xy.min(axis=0)+xy.max(axis=0))/2
            draw_nodes=np.array([node for cell in cells for j in range(1,len(cell)-1)
                                for node in (cell[0],cell[j],cell[j+1])],dtype=int)
            edge_nodes=np.array([node for cell in cells for j in range(len(cell))
                                for node in (cell[j],cell[(j+1)%len(cell)])],dtype=int)
            gpu_positions=np.column_stack((xy[draw_nodes]-origin,np.zeros(len(draw_nodes))))
            gpu_edges=np.column_stack((xy[edge_nodes]-origin,np.full(len(edge_nodes),.01)))
            sample = min(len(cells) - 1, int(len(cells) * .6))
            expected[case][level] = {
                'cells': len(cells), 'vertices': len(xy),
                'display_triangles': int(np.sum(lengths - 2)),
                'edge_endpoints': int(np.sum(lengths) * 2),
                'xy_sha256': digest(xy, '<f8'),
                'offsets_sha256': digest(offsets, '<u4'),
                'indices_sha256': digest(indices, '<u4'),
                'area_sha256': digest(area, '<f8'),
                'tags_sha256': digest(tags, '<u4'),
                'gpu_positions_sha256':digest(gpu_positions,'<f4'),
                'gpu_edges_sha256':digest(gpu_edges,'<f4'),
                'face_cells_sha256':digest(np.repeat(np.arange(len(cells)),lengths-2),'<u4'),
                'sample': {'cell': sample, 'nodes': cells[sample].tolist(),
                           'xy': xy[cells[sample]].tolist(), 'area': float(area[sample]),
                           'tag': int(tags[sample])},
                'min_scaled_jacobian': report['validation']['minimum_scaled_jacobian'],
                'source_case_sha256': hashlib.sha256(source.read_bytes()).hexdigest(),
            }
            assert report['summary']['fluid_cells'] == len(cells)
            assert len(area) == len(cells)
            assert expected[case][level]['min_scaled_jacobian'] > 0
    return expected


def verify(report, data):
    from playwright.sync_api import sync_playwright

    OUTPUT.mkdir(parents=True, exist_ok=True)
    expected = ground_truth(data)
    (OUTPUT / 'expected_meshes.json').write_text(json.dumps(expected, indent=2), encoding='utf-8')
    isolated = OUTPUT / 'isolated'
    isolated.mkdir(exist_ok=True)
    standalone = isolated / 'mesh_explorer.html'
    shutil.copy2(report, standalone)
    assert {path.name for path in isolated.iterdir()} == {'mesh_explorer.html'}
    errors, rejected, requests, checked = [], [], [], []
    with sync_playwright() as playwright:
        browser = playwright.chromium.launch(channel='msedge', headless=True,
            args=['--use-angle=swiftshader', '--enable-unsafe-swiftshader'])
        page = browser.new_page(viewport={'width':1600,'height':1150}, device_scale_factor=1)
        page.on('pageerror', lambda error: errors.append(str(error)))
        page.on('request', lambda request: requests.append(request.url))

        def only_embedded(route):
            url = route.request.url
            if url == standalone.as_uri() or url.startswith(('data:', 'blob:')):
                route.continue_()
            else:
                rejected.append(url)
                route.abort()

        def reveal_canvas(case, side='right'):
            canvas=page.locator(f'#{case}-{side}-pane canvas')
            canvas.evaluate("element=>element.scrollIntoView({block:'center',behavior:'instant'})")
            page.wait_for_timeout(80)
            return canvas

        def case_state(case):
            return page.evaluate('c=>window.meshReportViewer.getState().cases[c]', case)

        def other_cases():
            return page.evaluate('''async () => {
              const result={};
              for(const id of ['impulse','impeller']) {
                const e=window.meshReportViewer.explorers[id];
                const colors=[];
                for(const p of e.panes) {
                  const a=p.surface.geometry.attributes.color.array;
                  const bytes=new Uint8Array(a.buffer,a.byteOffset,a.byteLength);
                  const h=await crypto.subtle.digest('SHA-256',bytes);
                  colors.push([...new Uint8Array(h)].map(x=>x.toString(16).padStart(2,'0')).join(''));
                }
                result[id]={state:window.meshReportViewer.getState().cases[id],colors,
                  mode:document.querySelector(`#${id}-explorer .color-select`).value};
              }
              return result;
            }''')

        page.route('**/*', only_embedded)
        page.goto(standalone.as_uri(), wait_until='load', timeout=90000)
        page.wait_for_function('window.meshReportReady === true', timeout=90000)
        assert page.locator('img').count() == 0, 'Report includes raster image elements'
        assert page.locator('.plot canvas').count() == 6
        assert page.locator('canvas').count() == 6
        assert page.locator('#geometry-select').count() == 0
        assert page.locator('.geometry-explorer').count() == 3
        assert page.locator('script[src],link[rel="stylesheet"]').count() == 0
        document_stats = page.evaluate('''() => ({imageElements:document.images.length,
           rasterData:document.documentElement.innerHTML.includes('data:image/'),
           externalResources:performance.getEntriesByType('resource').filter(r=>r.name.startsWith('http')).length})''')
        assert not document_stats['rasterData']
        assert document_stats['externalResources'] == 0
        visible_text=page.locator('body').inner_text()
        assert ' ? ' not in visible_text and 'm?-?' not in visible_text and 'mm?' not in visible_text, 'Replacement-character text in report'
        for case in CASE_IDS:
            assert page.locator(f'#{case}-explorer').is_visible()
            state=case_state(case)
            assert state['views'][0]['level'] == 0 and state['views'][1]['level'] == 2
        page.screenshot(path=str(OUTPUT / 'desktop_overview.png'),full_page=True)
        for case in CASE_IDS:
            for level in range(3):
                page.locator(f'#{case}-right-pane .level-select').select_option(str(level))
                actual = page.evaluate('''async caseId => {
                  const p=window.meshReportViewer.explorers[caseId].panes[1],m=p.mesh;
                  async function hash(a){const bytes=new Uint8Array(a.buffer,a.byteOffset,a.byteLength);
                    const h=await crypto.subtle.digest('SHA-256',bytes);
                    return [...new Uint8Array(h)].map(x=>x.toString(16).padStart(2,'0')).join('');}
                  const textured=[];p.scene.traverse(o=>{for(const mat of (Array.isArray(o.material)?o.material:[o.material]))
                    if(mat&&Object.values(mat).some(v=>v&&v.isTexture))textured.push(o.type);});
                  return {cells:m.cells,vertices:m.xy.length/2,
                    display_triangles:p.surface.geometry.attributes.position.count/3,
                    edge_endpoints:p.edges.geometry.attributes.position.count,
                    faceCells:p.faceCells.length,
                    geometryType:p.surface.geometry.type,meshType:p.surface.type,
                    renderTriangles:p.renderer.info.render.triangles,
                    textures:p.renderer.info.memory.textures,textured,
                    gpu_positions_sha256:await hash(p.surface.geometry.attributes.position.array),
                    gpu_edges_sha256:await hash(p.edges.geometry.attributes.position.array),
                    face_cells_sha256:await hash(p.faceCells),
                    xy_sha256:await hash(m.xy),offsets_sha256:await hash(m.offsets),
                    indices_sha256:await hash(m.indices),area_sha256:await hash(m.area),tags_sha256:await hash(m.tags)};
                }''', case)
                truth=expected[case][level]
                for key in ('cells','vertices','display_triangles','edge_endpoints','xy_sha256',
                            'offsets_sha256','indices_sha256','area_sha256','tags_sha256',
                            'gpu_positions_sha256','gpu_edges_sha256','face_cells_sha256'):
                    assert actual[key] == truth[key], (case,level,key,actual[key],truth[key])
                assert actual['faceCells']==truth['display_triangles']
                assert actual['geometryType']=='BufferGeometry' and actual['meshType']=='Mesh'
                assert actual['renderTriangles'] >= truth['display_triangles']
                assert actual['textures']==0 and not actual['textured']
                # Scroll before calculating real pointer coordinates; all three
                # geometry sections stay in the document throughout this test.
                page.locator(f'#{case}-explorer .fit-all').click()
                reveal_canvas(case)
                point=page.evaluate('''({caseId,i})=>{
                  const p=window.meshReportViewer.explorers[caseId].panes[1],m=p.mesh;
                  const nodes=m.indices.subarray(m.offsets[i],m.offsets[i+1]);let x=0,y=0;
                  for(const n of nodes){x+=m.xy[n*2]/nodes.length;y+=m.xy[n*2+1]/nodes.length;}
                  const r=p.renderer.domElement.getBoundingClientRect();
                  return{x:r.left+p.pad.l+p.innerW/2+(x-p.view.cx)/p.view.width*p.innerW,
                    y:r.top+p.pad.t+p.innerH/2+(p.view.cy-y)/p.view.width*p.innerW};
                }''', {'caseId':case,'i':truth['sample']['cell']})
                page.mouse.click(point['x'],point['y'])
                selected=case_state(case)['views'][1]['selected']
                assert selected==truth['sample']['cell'],(case,level,selected,truth['sample']['cell'])
                area=page.evaluate('c=>{const p=window.meshReportViewer.explorers[c].panes[1];return p.mesh.area[p.selected]}',case)
                assert abs(area-truth['sample']['area']) <= abs(area)*1e-12
                page.locator(f'#{case}-right-pane .worst-button').click()
                assert case_state(case)['views'][1]['worstIndex'] >= 0
                assert page.locator(f'#{case}-right-pane .cell-info').inner_text().strip()
                checked.append({'case':case,'level':level,**actual})
            reveal_canvas(case)
            page.locator(f'#{case}-explorer').screenshot(path=str(OUTPUT/f'{case}_explorer.png'))

        # Exercise the reaction controls while the other two geometries retain
        # their independent camera, refinement, selected cells and colours.
        baseline=other_cases()
        reaction=page.locator('#reaction-explorer')
        page.locator('#reaction-right-pane .level-select').select_option('2')
        reaction.locator('.fit-all').click()
        canvas=reveal_canvas('reaction')
        box=canvas.bounding_box()
        screenshot_before=canvas.screenshot()
        box=canvas.bounding_box()
        page.mouse.move(box['x']+box['width']*.6,box['y']+box['height']*.5)
        before=case_state('reaction')
        for _ in range(4):
            page.mouse.wheel(0,-700)
            page.wait_for_timeout(80)
        zoom=case_state('reaction')
        assert zoom['views'][1]['width'] < before['views'][1]['width']/8
        assert zoom['views'][0]['width']==zoom['views'][1]['width']
        assert hashlib.sha256(canvas.screenshot()).digest()!=hashlib.sha256(screenshot_before).digest()
        box=canvas.bounding_box()
        page.mouse.move(box['x']+box['width']*.6,box['y']+box['height']*.5)
        page.mouse.down();page.mouse.move(box['x']+box['width']*.6+75,box['y']+box['height']*.5+25,steps=6);page.mouse.up()
        pan=case_state('reaction')
        assert pan['views'][1]['cx']!=zoom['views'][1]['cx']
        assert pan['views'][0]['cx']==pan['views'][1]['cx']
        reaction.locator('.sync-view').uncheck()
        left=pan['views'][0]['width']
        canvas=reveal_canvas('reaction')
        box=canvas.bounding_box()
        page.mouse.move(box['x']+box['width']*.6,box['y']+box['height']*.5)
        page.mouse.wheel(0,-200);page.wait_for_timeout(80)
        separate=case_state('reaction')
        assert separate['views'][0]['width']==left and separate['views'][1]['width']!=left
        reaction.locator('.sync-view').check()
        for color in ('area','neighbour','skew','region'):
            reaction.locator('.color-select').select_option(color)
            assert reaction.locator('.color-legend').inner_text()
        reaction.locator('.color-select').select_option('neighbour')
        page.locator('#reaction-right-pane .worst-button').click()
        reaction.locator('.show-edges').uncheck()
        assert page.evaluate("window.meshReportViewer.explorers.reaction.panes.every(p=>!p.edges.visible)")
        assert page.evaluate("['impulse','impeller'].every(c=>window.meshReportViewer.explorers[c].panes.every(p=>p.edges.visible))")
        reaction.locator('.show-edges').check()
        assert baseline==other_cases(), 'Controls changed a different geometry explorer'
        reaction.screenshot(path=str(OUTPUT / 'desktop_worst_pair.png'))
        page.set_viewport_size({'width':390,'height':844})
        for case in CASE_IDS:
            page.locator(f'#{case}-explorer .fit-all').click()
        page.wait_for_timeout(200)
        assert page.evaluate('document.documentElement.scrollWidth <= innerWidth + 2')
        for case in CASE_IDS:
            assert page.locator(f'#{case}-explorer').is_visible()
            for side in ('left','right'):
                pane=f'#{case}-{side}-pane'
                plot=page.locator(f'{pane} .plot').bounding_box()
                assert plot['width'] > 240 and plot['height'] > 250
                assert page.locator(f'{pane} svg').count()==1
        page.screenshot(path=str(OUTPUT / 'mobile_report.png'),full_page=True)
        display_scales = verify_display_scale(browser, standalone)
        browser.close()
    assert not errors,errors
    assert not rejected,rejected
    evidence={'report':str(report),'isolated_copy':str(standalone),
              'standalone_report_only':True,'no_images_or_textures':True,
              'three_visible_geometries_six_webgl_views':True,'geometry_controls_independent':True,
              'full_geometry_hashes_match_native_meshes':True,'original_cell_picking_passed':True,
              'deep_zoom_and_real_render_change_passed':True,'synchronized_and_independent_cameras':True,
              'all_scalar_modes_and_worst_pairs':True,'mobile_no_horizontal_overflow':True,
              'display_scale_alignment_passed':True,'display_scale_measurements':display_scales,
              'document_stats':document_stats,'datasets':checked,'page_errors':errors,
              'blocked_external_requests':rejected,'network_requests':[r for r in requests if r.startswith(('http:','https:'))],
              'html_sha256':hashlib.sha256(report.read_bytes()).hexdigest()}
    (OUTPUT/'verification.json').write_text(json.dumps(evidence,indent=2),encoding='utf-8')
    print(json.dumps({k:v for k,v in evidence.items() if k!='datasets'},indent=2))


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--report',type=Path,default=ROOT/'development/meshing_controls/turbomachinery_mesh_explorer.html')
    parser.add_argument('--data',type=Path,default=ROOT/'development/meshing_controls/data')
    args=parser.parse_args()
    verify(args.report.resolve(),args.data.resolve())
