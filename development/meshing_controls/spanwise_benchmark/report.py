"""One standalone two-geometry report with actual-cell Three.js comparison panes."""
from __future__ import annotations
import base64,gzip,hashlib,html,json
from pathlib import Path
import numpy as np
from cases import HERE,load_case
from methods import LABELS
from packing import build_payload,_pack,_clean
from run_benchmark import write_json
from turbodash.meshing.kernel.meshing.mesh_2d import edge_topology,reconstruct_inflation
from turbodash.visualization.splitter_mesh_report import _inline_three

OUTPUT=HERE.parent/"spanwise_deformation_benchmark.html"
ORDER=["elastic","harmonic","elastic_uniform","biharmonic","rbf_tps","rbf_wendland"]
TITLES={"steam_twist":"Twisted turbine: impulse-like hub to reaction-like tip",
        "impeller_splitter":"Centrifugal impeller with a splitter"}
DESCRIPTIONS={
 "elastic":"P1 vector elasticity; Poisson ratio 0.45; smooth collar stiffness band of 0.5 pitch, stiffness contrast 4:1.",
 "elastic_uniform":"Same P1 vector elasticity and Poisson ratio, with uniform stiffness.",
 "harmonic":"Positive mean-value graph harmonic extension of the remaining boundary displacement.",
 "biharmonic":"Minimum squared row-normalized graph-Laplacian residual; a graph analogue, not continuum FEM biharmonic.",
 "rbf_tps":"Globally supported thin-plate RBF with affine polynomial tail and all collar-front/outer controls.",
 "rbf_wendland":"Compact Wendland C2 RBF, support radius 3 passage pitches, affine tail; dense LU implementation."}


def shuffled(packed,size):
    data=np.frombuffer(base64.b64decode(packed),dtype='u1')
    return base64.b64encode(data.reshape(-1,size).T.copy().tobytes()).decode('ascii')


def adjacent(value,minimum=False):
    op=np.minimum if minimum else np.maximum
    return np.vstack((value[0],op(value[:-1],value[1:]),value[-1]))


def frame(case):
    design,section,numerics,reference_report=load_case(case)
    cells=[c for k in sorted(section['cells']) for c in section['cells'][k]]
    owners=edge_topology(cells);inflation=np.zeros(len(cells),bool)
    for wall in section['wall_names']:
        selected,_,_=reconstruct_inflation(section['xy'],cells,owners,section['boundaries'][wall],numerics['inflation_layers'])
        inflation|=selected
    interface=np.array([[v[0][0],v[1][0]] for v in owners.values() if len(v)==2 and inflation[v[0][0]]!=inflation[v[1][0]]],int)
    methods=[];extras={};summaries=[];stations=None
    for name in ORDER:
        folder=HERE/'results'/case/name
        summary=json.loads((folder/'summary.json').read_text());summaries.append(summary)
        item=dict(name=name,label=LABELS[name],status=summary['status'],summary=summary,description=DESCRIPTIONS[name])
        if (folder/'mesh.npz').exists():
            with np.load(folder/'mesh.npz',allow_pickle=False) as saved:
                arrays={k:saved[k].copy() for k in saved.files}
            stations=arrays['stations']
            item.update(xy_sections=arrays['xy_sections'],section_skewness=arrays['section_skewness'])
            fields={'volume_skew':adjacent(arrays['volume_skewness']),
                    'orthogonality':adjacent(arrays['volume_orthogonality'],True),
                    'volume_ratio':adjacent(arrays['volume_neighbor_volume_ratio']),
                    'condition':adjacent(arrays['volume_signed_inverse_condition'],True)}
            extras[name]=dict(areas=_pack(arrays['section_area_mm2'],'<f4'),fields={k:_pack(v,'<f4') for k,v in fields.items()},
                interface_pairs=interface.tolist(),inflation=_pack(inflation,'u1'),source_result=str(folder),
                source_reference=str(HERE/'inputs'/case),topology_id=hashlib.sha256(np.concatenate(cells).tobytes()).hexdigest())
        methods.append(item)
    reference=dict(cells=section['cells'],boundaries=section['boundaries'],reference_radius_mm=design.mapping.reference_radius)
    payload=build_payload(dict(reference=reference,stations=stations,methods=methods))
    payload['array_encoding']='byte-shuffle'
    payload['field_specs']={
        'volume_skew':dict(label='Adjacent 3D volume face skewness',min=0,max=1,bad_high=True,description='Worst saved volume face skewness in either adjoining slab; zero is ideal.'),
        'orthogonality':dict(label='Native volume orthogonality',min=0,max=1,bad_high=False,description='Minimum native face-normal/vertex-mean connector cosine; one is ideal.'),
        'volume_ratio':dict(label='Adjacent neighbour volume ratio',min=1,max=6,bad_high=True,log=True,description='Actual shared/periodic/span neighbour ratio; logarithmic color scale.'),
        'condition':dict(label='Signed inverse condition',min=0,max=.8,bad_high=False,description='Gmsh minimum signed inverse condition. Negative values identify invalid cells.')}
    blobs=[];panes=[]
    for i,m in enumerate(payload['methods']):
        summary=m['summary'];m['family']=case;m['description']=DESCRIPTIONS[m['name']]
        m['has_mesh']='xy' in m
        if not m['has_mesh']:
            panes.append(f'<article class="pane failed"><h3>{html.escape(m["label"])}</h3><p>Failed: {html.escape(summary.get("error","Unknown failure"))}</p></article>');continue
        m.update(extras[m['name']],nnode=payload['nnode'],ncell=payload['ncell'],indices=payload['indices'],offsets=payload['offsets'],
                 wall_loops=payload['wall_loops'],reference_radius_mm=payload['reference_radius_mm'])
        binary={k:m.pop(k) for k in ['indices','offsets','inflation','xy','physical_skew','chart_skew','areas','fields']}
        for k,size in [('indices',4),('offsets',4),('xy',8),('physical_skew',4),('chart_skew',4),('areas',4)]:binary[k]=shuffled(binary[k],size)
        binary['fields']={k:shuffled(v,4) for k,v in binary['fields'].items()}
        blob=base64.b64encode(gzip.compress(json.dumps(binary,separators=(',',':')).encode(),compresslevel=6,mtime=0)).decode()
        m['blob_id']=f'mesh-blob-{i}'
        blobs.append(f'<script type="application/octet-stream" id="{m["blob_id"]}">{blob}</script>')
        badge='' if summary.get('valid_volume') else f'<span class="badge">{summary.get("invalid_volume_cells","?")} invalid volumes</span>'
        panes.append(f'<article class="pane" id="pane-{i}"><header><h3>{html.escape(m["label"])}</h3>{badge}<button class="transition">Layer/core transition</button><button class="worst">Worst cell</button><button class="fit">Fit</button></header><p class="method-description">{html.escape(m["description"])}</p><div class="meta"></div><div class="plot"><div class="mesh-loading">Initializing actual cells…</div><svg></svg></div><div class="cell-info"></div></article>')
    importmap,_=_inline_three();css=(HERE/'assets/report.css').read_text(encoding='utf-8');js=(HERE/'assets/report.js').read_text(encoding='utf-8')
    data=json.dumps(_clean(payload),separators=(',',':')).replace('</','<\\/')
    options=''.join(f'<option value="{k}"'+(' selected' if k=='volume_skew' else '')+f'>{v["label"]}</option>' for k,v in payload['field_specs'].items())
    resize=f"new ResizeObserver(()=>parent.postMessage({{case:'{case}',height:document.getElementById('frame-content').offsetHeight}},'*')).observe(document.getElementById('frame-content'));"
    document=f'''<!doctype html><html><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><style>{css}body{{background:white}}main{{margin:0;padding:16px}}.plot{{height:470px}}</style>{importmap}</head><body><main id="frame-content"><section id="explorer"><div class="toolbar"><label class="span-control">Span section<input type="range" id="station" min="0" max="{len(stations)-1}" value="0"><output id="station-label"></output></label><div class="preset-buttons"><button id="hub">Hub</button><button id="midspan">Midspan</button><button id="shroud">Shroud</button></div><label>Cell colors<select id="colour"><option value="regions">Inflation/core</option><option value="physical">Physical section-face skewness</option><option value="chart">Chart skewness</option>{options}<option value="plain">Uniform fill</option></select></label><label class="check"><input type="checkbox" id="sync" checked>Synchronize</label><label class="check"><input type="checkbox" id="edges" checked>Edges</label><button id="fit-all">Fit all</button><button id="baseline-worst">Compare baseline worst location</button></div><p class="legend" id="colour-legend"></p><div id="viewer-status"></div><div class="panes">{''.join(panes)}</div></section></main><script id="study-data" type="application/json">{data}</script>{''.join(blobs)}<script type="module">{js}\n{resize}</script></body></html>'''
    return document,summaries


def fmt(x):
    return f'{x:.4g}' if isinstance(x,(int,float)) else str(x)


def results_table(rows):
    headers=['Method','Valid','Setup + solve [s]','Setup [s]','Solve [s]','Max skew','P99 skew','Cells skew >0.9','Min orthogonality','P05 orthogonality','Max volume ratio','P95 ratio','Min signed condition']
    cells=[]
    for r in rows:
        if r['status']!='complete':cells.append([r['label'],'Failed',r.get('error','')]+['']*10);continue
        cells.append([r['label'],'Yes' if r['valid_volume'] else f'NO: {r["invalid_volume_cells"]} invalid',r['seconds_median'],r['setup_seconds_median'],r['solve_seconds_median'],r['skewness']['max'],r['skewness']['p99'],r['bad_skew_cells'],r['orthogonality']['min'],r['orthogonality']['p05'],r['volume_ratio']['max'],r['volume_ratio']['p95'],r['minimum_signed_inverse_condition']])
    return '<div class="table-scroll"><table><thead><tr>'+''.join('<th>'+x+'</th>' for x in headers)+'</tr></thead><tbody>'+''.join('<tr>'+''.join('<td>'+html.escape(fmt(v))+'</td>' for v in row)+'</tr>' for row in cells)+'</tbody></table></div>'


def main():
    css=(HERE/'assets/report.css').read_text(encoding='utf-8');frames=[];sections=[];allrows=[];geometry_blobs=[]
    for case,title in TITLES.items():
        document,rows=frame(case);allrows.extend(rows)
        with np.load(HERE/'results'/case/'elastic/mesh.npz',allow_pickle=False) as saved:
            xyz=saved['xyz_sections'].copy();span_values=saved['stations'].tolist()
        _,reference,_,_=load_case(case)
        polygons=[c for k in sorted(reference['cells']) for c in reference['cells'][k]]
        geometry=dict(xyz=shuffled(_pack(xyz,'<f4'),4),
            indices=shuffled(_pack(np.concatenate(polygons),'<u4'),4),
            offsets=shuffled(_pack(np.r_[0,np.cumsum([len(c) for c in polygons])],'<u4'),4),
            nnode=len(reference['xy']),stations=span_values,wall_names=reference['wall_names'],
            boundaries={k:v.tolist() for k,v in reference['boundaries'].items()})
        geometry_blobs.append(f'<script id="geometry-{case}" type="application/octet-stream">'+base64.b64encode(gzip.compress(json.dumps(geometry,separators=(',',':')).encode(),compresslevel=6,mtime=0)).decode()+'</script>')
        encoded=base64.b64encode(gzip.compress(document.encode(),compresslevel=6,mtime=0)).decode()
        frames.append(f'<script id="data-{case}" type="application/octet-stream">{encoded}</script>')
        intro=('Synthetic axial blade: chord 60→120mm, radius 250→550mm, 15 mm axial sweep. Hub metal angles−65°/+65°; tip−10°/+70°. The impulse/reaction labels describe shape, not an aerodynamic reaction calculation.' if case=='steam_twist' else 'The accepted centrifugal impeller, one main blade and one 70%-length splitter per pitch. Geometry and the frozen 2D mesh are unchanged.')
        sections.append(f'<section class="card" id="{case}"><div class="eyebrow">Meridional correspondence · same topology · same boundary targets</div><h2>{title}</h2><p>{intro}</p>{results_table(rows)}<details><summary>All numerical fields and timing repetitions</summary><pre>{html.escape(json.dumps(rows,indent=2))}</pre></details><h3>Actual mesh comparison</h3><p>All six methods have visible windows. Pan and zoom are synchronized within this geometry. Colors use actual 3D volume metrics projected onto the selected saved section. Invalid meshes remain explicitly marked.</p><iframe id="frame-{case}" title="{title} actual meshes" style="width:100%;height:2500px;border:0" loading="lazy"></iframe></section>')
    findings=json.loads((HERE/'findings.json').read_text()) if (HERE/'findings.json').exists() else ['Exploratory benchmark; compare validity, skewness, orthogonality, expansion and cost together.']
    runtime=json.loads((HERE/'runtime.json').read_text())
    findings_html=''.join('<li>'+html.escape(x)+'</li>' for x in findings)
    loader='''const names=['steam_twist','impeller_splitter'];window.benchmarkReady=false;window.addEventListener('message',e=>{const c=e.data?.case,f=document.getElementById('frame-'+c);if(f&&e.source===f.contentWindow&&Number.isFinite(e.data.height))f.style.height=Math.ceil(e.data.height+4)+'px';});for(const name of names){const b=Uint8Array.from(atob(document.getElementById('data-'+name).textContent.trim()),x=>x.charCodeAt(0));const stream=new Blob([b]).stream().pipeThrough(new DecompressionStream('gzip'));const frameHTML=await new Response(stream).text();document.getElementById('frame-'+name).src=URL.createObjectURL(new Blob([frameHTML],{type:'text/html'}));}window.benchmarkReady=true;'''
    text=f'''<!doctype html><html><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>Meridional spanwise mesh-deformation benchmark</title><style>{css}iframe{{display:block}}nav{{position:sticky;top:0;z-index:50}}td:first-child{{min-width:220px}}</style></head><body><nav><strong>TurboDash · spanwise deformation</strong><a href="#findings">Findings</a><a href="#steam_twist">Twisted turbine</a><a href="#impeller_splitter">Impeller + splitter</a><a href="#protocol">Protocol</a></nav><main><section class="card"><div class="eyebrow">Frozen good 2D inputs · meridional baseline · six residual algorithms</div><h1>Which deformation method works across both hard geometries?</h1><p>The initial 2D mesher is held fixed. Every algorithm starts from the same normalized-meridional background and imposes the same exact blade/collar and passage boundary positions. No quality optimization, inversion repair or per-case tuning is applied.</p><div class="facts"><span>2 geometries</span><span>6 algorithms each</span><span>17 nonuniform span stations</span><span>5 serial timing repetitions</span><span>Actual Three.js cells · offline</span></div></section><section class="card" id="findings"><h2>Measured findings</h2><ul>{findings_html}</ul></section>{''.join(sections)}<section class="card" id="protocol"><h2>What the comparison measures</h2><p>All residual equations are solved on the reference 2D graph, with one cached operator reused across the span stations. Quality is measured on the assembled physical 3D cells.</p><p>Reported algorithm time is median fresh setup plus all 17 residual solves across five serial repetitions. Model loading, shared meridional-target preparation, XYZ embedding, native Gmsh validation, statistics and file I/O are excluded and retained separately in the numerical records. Runs share a workstation; these are implementation timings, not universal asymptotic costs. RBF implementations use dense LU and dense cached evaluation even for compact support.</p><p>Skewness is maximum equiangular face skewness per 3D cell (zero ideal). Orthogonality is the minimum absolute face-normal/arithmetic-vertex-mean connector cosine (one ideal), including periodic transformations. Volume ratios use actual shared, periodic and span neighbors. Gmsh minimum determinants and signed inverse condition identify invalid cells. Edge aspect ratio is retained in the records; anisotropic wall layers intentionally have large aspect ratios.</p><p>Both cases use the same 17-station tanh distribution with stretch 1.5. Existing physical endwall-inflation functionality is retained in TurboDash; it is not tuned in this benchmark. The synthetic turbine's impulse/reaction labels refer to geometry only. Two stress cases at one in-plane resolution cannot establish general robustness or CFD mesh independence.</p><details><summary>Runtime environment</summary><pre>{html.escape(json.dumps(runtime,indent=2))}</pre></details><h3>Primary sources</h3><p>RBF mechanism: <a href="https://repository.tudelft.nl/record/uuid:8db01fd1-94d0-40d7-8e99-9385bd63b92e">de Boer, van der Schoot and Bijl</a>. Elastic selective stiffening: <a href="https://www.tafsm.org/PUB_PRE/jALL/j103-JAM-FSI-MMT.pdf">Stein, Tezduyar and Benney</a>. Graph biharmonic here is explicitly an inexpensive discrete analogue.</p></section></main>{''.join(frames)}<script type="module">{loader}</script></body></html>'''
    for case in TITLES:
        marker=f'<h3>Actual mesh comparison</h3>'
        context=f'<h3>Actual 3D mesh context</h3><p>Meridional elasticity baseline. Drag to orbit and scroll to zoom; the slider moves through the actual saved mesh sections.</p><div class="toolbar"><label style="min-width:260px">Span section<input id="context-span-{case}" type="range" min="0" max="16" value="8"><output id="context-label-{case}"></output></label><button id="context-reset-{case}">Reset 3D view</button></div><div id="context-{case}" style="height:430px;width:100%;border:1px solid #abc7d8;border-radius:6px"></div>'+marker
        # Replace one geometry section at a time; preserve packed binary blocks.
        start=text.index(f'id="{case}"');position=text.index(marker,start)
        text=text[:position]+context+text[position+len(marker):]
    importmap,_=_inline_three();text=text.replace('</head>',importmap+'</head>',1)
    context_js=(HERE/'assets/context3d.js').read_text(encoding='utf-8')
    text=text.replace('</body>',''.join(geometry_blobs)+f'<script type="module">{context_js}</script></body>',1)
    OUTPUT.write_text(text,encoding='utf-8');raw=OUTPUT.read_bytes()
    write_json(HERE/'report_manifest.json',dict(output=str(OUTPUT),sha256=hashlib.sha256(raw).hexdigest(),bytes=len(raw),cases=list(TITLES),methods=ORDER))
    print(OUTPUT,'MiB',len(text.encode())/1024**2,flush=True)


if __name__=='__main__':main()
