"""Committed edits and deferred previews remain coherent without ALL outputs."""

import ast
from importlib.util import find_spec
from pathlib import Path
import shutil
import subprocess

import pytest

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "turbodash/apps/app_impeller/assets/impeller_state.js"


def run_client(script):
    node = shutil.which("node")
    if not node:
        module = find_spec("playwright")
        if module and module.origin:
            candidate = Path(module.origin).parent / "driver/node.exe"
            if candidate.is_file():
                node = str(candidate)
    if not node:
        pytest.skip("Node.js is needed for client transaction checks")
    setup = """
const fs=require('fs'),vm=require('vm'),assert=require('assert');
const updates=[],noUpdate=Symbol('no-update');
global.window={dash_clientside:{no_update:noUpdate,set_props:(id,props)=>updates.push({id,props})}};
vm.runInThisContext(fs.readFileSync(process.argv[1],'utf8'));
const dc=window.dash_clientside,app=dc.impeller;
"""
    result = subprocess.run(
        [node, "-e", setup + script, str(SOURCE)], text=True, capture_output=True
    )
    assert result.returncode == 0, result.stdout + result.stderr


def test_edit_graph_has_no_pattern_output_fanout():
    tree = ast.parse(
        (ROOT / "turbodash/apps/app_impeller/app.py").read_text(encoding="utf-8")
    )
    for node in ast.walk(tree):
        if not isinstance(node, ast.Call) or not node.args:
            continue
        first = node.args[0]
        if isinstance(first, ast.Call) and any(
            k.arg == "function_name"
            and isinstance(k.value, ast.Constant)
            and k.value.value == "edit"
            for k in first.keywords
        ):
            outputs = [
                arg
                for arg in node.args
                if isinstance(arg, ast.Call)
                and isinstance(arg.func, ast.Name)
                and arg.func.id == "Output"
            ]
            assert [arg.args[0].value for arg in outputs] == [
                "draft-config",
                "impeller-revision",
                "impeller-wall-revision",
            ]
            break
    else:
        pytest.fail("Missing synchronous edit callback")


def test_precise_coalesced_edits_counterparts_and_bulk_reseeding():
    run_client(r"""
const copy=x=>JSON.parse(JSON.stringify(x));
const baseline={dimensions:{axial_length:.11},hub:{},shroud:{},control_point_displacements:{},
  disk:{nose_length_m:.035,bore_radius_m:0},rake:{mode:'trailing_edge',angle_deg:0,reference_azimuth_deg:null},
  sections:[{camberline:{inlet_metal_angle_deg:-32,interpolation:'angle'}},
    {camberline:{inlet_metal_angle_deg:-54,interpolation:'angle'}}]};
const paths=['sections.0.camberline.inlet_metal_angle_deg','sections.-1.camberline.inlet_metal_angle_deg',
  'dimensions.axial_length','disk.nose_length_m','disk.bore_radius_m'];
const specs=Object.fromEntries(paths.map((p,i)=>[p,{scale:i<2?1:1000,min:i<2?-80:0,max:i<2?20:300}]));
const numberIds=paths.map(path=>({type:'impeller-number',path}));
const sliderIds=paths.map(path=>({type:'impeller-slider',path}));
const original=[-32,-54,110,35,0];
function invoke(ids,numbers,sliders,options={}) {
  const primary=ids[0];
  dc.callback_context={triggered_id:primary,
    triggered:ids.map(id=>({prop_id:(typeof id==='string'?id:JSON.stringify(id))+'.value'}))};
  return app.edit(numbers,sliders,options.mode || 'trailing_edge',options.interpolation || 'angle',options.reset || 0,options.replacement || null,
    options.draft || baseline,options.revision || 0,baseline,specs,numberIds,sliderIds,options.wall || 0);
}
const exactHub=-34.125123456,exactShroud=-51.375987654;
let result=invoke([numberIds[0]],[exactHub,...original.slice(1)],original);
assert.equal(result[1],1);assert.equal(result[2],noUpdate);
assert.equal(result[0].sections[0].camberline.inlet_metal_angle_deg,exactHub);
let fields=updates.filter(u=>typeof u.id==='object');
assert.equal(fields.length,1);assert.equal(fields[0].id.type,'impeller-slider');
assert.deepEqual(fields[0].props,{value:exactHub});
// Counterpart notification is first in a batch containing a real independent edit.
updates.length=0;
const n=[exactHub,exactShroud,110,35,0],s=[exactHub,-54,110,35,0];
result=invoke([sliderIds[0],numberIds[1]],n,s);
assert.equal(result[1],2);assert.equal(result[2],noUpdate);
assert.equal(result[0].sections[0].camberline.inlet_metal_angle_deg,exactHub);
assert.equal(result[0].sections[1].camberline.inlet_metal_angle_deg,exactShroud);
assert.equal(window.__impellerDraftRevision,2);
result=invoke([sliderIds[1]],n,[exactHub,exactShroud,110,35,0]);
assert(result.every(x=>x===noUpdate));assert.equal(window.__impellerDraftRevision,2);
// Stale Dash State must not lose either angle when the next edit changes a wall.
result=invoke([numberIds[2]],[exactHub,exactShroud,120,35,0],[exactHub,exactShroud,110,35,0]);
assert.equal(result[1],3);assert.equal(result[2],1);
assert.equal(window.__turbodashWallRevision,1);
assert.equal(result[0].sections[1].camberline.inlet_metal_angle_deg,exactShroud);
updates.length=0;
result=invoke([numberIds[3]],[exactHub,exactShroud,120,0,0],[exactHub,exactShroud,120,35,0]);
assert.equal(result[1],4);assert.equal(result[2],noUpdate);
assert.equal(updates.filter(u=>typeof u.id==='object' && u.id.path==='disk.bore_radius_m' && u.props.disabled===false).length,2);
// Reset synchronizes every control and invalidates native captures immediately.
updates.length=0;
result=invoke(['impeller-reset'],n,s,{reset:1});
assert.equal(result[1],5);assert.equal(result[2],2);
assert.equal(window.__turbodashWallRevision,2);
assert.deepEqual(result[0],baseline);
assert.equal(updates.filter(u=>typeof u.id==='object' && 'value' in u.props).length,10);
// A loaded config reseeds the synchronous draft and forces the wall refresh.
const loaded=copy(baseline);loaded.sections[0].camberline.inlet_metal_angle_deg=-41.3456789;
updates.length=0;
result=invoke(['impeller-config-replacement'],original,original,{replacement:{base_revision:5,config:loaded,force_wall_refresh:true,notice:'Loaded'}});
assert.equal(result[1],6);assert.equal(result[2],3);
assert.deepEqual(window.__impellerDraftState.config,loaded);
assert.equal(updates.filter(u=>typeof u.id==='object' && 'value' in u.props).length,10);
const stale=invoke(['impeller-config-replacement'],original,original,{revision:5,replacement:{base_revision:5,config:baseline}});
assert(stale.every(x=>x===noUpdate));assert.deepEqual(window.__impellerDraftState.config,loaded);
// A pending field can be the primary notification of a real dropdown edit.
const loadedValues=[-41.3456789,-54,110,35,0];
result=invoke([sliderIds[0],'impeller-rake-mode'],loadedValues,loadedValues,{mode:'free'});
assert.equal(result[1],7);assert.equal(result[0].rake.mode,'free');
// Conversely a fixed primary must retain the independent secondary field.
result=invoke(['impeller-angle-interpolation',numberIds[1]],[-41.3456789,-49.125,110,35,0],loadedValues,
  {mode:'free',interpolation:'slope'});
assert.equal(result[1],8);assert.equal(result[0].sections[1].camberline.inlet_metal_angle_deg,-49.125);
assert(result[0].sections.every(s=>s.camberline.interpolation==='slope'));
""")


def test_free_mode_overrides_a_coalesced_rake_edit_in_both_inputs():
    run_client(r"""
const config={dimensions:{},hub:{},shroud:{},control_point_displacements:{},disk:{nose_length_m:0},
  rake:{mode:'trailing_edge',angle_deg:0,reference_azimuth_deg:null},
  sections:[{camberline:{interpolation:'angle'}},{camberline:{interpolation:'angle'}}]};
const number={type:'impeller-number',path:'rake.angle_deg'},slider={type:'impeller-slider',path:'rake.angle_deg'};
dc.callback_context={triggered_id:number,triggered:[{prop_id:JSON.stringify(number)+'.value'},
  {prop_id:'impeller-rake-mode.value'}]};
const result=app.edit([10],[0],'free','angle',0,null,config,0,config,
  {'rake.angle_deg':{scale:1,min:-30,max:30}},[number],[slider],0);
assert.equal(result[0].rake.mode,'free');assert.equal(result[0].rake.angle_deg,0);
const n=updates.find(u=>u.id===number),s=updates.find(u=>u.id===slider);
assert.equal(n.props.value,0);assert.equal(n.props.disabled,true);
assert.equal(s.props.disabled,true);
""")


def test_deferred_preview_rejects_stale_revision_and_wrong_fingerprint():
    run_client(r"""
(async()=>{
  const config={disk:{nose_length_m:.035}},figures={angles:{},thickness:{},channel:{},stacking:{}};
  const packet=revision=>({valid:true,revision,fingerprint:'design-'+revision,config,figures,metrics:[],warnings:[]});
  window.__impellerDraftRevision=7;
  const accepted=app.accept(packet(7),7);
  assert.equal(accepted.length,9);assert.equal(accepted[5].fingerprint,'design-7');
  assert(app.accept(packet(6),7).every(x=>x===noUpdate));
  const viewer={fingerprint:'design-7'};
  assert.equal(app.acceptPreview({valid:true,revision:6,fingerprint:'design-6',viewer:{fingerprint:'design-6'}},accepted[5],7),noUpdate);
  assert.equal(app.acceptPreview({valid:true,revision:7,fingerprint:'other',viewer},accepted[5],7),noUpdate);
  assert.equal(app.acceptPreview({valid:true,revision:7,fingerprint:'design-7',viewer:{fingerprint:'other'}},accepted[5],7),noUpdate);
  assert.equal(app.acceptPreview({valid:true,revision:7,fingerprint:'design-7',viewer},accepted[5],7),viewer);
  // An invalid newer draft retains accepted plots; finish their matching 3D.
  const pending=app.requestPreview(accepted[5]);
  window.__impellerDraftRevision=8;
  const invalid=app.accept({valid:false,revision:8,error:'Invalid radius'},8);
  assert.equal(invalid[5],noUpdate);
  assert.equal(await pending,accepted[5]);
  assert.equal(app.acceptPreview({valid:true,revision:7,fingerprint:'design-7',viewer},accepted[5]),viewer);
  // Only a newer accepted configuration supersedes an accepted preview.
  window.__impellerDraftRevision=9;
  const latest=app.accept(packet(9),9)[5];
  const superseded=app.requestPreview(latest);
  window.__impellerDraftRevision=10;
  const newest=app.accept(packet(10),10)[5];
  const current=app.requestPreview(newest);
  // A late request callback for an old accepted input must not cancel current.
  assert.equal(app.requestPreview(accepted[5]),noUpdate);
  assert.equal(await superseded,noUpdate);assert.equal(await current,newest);
  assert.equal(app.acceptPreview({valid:true,revision:7,fingerprint:'design-7',viewer},accepted[5]),noUpdate);
  // A matching fingerprint still cannot bypass a stale accepted revision.
  assert.equal(app.acceptPreview({valid:true,revision:9,fingerprint:'design-10',viewer:{fingerprint:'design-10'}},newest),noUpdate);
})().catch(error=>{console.error(error);process.exitCode=1});
""")


def test_coordinate_switches_reuse_accepted_figures_and_keep_design_state():
    run_client(r"""
const figure=kind=>({data:[{name:'Hub',x:[0,1],y:[10,20],meta:{kind,
  coordinates:{m_prime:[0,1],m:[0,100]}}}],layout:{uirevision:kind,
  meta:{coordinate_equal_scale:kind==='profile'},yaxis:{scaleanchor:'x'}}});
const figures={angles:figure('angle'),thickness:figure('thickness'),profiles:figure('profile')};
app.coordinates('m','m_prime','m');
window.__impellerDraftRevision=2;
const result=app.accept({valid:true,revision:2,fingerprint:'accepted',config:{},figures,metrics:[],warnings:[]},2);
assert.deepEqual(result[0].data[0].x,[0,1]);
assert.deepEqual(result[1].data[0].x,[0,100]);
assert.deepEqual(result[2].data[0].x,[0,100]);
assert.equal(result[2].layout.yaxis.scaleanchor,null);
assert.deepEqual(figures.profiles.data[0].x,[0,1]);
updates.length=0;
app.coordinates('m_prime','m_prime','m_prime');
const graphs=updates.filter(u=>u.props.figure);
assert.equal(graphs.length,2);
assert.equal(graphs.find(u=>u.id==='impeller-profile-plot').props.figure.layout.yaxis.scaleanchor,'x');
assert.equal(window.__impellerDraftRevision,2);
app.selectSection('shroud');
assert.equal(updates.find(u=>u.id==='impeller-shroud-controls').props.style.display,'block');
window.__impellerWallPending=true;
assert.equal(app.requestStl(1,result[5],2),noUpdate);
window.__impellerWallPending=false;window.__impellerWallRejected=true;
assert.equal(app.requestStl(1,result[5],2),noUpdate);
""")


def test_native_wall_ack_preserves_revision_and_retries_compatible_stale_edits():
    run_client(r"""
const config={dimensions:{axial_length:.1},hub:{},shroud:{},control_point_displacements:{},
  disk:{nose_length_m:0},rake:{mode:'trailing_edge',angle_deg:0},
  sections:[{camberline:{interpolation:'angle',inlet_metal_angle_deg:-30}}]};
const candidate=JSON.parse(JSON.stringify(config));candidate.control_point_displacements={hub:{3:[.01,0]}};
const wallKey=c=>JSON.stringify({dimensions:c.dimensions,hub:c.hub,shroud:c.shroud,
  control_point_displacements:c.control_point_displacements||{}});
dc.callback_context={triggered_id:'impeller-config-replacement'};
const replace={native_wall_commit:true,native_session:'session',serial:1,base_revision:0,
  source_wall_key:wallKey(config),base_wall_identity:'old',wall_identity:'new',config:candidate};
const invoke=(replacement,draft,revision)=>app.edit([],[],'trailing_edge','angle',0,replacement,
  draft,revision,config,{},[],[],0);
const result=invoke(replace,config,0);
assert.equal(result[1],1);assert.equal(result[2],noUpdate);
assert.equal(updates.find(u=>u.id==='impeller-wall-ack').props.data.wall_revision,0);
assert.equal(window.__turbodashWallRevision,undefined);
const latest=JSON.parse(JSON.stringify(candidate));latest.sections[0].camberline.inlet_metal_angle_deg=-35;
window.__impellerDraftState={config:latest,revision:2,wallRevision:0};
updates.length=0;
const stale={...replace,serial:2,base_revision:1,source_wall_key:wallKey(candidate),base_wall_identity:'new'};
assert(invoke(stale,candidate,1).every(v=>v===noUpdate));
const retry=updates.find(u=>u.id==='impeller-wall-retry').props.data;
assert.equal(retry.config.sections[0].camberline.inlet_metal_angle_deg,-35);
assert.equal(retry.identity,'new');
updates.length=0;
const noop={...stale,base_revision:2,config:latest};
assert(invoke(noop,latest,2).every(v=>v===noUpdate));
assert(updates.some(u=>u.id==='impeller-wall-ack'));
assert.equal(window.__impellerDraftRevision,1);
""")


def test_normalized_axes_and_single_section_profile_persist_on_geometry_accept():
    run_client(r"""
const trace=(kind,section)=>({name:section,x:[0,1,2],y:[1,2,3],visible:section==='Hub',
  meta:{kind,section,coordinates:{m_prime:[0,1,2],m:[0,50,200],
    m_prime_normalized:[0,.5,1],m_normalized:[0,.25,1]}}});
const figure=kind=>({data:[trace(kind,'Hub'),trace(kind,'Shroud')],
  layout:{uirevision:kind,meta:{coordinate_equal_scale:kind==='profile'},yaxis:{scaleanchor:'x'}}});
const figures={angles:figure('angle'),thickness:figure('thickness'),profiles:figure('profile')};
app.coordinates('m_normalized','m_prime_normalized','m_normalized','shroud');
window.__impellerDraftRevision=1;
const packet={valid:true,revision:1,fingerprint:'first',config:{},figures,metrics:[],warnings:[]};
let result=app.accept(packet,1);
assert.deepEqual(result[0].data[0].x,[0,.5,1]);
assert.deepEqual(result[1].data[0].x,[0,.25,1]);
assert.deepEqual(result[2].data.map(t=>t.visible),[false,true]);
assert.equal(result[2].layout.yaxis.scaleanchor,null);
assert.deepEqual(figures.profiles.data.map(t=>t.visible),[true,false]);
assert(result[0].layout.xaxis.title.text.includes('Normalized conformal'));
window.__impellerDraftRevision=2;
result=app.accept({...packet,revision:2,fingerprint:'second'},2);
assert.deepEqual(result[2].data.map(t=>t.visible),[false,true]);
assert.deepEqual(result[2].data[1].x,[0,.25,1]);
assert.deepEqual(result[2].data[1].y,[1,2,3]);
""")
