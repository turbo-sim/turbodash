"""Committed edits and deferred previews remain coherent without ALL outputs."""

import ast
from importlib.util import find_spec
from pathlib import Path
import shutil
import subprocess

import pytest

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "turbodash/apps/app_impeller/assets/impeller_state.js"

SPLITTER_SETUP = r"""
const config={dimensions:{},hub:{},shroud:{},blade_count:20,construction:{shrouded:true,splitters:false},
 control_point_displacements:{},disk:{nose_length_m:0,bore_radius_m:0},
 rake:{mode:'trailing_edge',angle_deg:0,reference_azimuth_deg:null},
 sections:[{camberline:{interpolation:'angle'}},{camberline:{interpolation:'angle'}}]};
const paths=['construction.splitter_length_fraction','blade_count'];
const numbers=paths.map(path=>({type:'impeller-number',path})),sliders=paths.map(path=>({type:'impeller-slider',path}));
const specs={[paths[0]]:{scale:1,min:.05,max:1},blade_count:{scale:1,min:5,max:40}};
window.__impellerAccepted={config,revision:0};
function edit(trigger,replacement=null,values=[.7,20]) {
 dc.callback_context={triggered_id:trigger,triggered:[{prop_id:(typeof trigger==='string'?trigger:JSON.stringify(trigger))+'.value'}]};
 return app.edit(values,values,'trailing_edge','angle',0,replacement,config,0,config,specs,numbers,sliders,0);
}
const lastReplacement=()=>updates.filter(item=>item.id==='impeller-config-replacement').at(-1).props.data;
"""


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


def test_splitter_toggle_merges_latest_inputs_and_retains_length_when_disabled():
    run_client(SPLITTER_SETUP + r"""
app.selectSplitters(['enabled']);const toggle=lastReplacement();
let result=edit(numbers[1],null,[.7,24]);
assert.equal(result[0].blade_count,24);
result=edit('impeller-config-replacement',toggle);
assert.equal(result[0].construction.splitters,true);
assert.equal(result[0].construction.splitter_length_fraction,.7);
assert.equal(result[0].blade_count,12);assert.equal(result[1],2);
assert.equal(result[2],noUpdate,'splitters do not invalidate the wall editor');
result=edit(numbers[0],null,[.61,12]);
assert.equal(result[0].construction.splitter_length_fraction,.61);
app.selectSplitters([]);result=edit('impeller-config-replacement',lastReplacement(),[.61,12]);
assert.equal(result[0].construction.splitters,false);
assert.equal(result[0].blade_count,24);
assert.equal(result[0].construction.splitter_length_fraction,.61);
assert(updates.some(item=>item.id==='impeller-splitter-length-controls'&&item.props.style.display==='none'));
app.selectSplitters(['enabled']);result=edit('impeller-config-replacement',lastReplacement(),[.61,24]);
assert.equal(result[0].construction.splitters,true);
assert.equal(result[0].blade_count,12);
assert.equal(result[0].construction.splitter_length_fraction,.61);
assert(updates.some(item=>typeof item.id==='object'&&item.id.path===paths[0]&&item.props.disabled===false));
""")


@pytest.mark.parametrize("count", [1, 5, 9, 20, 39])
def test_splitter_toggle_preserves_even_exit_counts_and_rounds_odd_counts_up(count):
    run_client(SPLITTER_SETUP + f"config.blade_count={count};" + r"""
const original=config.blade_count,pairs=Math.ceil(original/2);
app.selectSplitters(['enabled']);const toggle=lastReplacement();
let result=edit('impeller-config-replacement',toggle,[.7,original]);
assert.equal(result[0].blade_count,pairs);
assert.equal(result[0].blade_count*2,original+original%2);
// Duplicate notifications must not halve the count again.
assert(edit('impeller-config-replacement',toggle,[.7,pairs]).every(value=>value===noUpdate));
app.selectSplitters([]);result=edit('impeller-config-replacement',lastReplacement(),[.7,pairs]);
assert.equal(result[0].blade_count,pairs*2);
assert.equal(result[0].construction.splitters,false);
app.selectSplitters(['enabled']);result=edit('impeller-config-replacement',lastReplacement(),[.7,pairs*2]);
assert.equal(result[0].blade_count,pairs);
""")


def test_pending_splitter_toggle_cannot_override_a_later_toggle_or_reset():
    run_client(SPLITTER_SETUP + r"""
app.selectSplitters(['enabled']);const first=lastReplacement();
app.selectSplitters([]);
assert(edit('impeller-config-replacement',first).every(value=>value===noUpdate));
assert.equal(window.__impellerAccepted.config.construction.splitters,false);
app.selectSplitters(['enabled']);const second=lastReplacement();
let result=edit('impeller-reset');
assert.equal(result[0].construction.splitters,false);
assert(edit('impeller-config-replacement',second).every(value=>value===noUpdate));
assert.equal(window.__impellerDraftState.config.construction.splitters,false);
""")


def test_legacy_backface_typed_rim_edit_keeps_the_original_central_depth():
    run_client(r"""
const config={dimensions:{outlet_radius:.3,outlet_width:.02},hub:{},shroud:{},
 control_point_displacements:{},disk:{back_thickness_m:.02,nose_length_m:0,bore_radius_m:0},
 rake:{mode:'trailing_edge',angle_deg:0,reference_azimuth_deg:null},
 sections:[{camberline:{interpolation:'angle'}},{camberline:{interpolation:'angle'}}]};
const path='disk.back_thickness_m',number={type:'impeller-number',path},slider={type:'impeller-slider',path};
dc.callback_context={triggered_id:number,triggered:[{prop_id:JSON.stringify(number)+'.value'}]};
const result=app.edit([25],[20],'trailing_edge','angle',0,null,config,0,config,
 {[path]:{scale:1000,min:1,max:100}},[number],[slider],0);
assert.equal(result[0].disk.back_thickness_m,.025);
assert.equal(result[0].disk.backface_center_depth_m,.02);
assert.equal(result[0].disk.backface_transition_radius_m,.15);
assert.equal(result[2],1);
assert.equal(config.disk.back_thickness_m,.02);
assert.equal(config.disk.backface_center_depth_m,undefined);
""")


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
                "impeller-status",
                "impeller-error",
                "impeller-yaml-download-button",
                "impeller-stl-download-button",
                "impeller-stl-status",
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
assert.equal(result[1],4);assert.equal(result[2],2);
assert.equal(window.__turbodashWallRevision,2,'nose edits refresh the shared meridional scene');
assert.equal(updates.filter(u=>typeof u.id==='object' && u.id.path==='disk.bore_radius_m' && u.props.disabled===false).length,2);
// Reset synchronizes every control and invalidates native captures immediately.
updates.length=0;
result=invoke(['impeller-reset'],n,s,{reset:1});
assert.equal(result[1],5);assert.equal(result[2],3);
assert.equal(window.__turbodashWallRevision,3);
assert.deepEqual(result[0],baseline);
assert.equal(updates.filter(u=>typeof u.id==='object' && 'value' in u.props).length,10);
// A loaded config reseeds the synchronous draft and forces the wall refresh.
const loaded=copy(baseline);loaded.sections[0].camberline.inlet_metal_angle_deg=-41.3456789;
updates.length=0;
result=invoke(['impeller-config-replacement'],original,original,{replacement:{base_revision:5,config:loaded,force_wall_refresh:true,notice:'Loaded'}});
assert.equal(result[1],6);assert.equal(result[2],4);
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
assert.equal(result[0].sections[0].camberline.interpolation,'slope');
assert.equal(result[0].sections[1].camberline.interpolation,'slope');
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
  const config={disk:{nose_length_m:.035}},plots={angles:{},thickness:{},profiles:{}};
  const packet=revision=>({valid:true,revision,fingerprint:'design-'+revision,config,plots,metrics:[],warnings:[]});
  window.__impellerDraftRevision=7;
  const accepted=app.accept(packet(7),7);
  assert.equal(accepted.length,7);assert.equal(accepted[1].fingerprint,'design-7');
  assert(app.accept(packet(6),7).every(x=>x===noUpdate));
  const viewer={fingerprint:'design-7'};
  assert.equal(app.acceptPreview({valid:true,revision:6,fingerprint:'design-6',viewer:{fingerprint:'design-6'}},accepted[1],7),noUpdate);
  assert.equal(app.acceptPreview({valid:true,revision:7,fingerprint:'other',viewer},accepted[1],7),noUpdate);
  assert.equal(app.acceptPreview({valid:true,revision:7,fingerprint:'design-7',viewer:{fingerprint:'other'}},accepted[1],7),noUpdate);
  assert.equal(app.acceptPreview({valid:true,revision:7,fingerprint:'design-7',viewer},accepted[1],7),viewer);
  // An invalid newer draft retains accepted plots; finish their matching 3D.
  const pending=app.requestPreview(accepted[1]);
  window.__impellerDraftRevision=8;
  const invalid=app.accept({valid:false,revision:8,error:'Invalid radius'},8);
  assert.equal(invalid[1],noUpdate);
  assert.equal(await pending,accepted[1]);
  assert.equal(app.acceptPreview({valid:true,revision:7,fingerprint:'design-7',viewer},accepted[1]),viewer);
  // Only a newer accepted configuration supersedes an accepted preview.
  window.__impellerDraftRevision=9;
  const latest=app.accept(packet(9),9)[1];
  const superseded=app.requestPreview(latest);
  window.__impellerDraftRevision=10;
  const newest=app.accept(packet(10),10)[1];
  const current=app.requestPreview(newest);
  // A late request callback for an old accepted input must not cancel current.
  assert.equal(app.requestPreview(accepted[1]),noUpdate);
  assert.equal(await superseded,noUpdate);assert.equal(await current,newest);
  assert.equal(app.acceptPreview({valid:true,revision:7,fingerprint:'design-7',viewer},accepted[1]),noUpdate);
  // A matching fingerprint still cannot bypass a stale accepted revision.
  assert.equal(app.acceptPreview({valid:true,revision:9,fingerprint:'design-10',viewer:{fingerprint:'design-10'}},newest),noUpdate);
})().catch(error=>{console.error(error);process.exitCode=1});
""")


def test_coordinate_switches_update_renderer_without_geometry_transactions():
    run_client(r"""
const options=[];window.__impellerGeometryPlots={setOptions:value=>options.push(value)};
window.__impellerDraftRevision=2;
const plots={angles:{kind:'angle'},thickness:{kind:'thickness'},profiles:{kind:'profile'}};
app.coordinates('m_prime','m');
assert.equal(options.length,1);
assert.deepEqual(options[0].coordinates,{angles:'m_prime',thickness:'m'});
const packet={valid:true,revision:2,fingerprint:'accepted',config:{sections:[]},plots,metrics:[],warnings:[]};
const result=app.accept(packet,2);
assert.strictEqual(result[0].plots,plots);assert.equal(result[0].revision,2);assert.equal(result[0].fingerprint,'accepted');
assert.equal(window.__impellerDraftRevision,2);
updates.length=0;app.coordinates('m','m_prime');
assert.equal(options.length,2);assert(!updates.some(u=>u.props.figure));
assert.equal(window.__impellerDraftRevision,2);
window.__impellerWallPending=true;assert.equal(app.requestStl(1,result[1],2),noUpdate);
""")


def test_native_wall_ack_preserves_revision_and_retries_compatible_stale_edits():
    run_client(r"""
const config={dimensions:{axial_length:.1},hub:{},shroud:{},control_point_displacements:{},
  disk:{nose_length_m:0},rake:{mode:'trailing_edge',angle_deg:0},
  sections:[{camberline:{interpolation:'angle',inlet_metal_angle_deg:-30}}]};
const candidate=JSON.parse(JSON.stringify(config));candidate.control_point_displacements={hub:{3:[.01,0]}};
const wallKey=c=>JSON.stringify({meridional_family:c.meridional_family||'smooth_bezier',dimensions:c.dimensions,hub:c.hub,shroud:c.shroud,
  control_point_displacements:c.control_point_displacements||{},disk:c.disk||{}});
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
// Disk geometry belongs to the same scene as wall and nose handles. A late
// native snapshot must not be retried against a changed disk configuration.
const changedDisk=JSON.parse(JSON.stringify(latest));changedDisk.disk.nose_length_m=.01;
window.__impellerDraftState={config:changedDisk,revision:3,wallRevision:1};
updates.length=0;
assert(invoke(stale,candidate,1).every(v=>v===noUpdate));
assert(!updates.some(u=>u.id==='impeller-wall-retry'));
window.__impellerDraftState={config:latest,revision:2,wallRevision:0};
updates.length=0;
const noop={...stale,base_revision:2,config:latest};
assert(invoke(noop,latest,2).every(v=>v===noUpdate));
assert(updates.some(u=>u.id==='impeller-wall-ack'));
assert.equal(window.__impellerDraftRevision,1);
""")


def test_section_selection_is_display_only_and_preserves_renderer_coordinates():
    run_client(r"""
const options=[];window.__impellerGeometryPlots={setOptions:value=>options.push(value)};
const config={sections:[{camberline:{family:'turning',interpolation:'angle'},thickness:{family:'denton'}},{camberline:{family:'quartic_bezier',interpolation:'angle'},thickness:{family:'naca'}}]};
window.__impellerAccepted={config,revision:4};window.__impellerDraftRevision=4;
app.coordinates('m_prime_normalized','m_normalized');
dc.callback_context={triggered_id:'impeller-thickness-section'};
assert.equal(app.selectSection('hub','shroud'),'shroud');
assert.equal(window.__impellerSection,'shroud');assert.equal(window.__impellerDraftRevision,4);
assert.equal(updates.find(u=>u.id==='impeller-metal-angle-family').props.value,'turning');
assert.equal(updates.find(u=>u.id==='impeller-thickness-family').props.value,'denton');
assert(!updates.some(u=>u.id==='draft-config' || u.id==='impeller-config-replacement'));
assert.deepEqual(window.__impellerCoordinates,{angles:'m_prime_normalized',thickness:'m_normalized'});
""")


def test_hub_outlet_coordinate_and_width_edits_share_an_anchor():
    run_client(r"""
const baseline={dimensions:{axial_length:.12,outlet_width:.02,outlet_radius:.3,outlet_flow_angle_deg:60},
  hub:{},shroud:{},control_point_displacements:{},rake:{mode:'trailing_edge'},
  sections:[{camberline:{interpolation:'angle'}}]};
const paths=['dimensions.hub_outlet_axial_position','dimensions.outlet_width',
  'dimensions.outlet_flow_angle_deg','dimensions.outlet_radius'];
const specs=Object.fromEntries(paths.map(path=>[path,{scale:path.endsWith('_deg')?1:1000,min:0,max:600}]));
const numbers=paths.map(path=>({type:'impeller-number',path})),sliders=paths.map(path=>({type:'impeller-slider',path}));
const close=(a,b)=>assert(Math.abs(a-b)<1e-14,`${a} != ${b}`);
function edit(index,value) {
  const current=window.__impellerDraftState?.config||baseline,d=current.dimensions;
  const values=[d.axial_length+.5*d.outlet_width*Math.sin(d.outlet_flow_angle_deg*Math.PI/180),
    d.outlet_width,d.outlet_flow_angle_deg,d.outlet_radius].map((v,i)=>i===2?v:v*1000);
  values[index]=value;
  dc.callback_context={triggered_id:numbers[index],triggered:[{prop_id:JSON.stringify(numbers[index])+'.value'}]};
  return app.edit(values,values,'trailing_edge','angle',0,null,current,
    window.__impellerDraftRevision||0,baseline,specs,numbers,sliders,window.__turbodashWallRevision||0)[0];
}
let next=edit(0,160);close(next.dimensions.axial_length,.16-.01*Math.sin(Math.PI/3));
assert(!('hub_outlet_axial_position' in next.dimensions),'derived UI coordinate must not alter saved configuration schema');
const hubRadius=.3-.01*Math.cos(Math.PI/3);
next=edit(1,30);close(next.dimensions.axial_length+.015*Math.sin(Math.PI/3),.16);
close(next.dimensions.outlet_radius-.015*Math.cos(Math.PI/3),hubRadius);
next=edit(2,90);close(next.dimensions.axial_length+.015,.16);close(next.dimensions.outlet_radius,hubRadius);
// An empty width is an invalid draft. Restoring it must retain the accepted hub anchor.
window.__impellerAccepted={config:JSON.parse(JSON.stringify(next))};
next=edit(1,null);assert.equal(next.dimensions.outlet_width,null);
next=edit(1,50);close(next.dimensions.axial_length+.025,.16);close(next.dimensions.outlet_radius,hubRadius);
""")


def test_tangent_slider_limits_follow_the_physical_diameter():
    from copy import deepcopy
    import json
    from turbodash.apps.app_impeller import controls, model, wall_handles

    baseline = model.default_config()
    paths = [
        f"{wall}.{end}_tangent_length_m"
        for wall in ("hub", "shroud")
        for end in ("inlet", "outlet")
    ] + ["dimensions.outlet_radius"]
    specs = {path: controls.FIELD_SPECS[path] for path in paths}
    values = [
        controls.to_display(path, controls.get_value(baseline, path)) for path in paths
    ]
    changed = deepcopy(baseline)
    changed["dimensions"]["outlet_radius"] *= 1.1
    expected = {
        f"{wall}.{end}_tangent_length_m": 1000
        * wall_handles.tangent_length_maximum(changed)
        for wall in ("hub", "shroud")
        for end in ("inlet", "outlet")
    }
    run_client(
        "const baseline="
        + json.dumps(baseline)
        + ";const paths="
        + json.dumps(paths)
        + ";const specs="
        + json.dumps(specs)
        + ";const values="
        + json.dumps(values)
        + ";const expected="
        + json.dumps(expected)
        + ";"
        + r"""
const numberIds=paths.map(path=>({type:'impeller-number',path}));
const sliderIds=paths.map(path=>({type:'impeller-slider',path}));
const changed=values.slice();changed[4]*=1.1;
dc.callback_context={triggered_id:numberIds[4],triggered:[{prop_id:JSON.stringify(numberIds[4])+'.value'}]};
app.edit(changed,values,baseline.rake.mode,baseline.sections[0].camberline.interpolation,0,null,
  baseline,0,baseline,specs,numberIds,sliderIds,0);
for(const [path,maximum] of Object.entries(expected)) {
  const update=updates.find(u=>u.id.type==='impeller-slider' && u.id.path===path && 'max' in u.props);
  assert(update,'missing dynamic tangent bound for '+path);
  assert(Math.abs(update.props.max-maximum)<1e-10,'browser and backend physical bounds differ for '+path);
}
"""
    )


FAMILY_CLIENT_SETUP = r"""
const copy=value=>JSON.parse(JSON.stringify(value));
const baseline={dimensions:{axial_length:.12},hub:{bow:.025},shroud:{bow:-.02},
  control_point_displacements:{},rake:{mode:'trailing_edge',angle_deg:0},
  sections:[{camberline:{interpolation:'angle',inlet_metal_angle_deg:-30}}]};
const paths=['hub.bow','shroud.bow','sections.0.camberline.inlet_metal_angle_deg'];
const specs=Object.fromEntries(paths.map((path,index)=>[path,{scale:1,min:index===2?-80:-.25,max:index===2?20:.25}]));
const numberIds=paths.map(path=>({type:'impeller-number',path}));
const sliderIds=paths.map(path=>({type:'impeller-slider',path}));
const values=config=>[config.hub.bow,config.shroud.bow,config.sections[0].camberline.inlet_metal_angle_deg];
function edit(trigger,replacement=null,options={}) {
  const config=options.draft||window.__impellerDraftState?.config||baseline;
  const numbers=options.values||values(config);
  dc.callback_context={triggered_id:trigger,
    triggered:[{prop_id:(typeof trigger==='string'?trigger:JSON.stringify(trigger))+'.value'}]};
  return app.edit(numbers,values(config),'trailing_edge','angle',0,replacement,config,
    options.revision??window.__impellerDraftRevision??0,baseline,specs,numberIds,sliderIds,
    options.wall??window.__turbodashWallRevision??0);
}
function requestFamily(family) {
  const result=app.selectFamily(family);
  if(result===noUpdate)return noUpdate;
  return updates.filter(update=>update.id==='impeller-config-replacement').at(-1).props.data;
}
"""


def test_family_selection_changes_fields_and_preserves_inactive_shape_values():
    run_client(FAMILY_CLIENT_SETUP + r"""
let result=edit('impeller-config-replacement',requestFamily('cubic_bezier'));
assert.equal(result[0].meridional_family,'cubic_bezier');assert.equal(result[2],1);
assert.equal(result[0].hub.bow,.025);assert.equal(result[0].shroud.bow,-.02);
assert(updates.some(u=>u.id==='impeller-hub-bow-controls' && u.props.style.display==='none'));
updates.length=0;
result=edit('impeller-config-replacement',requestFamily('ellipse'));
assert.equal(result[0].meridional_family,'ellipse');assert.equal(result[2],2);
assert(updates.some(u=>u.id==='impeller-hub-wall-controls' && u.props.style.display==='none'));
assert(updates.some(u=>u.id==='impeller-shroud-wall-controls' && u.props.style.display==='none'));
updates.length=0;
result=edit('impeller-config-replacement',requestFamily('quintic_bezier'));
assert.equal(result[0].meridional_family,'quintic_bezier');
assert.equal(result[0].hub.bow,.025);assert.equal(result[0].shroud.bow,-.02);
assert(!updates.some(u=>u.id==='impeller-hub-bow-controls'),'already-hidden bow controls need no redundant Dash update');
updates.length=0;
result=edit('impeller-config-replacement',requestFamily('smooth_bezier'));
assert.equal(result[0].hub.bow,.025);assert.equal(result[0].shroud.bow,-.02);
assert(updates.some(u=>u.id==='impeller-hub-bow-controls' && u.props.style.display==='block'));
assert(updates.some(u=>u.id==='impeller-shroud-bow-controls' && u.props.style.display==='block'));
assert.equal(requestFamily('smooth_bezier'),noUpdate,'synchronized dropdown must not feed back');
assert(!updates.some(u=>typeof u.id==='string' && u.id.endsWith('-bow-enabled')));
""")


def test_family_visibility_is_immediate_changed_only_and_rehydrates_remounted_controls():
    run_client(FAMILY_CLIENT_SETUP + r"""
const nodes=new Map(),paint=[];let observe;
function mount(id,display='') {
 const style={_display:display};Object.defineProperty(style,'display',{
   get(){return this._display;},set(value){paint.push({id,value});this._display=value;}});
 const node={nodeType:1,style,dataset:{},matches:()=>false,querySelector:()=>null,
   closest:()=>({className:'impeller-sidebar'})};nodes.set(id,node);return node;
}
global.document={body:{},getElementById:id=>nodes.get(id),querySelectorAll:()=>[]};
global.MutationObserver=class {constructor(callback){observe=callback;}observe(){}};
for(const id of ['impeller-hub-bow-controls','impeller-shroud-bow-controls',
 'impeller-hub-wall-controls','impeller-shroud-wall-controls'])mount(id);
let result=edit('impeller-config-replacement',requestFamily('cubic_bezier'));
assert.equal(nodes.get('impeller-hub-bow-controls').style.display,'none');
assert(!updates.some(u=>u.props.style),'presentation must not rebuild Dash layout');
const painted=paint.length;
app.accept({valid:true,revision:result[1],fingerprint:'first',config:result[0],plots:{},metrics:[],warnings:[]},result[1]);
assert.equal(paint.length,painted,'accepting the same family does not repaint visibility');
edit('impeller-config-replacement',requestFamily('smooth_bezier'));
edit('impeller-config-replacement',requestFamily('cubic_bezier'));
assert.equal(nodes.get('impeller-hub-bow-controls').style.display,'none','rapid A/B/A uses the latest family');
const mounted=mount('impeller-hub-bow-controls','block');
observe([{addedNodes:[mounted]}]);assert.equal(mounted.style.display,'none');
result=edit('impeller-reset');
assert.equal(nodes.get('impeller-hub-bow-controls').style.display,'block','reset restores baseline presentation');
assert.equal(result.length,8);
assert.equal(result[3],'Updating geometry\u2026');assert.deepEqual(result.slice(4,7),['',true,true]);
assert(!updates.some(u=>['impeller-status','impeller-error','impeller-stl-status'].includes(u.id)),
 'transaction status is batched with normal callback outputs');
""")


def test_family_selection_uses_latest_draft_and_discards_superseded_choices():
    run_client(FAMILY_CLIENT_SETUP + r"""
const older=requestFamily('ellipse'),latest=requestFamily('cubic_bezier');
edit(numberIds[2],null,{values:[.025,-.02,-35]});
const result=edit('impeller-config-replacement',latest,{draft:baseline,revision:0,wall:0});
assert.equal(result[0].sections[0].camberline.inlet_metal_angle_deg,-35);
assert.equal(result[0].meridional_family,'cubic_bezier');
assert(edit('impeller-config-replacement',older).every(value=>value===noUpdate));
const queued=requestFamily('ellipse');
edit('impeller-reset');
assert(edit('impeller-config-replacement',queued).every(value=>value===noUpdate));
assert.deepEqual(window.__impellerDraftState.config,baseline);
""")


def test_hidden_bow_input_does_not_change_bow_free_geometry():
    run_client(FAMILY_CLIENT_SETUP + r"""
edit('impeller-config-replacement',requestFamily('cubic_bezier'));
let result=edit(numberIds[0],null,{values:[.03,-.02,-30]});
assert(result.every(value=>value===noUpdate));
assert.equal(window.__impellerDraftState.config.hub.bow,.025);
edit('impeller-config-replacement',requestFamily('ellipse'));
result=edit(numberIds[1],null,{values:[.025,.04,-30]});
assert(result.every(value=>value===noUpdate));
assert.equal(window.__impellerDraftState.config.shroud.bow,-.02);
edit('impeller-config-replacement',requestFamily('quintic_bezier'));
result=edit(numberIds[0],null,{values:[.04,-.02,-30]});
assert(result.every(value=>value===noUpdate));
assert.equal(window.__impellerDraftState.config.hub.bow,.025);
""")


def test_changing_angle_preserves_precise_cartesian_length_and_slider_intent():
    import json
    from turbodash.apps.app_impeller import controls, model

    baseline = model.default_config()
    baseline["hub"]["inlet_tangent_length_m"] = 0.045
    paths = ["hub.inlet_angle_deg", "hub.inlet_tangent_length_m"]
    specs = {path: controls.FIELD_SPECS[path] for path in paths}
    run_client(
        "const baseline="
        + json.dumps(baseline)
        + ";const paths="
        + json.dumps(paths)
        + ";const specs="
        + json.dumps(specs)
        + ";"
        + r"""
const numberIds=paths.map(path=>({type:'impeller-number',path}));
const sliderIds=paths.map(path=>({type:'impeller-slider',path}));
const exact=59.5292995770941;
function edit(id,numbers,sliders) {
  dc.callback_context={triggered_id:id,triggered:[{prop_id:JSON.stringify(id)+'.value'}]};
  return app.edit(numbers,sliders,baseline.rake.mode,baseline.sections[0].camberline.interpolation,
    0,null,baseline,0,baseline,specs,numberIds,sliderIds,0);
}
let result=edit(numberIds[1],[0,exact],[0,45]);
assert.equal(result[0].hub.inlet_tangent_length_m,exact/1000);
updates.length=0;
result=edit(numberIds[0],[30,exact],[0,exact]);
assert.equal(result[0].hub.inlet_angle_deg,30);
assert.equal(result[0].hub.inlet_tangent_length_m,exact/1000);
assert(!updates.some(u=>u.id.type==='impeller-slider' && u.id.path===paths[1] && 'max' in u.props),
  'the Cartesian length range must not depend on angle');
// A controlled slider can round the supplied millimetre value to its step.
result=edit(sliderIds[1],[30,exact],[30,59.53]);
assert(result.every(value=>value===noUpdate));
assert.equal(window.__impellerDraftState.config.hub.inlet_tangent_length_m,exact/1000);
// An actual pointer/keyboard interaction remains an intentional length edit.
window.__impellerSliderIntent(sliderIds[1]);
result=edit(sliderIds[1],[30,exact],[30,59.54]);
assert.equal(result[0].hub.inlet_tangent_length_m,59.54/1000);
"""
    )


def test_wall_preview_paints_python_values_without_publishing_draft_inputs():
    run_client(r"""
const number={value:'125',isConnected:true};
const attrs={'aria-valuenow':'125','aria-valuemin':'10','aria-valuemax':'300'};
const handle={style:{left:'40%'},isConnected:true,
  getAttribute:name=>attrs[name] ?? null,setAttribute:(name,value)=>{attrs[name]=String(value);},
  removeAttribute:name=>{delete attrs[name];}};
const track={style:{width:'40%'},isConnected:true};
const slider={querySelector:selector=>selector==='[role="slider"]' ? handle:track};
global.document={getElementById:id=>JSON.parse(id).type==='impeller-number' ? number:slider};
const path='dimensions.hub_outlet_axial_position';
const packet={control_values:{[path]:132.123456789},control_limits:{[path]:{min:10,max:300}}};
window.__impellerDraftRevision=7;
window.__impellerPreviewFields(packet);
assert.equal(number.value,'132.123456789');
assert.equal(attrs['aria-valuenow'],'132.123456789');
assert.equal(window.__impellerDraftRevision,7);
assert.equal(updates.length,0,'preview DOM values must not publish Dash properties');
window.__impellerPreviewFields(null);
assert.equal(number.value,'125');assert.equal(handle.style.left,'40%');
assert.equal(track.style.width,'40%');assert.equal(attrs['aria-valuenow'],'125');
window.__impellerPreviewFields(packet);
window.__impellerPreviewFields(null,{accepted:true});
assert.equal(number.value,'132.123456789','acceptance leaves final synchronization to the committed draft');
window.__impellerPreviewFields(packet);
window.__impellerPreviewFields(null,{disposed:true,restore:{
  control_values:{[path]:128.5},control_limits:{[path]:{min:10,max:300}}}});
assert.equal(number.value,'128.5','a superseding scene restores its own Python values');
assert.equal(attrs['aria-valuenow'],'128.5');
""")


def test_angle_commit_merges_only_camber_and_rejects_stale_sources():
    run_client(r"""
const source={sections:[{camberline:{inlet_metal_angle_deg:-30},thickness:{maximum_thickness_m:.01}},{camberline:{inlet_metal_angle_deg:-50},thickness:{maximum_thickness_m:.02}}],dimensions:{axial_length:.1}};
const current=JSON.parse(JSON.stringify(source));current.sections[0].thickness.maximum_thickness_m=.012;current.dimensions.axial_length=.12;
window.__impellerDraftState={config:current,revision:7,wallRevision:2};
const candidate=JSON.parse(JSON.stringify(source));candidate.sections[0].camberline.inlet_metal_angle_deg=-35;
assert(window.__impellerCommitAngleEdit(candidate,source));
const replacement=updates.at(-1).props.data;
assert.equal(replacement.base_revision,7);
assert.equal(replacement.config.sections[0].thickness.maximum_thickness_m,.012);
assert.equal(replacement.config.dimensions.axial_length,.12);
assert.equal(replacement.config.sections[0].camberline.inlet_metal_angle_deg,-35);
current.sections[1].camberline.inlet_metal_angle_deg=-55;
assert.equal(window.__impellerCommitAngleEdit(candidate,source),false);
""")


def test_angle_family_seeding_retries_after_a_concurrent_angle_edit():
    run_client(r"""
const copy=x=>JSON.parse(JSON.stringify(x));
const source={sections:[{camberline:{inlet_metal_angle_deg:-30}},{camberline:{inlet_metal_angle_deg:-50}}]};
window.__impellerDraftState={config:source,revision:3};
const requests=[];
global.fetch=async(url,options)=>{
  const body=JSON.parse(options.body);requests.push(body);
  if(requests.length===1) {
    const latest=copy(source);latest.sections[0].camberline.inlet_metal_angle_deg=-37;
    window.__impellerDraftState={config:latest,revision:4};
  }
  const candidate=copy(body.config);candidate.sections.forEach(section=>section.camberline.family=body.family);
  return {ok:true,json:async()=>({config:candidate})};
};
(async()=>{
 const result=await app.selectMetalAngleFamily('quartic_bezier');
 assert.equal(requests.length,2);
 assert.equal(result.family,'quartic_bezier');
 const replacement=updates.filter(item=>item.id==='impeller-config-replacement').at(-1).props.data;
 assert.equal(replacement.base_revision,4);
 assert.equal(replacement.config.sections[0].camberline.inlet_metal_angle_deg,-37);
})().catch(error=>{console.error(error);process.exitCode=1;});
""")


def test_thickness_commit_merges_only_thickness_and_rejects_stale_sources():
    run_client(r"""
const source={sections:[{camberline:{inlet_metal_angle_deg:-30},thickness:{maximum_thickness_m:.01}},{camberline:{inlet_metal_angle_deg:-50},thickness:{maximum_thickness_m:.02}}],dimensions:{axial_length:.1}};
const current=JSON.parse(JSON.stringify(source));current.sections[0].camberline.inlet_metal_angle_deg=-37;current.dimensions.axial_length=.12;
window.__impellerDraftState={config:current,revision:7};
const candidate=JSON.parse(JSON.stringify(source));candidate.sections.forEach(section=>section.thickness.family='naca');
assert(window.__impellerCommitThicknessEdit(candidate,source));
const replacement=updates.at(-1).props.data;
assert.equal(replacement.base_revision,7);
assert.equal(replacement.config.sections[0].camberline.inlet_metal_angle_deg,-37);
assert.equal(replacement.config.dimensions.axial_length,.12);
assert.equal(replacement.config.sections[0].thickness.family,'naca');
current.sections[1].thickness.maximum_thickness_m=.025;
assert.equal(window.__impellerCommitThicknessEdit(candidate,source),false);
""")


def test_hidden_thickness_field_notifications_do_not_change_the_draft():
    run_client(r"""
const baseline={dimensions:{axial_length:.1},hub:{},shroud:{},control_point_displacements:{},
 disk:{nose_length_m:0,bore_radius_m:0},rake:{mode:'free',angle_deg:0},
 sections:[{camberline:{interpolation:'angle'},thickness:{family:'naca',maximum_thickness_m:.01}},
 {camberline:{interpolation:'angle'},thickness:{family:'naca',maximum_thickness_m:.02}}]};
const path='sections.0.thickness.leading_edge_radius_m';
const number={type:'impeller-number',path},slider={type:'impeller-slider',path};
const specs={[path]:{scale:1000,min:.01,max:5,thickness_families:['impeller']}};
dc.callback_context={triggered_id:number,triggered:[{prop_id:JSON.stringify(number)+'.value'}]};
const result=app.edit([4],[.2],'free','angle',0,null,baseline,0,baseline,specs,[number],[slider],0);
assert(result.every(value=>value===noUpdate));
assert(!('leading_edge_radius_m' in baseline.sections[0].thickness));
""")


def test_thickness_family_seeding_retries_after_a_concurrent_thickness_edit():
    run_client(r"""
const copy=x=>JSON.parse(JSON.stringify(x));
const source={sections:[{thickness:{maximum_thickness_m:.01}},{thickness:{maximum_thickness_m:.02}}]};
window.__impellerDraftState={config:source,revision:3};
const requests=[];
global.fetch=async(url,options)=>{
 const body=JSON.parse(options.body);requests.push(body);
 if(requests.length===1) {const latest=copy(source);latest.sections[0].thickness.maximum_thickness_m=.0123456789;window.__impellerDraftState={config:latest,revision:4};}
 const candidate=copy(body.config);candidate.sections.forEach(section=>section.thickness.family=body.family);
 return {ok:true,json:async()=>({config:candidate})};
};
(async()=>{
 const result=await app.selectThicknessFamily('naca');
 assert.equal(requests.length,2);assert.equal(result.family,'naca');
 const replacement=updates.filter(item=>item.id==='impeller-config-replacement').at(-1).props.data;
 assert.equal(replacement.base_revision,4);
 assert.equal(replacement.config.sections[0].thickness.maximum_thickness_m,.0123456789);
})().catch(error=>{console.error(error);process.exitCode=1;});
""")


def test_normalized_numeric_edit_changes_active_ratio_without_unit_conversion():
    run_client(r"""
const baseline={dimensions:{axial_length:.1},hub:{},shroud:{},control_point_displacements:{},disk:{nose_length_m:0,bore_radius_m:0},rake:{mode:'free',angle_deg:0},
sections:[{camberline:{interpolation:'angle'},thickness:{family:'naca',specification:'normalized',maximum_thickness_ratio:.02,maximum_thickness_m:.006}},
{camberline:{interpolation:'angle'},thickness:{family:'denton',maximum_thickness_m:.007}}]};
const path='sections.0.thickness.maximum_thickness_m',number={type:'impeller-number',path},slider={type:'impeller-slider',path};
const exact=.03123456789,specs={[path]:{scale:1000,min:.1,max:15,thickness_families:['denton','naca']}};
dc.callback_context={triggered_id:number,triggered:[{prop_id:JSON.stringify(number)+'.value'}]};
const result=app.edit([exact],[.02],'free','angle',0,null,baseline,0,baseline,specs,[number],[slider],0);
assert.equal(result[0].sections[0].thickness.maximum_thickness_ratio,exact);
assert.equal(result[0].sections[0].thickness.maximum_thickness_m,.006);
assert.deepEqual(result[0].sections[1],baseline.sections[1]);
assert.equal(updates.find(u=>u.id.type==='impeller-slider').props.value,exact);
""")


def test_returning_to_original_family_or_units_cancels_inflight_choice():
    run_client(r"""
const source={sections:[{camberline:{family:'turning'},thickness:{family:'denton'}},{camberline:{family:'turning'},thickness:{family:'denton'}}]};
window.__impellerDraftState={config:source,revision:1};
let release;global.fetch=()=>new Promise(resolve=>{release=resolve});
(async()=>{
for(const [method,requested,original,group,key] of [
 ['selectMetalAngleFamily','quartic_bezier','turning','camberline','family'],
 ['selectThicknessFamily','naca','denton','thickness','family'],
 ['selectThicknessSpecification','normalized','dimensional','thickness','specification']]){
 updates.length=0;
 const pending=app[method](requested);
 await app[method](original);
 const candidate=JSON.parse(JSON.stringify(source));candidate.sections[0][group][key]=requested;
 release({ok:true,json:async()=>({config:candidate})});
 assert.equal(await pending,noUpdate);
 assert(!updates.some(u=>u.id==='impeller-config-replacement'));
}
})().catch(error=>{console.error(error);process.exitCode=1;});
""")


def test_unit_conversion_retries_after_channel_metric_changes():
    run_client(r"""
const copy=x=>JSON.parse(JSON.stringify(x));
const source={dimensions:{axial_length:.1},sections:[{thickness:{family:'naca',maximum_thickness_m:.006}},{thickness:{family:'denton',maximum_thickness_m:.007}}]};
window.__impellerDraftState={config:source,revision:1};
const requests=[];global.fetch=async(url,options)=>{
 const body=JSON.parse(options.body);requests.push(body);
 if(requests.length===1){const latest=copy(source);latest.dimensions.axial_length=.2;window.__impellerDraftState={config:latest,revision:2};}
 const candidate=copy(body.config);candidate.sections[0].thickness.specification='normalized';
 candidate.sections[0].thickness.maximum_thickness_ratio=.006/body.config.dimensions.axial_length;
 return {ok:true,json:async()=>({config:candidate})};
};
(async()=>{
 const result=await app.selectThicknessSpecification('normalized');
 assert.equal(requests.length,2);assert.equal(result.specification,'normalized');
 const replacement=updates.filter(u=>u.id==='impeller-config-replacement').at(-1).props.data;
 assert.equal(replacement.base_revision,2);assert.equal(replacement.config.dimensions.axial_length,.2);
 assert.equal(replacement.config.sections[0].thickness.maximum_thickness_ratio,.03);
})().catch(error=>{console.error(error);process.exitCode=1;});
""")


FAMILY_POLICY_SETUP = r"""
const copy=x=>JSON.parse(JSON.stringify(x));
const source={sections:[
 {camberline:{family:'turning',interpolation:'angle',inlet_metal_angle_deg:-31},thickness:{family:'denton',maximum_thickness_m:.006}},
 {camberline:{family:'turning',interpolation:'angle',inlet_metal_angle_deg:-41},thickness:{family:'denton',maximum_thickness_m:.007}},
 {camberline:{family:'turning',interpolation:'angle',inlet_metal_angle_deg:-51},thickness:{family:'denton',maximum_thickness_m:.008}}]};
window.__impellerDraftState={config:source,revision:7};
const requests=[];
function result(body,url) {
 const candidate=copy(body.config),group=url.includes('angles')?'camberline':'thickness';
 const indexes=body.section==='all'?candidate.sections.map((_,i)=>i):[body.section==='shroud'?candidate.sections.length-1:0];
 for(const index of indexes) candidate.sections[index][group].family=body.family;
 if(group==='camberline'&&body.section==='all'&&body.family==='turning') {
   const reference=candidate.sections[body.reference_section==='shroud'?candidate.sections.length-1:0].camberline.interpolation;
   for(const section of candidate.sections) section.camberline.interpolation=reference;
 }
 return {ok:true,json:async()=>({config:candidate})};
}
global.fetch=async(url,options)=>{const body=JSON.parse(options.body);requests.push(body);return result(body,url);};
"""


def test_shared_family_selection_applies_all_sections_with_independent_values():
    run_client(FAMILY_POLICY_SETUP + r"""
(async()=>{
 const before=copy(source);
 await app.selectMetalAngleFamily('quartic_bezier');
 assert.equal(requests.length,1);assert.equal(requests[0].section,'all');assert.equal(requests[0].reference_section,'hub');
 const next=updates.filter(u=>u.id==='impeller-config-replacement').at(-1).props.data.config;
 assert(next.sections.every(section=>section.camberline.family==='quartic_bezier'));
 assert.deepEqual(next.sections.map(s=>s.camberline.inlet_metal_angle_deg),[-31,-41,-51]);
 assert.deepEqual(next.sections.map(s=>s.thickness),source.sections.map(s=>s.thickness));
 assert.deepEqual(source,before);
})().catch(error=>{console.error(error);process.exitCode=1;});
""")


def test_independent_family_controls_are_completely_removed():
    run_client(r"""
assert.equal(app.selectAngleMixedFamilies,undefined);
assert.equal(app.selectThicknessMixedFamilies,undefined);
assert.equal(window.__impellerFamilyPolicy,undefined);
""")


def test_family_selection_from_shroud_updates_every_span_control():
    run_client(FAMILY_POLICY_SETUP + r"""
source.sections[1].camberline.family='quartic_bezier';
source.sections[2].camberline.interpolation='slope';window.__impellerSection='shroud';
(async()=>{
 await app.selectMetalAngleFamily('turning');
 assert.equal(requests[0].section,'all');assert.equal(requests[0].reference_section,'shroud');
 const next=updates.filter(u=>u.id==='impeller-config-replacement').at(-1).props.data.config;
 assert(next.sections.every(s=>s.camberline.family==='turning'&&s.camberline.interpolation==='slope'));
 assert.deepEqual(next.sections.map(s=>s.camberline.inlet_metal_angle_deg),[-31,-41,-51]);
})().catch(error=>{console.error(error);process.exitCode=1;});
""")


def test_later_shared_choice_cancels_an_inflight_family_request():
    run_client(FAMILY_POLICY_SETUP + r"""
let release;global.fetch=(url,options)=>{const body=JSON.parse(options.body);requests.push(body);return new Promise(resolve=>{release=()=>resolve(result(body,url));});};
(async()=>{
 const pending=app.selectThicknessFamily('naca');
 assert.equal(await app.selectThicknessFamily('denton'),noUpdate);
 release();assert.equal(await pending,noUpdate);
 assert.equal(requests.length,1);
 assert(!updates.some(u=>u.id==='impeller-config-replacement'));
})().catch(error=>{console.error(error);process.exitCode=1;});
""")


def test_shared_family_request_survives_section_presentation_sync():
    run_client(FAMILY_POLICY_SETUP + r"""
let release;global.fetch=(url,options)=>{const body=JSON.parse(options.body);requests.push(body);return new Promise(resolve=>{release=()=>resolve(result(body,url));});};
(async()=>{
 const pending=app.selectMetalAngleFamily('quartic_bezier');
 window.__impellerSelectSection('shroud');
 assert.equal(window.__impellerMetalAngleFamilyView,'quartic_bezier');
 assert.equal(await app.selectMetalAngleFamily('quartic_bezier'),noUpdate);
 assert.equal(requests.length,1);assert.equal(requests[0].reference_section,'hub');
 release();await pending;
 const next=updates.filter(u=>u.id==='impeller-config-replacement').at(-1).props.data.config;
 assert(next.sections.every(s=>s.camberline.family==='quartic_bezier'));
})().catch(error=>{console.error(error);process.exitCode=1;});
""")


def test_turning_family_selection_is_shared_despite_inactive_interpolation():
    run_client(FAMILY_POLICY_SETUP + r"""
source.sections.forEach(s=>s.camberline.family='quartic_bezier');source.sections[2].camberline.interpolation='slope';
(async()=>{
 await app.selectMetalAngleFamily('turning');
 assert.equal(requests[0].section,'all');
})().catch(error=>{console.error(error);process.exitCode=1;});
""")


def test_trailing_edge_choice_is_shared_with_independent_section_values():
    run_client(r"""
const copy=x=>JSON.parse(JSON.stringify(x));
const source={sections:[{camberline:{family:'turning'},thickness:{family:'naca',maximum_thickness_m:.006}},
 {camberline:{family:'turning'},thickness:{family:'naca',maximum_thickness_m:.0048}}]};
window.__impellerDraftState={config:source,revision:3};window.__impellerSection='shroud';
const requests=[];
global.fetch=async(url,options)=>{
 const body=JSON.parse(options.body);requests.push({url,body});
 const next=copy(body.config);next.sections.forEach(s=>s.thickness.trailing_edge_shape=body.trailing_edge_shape);
 return {ok:true,json:async()=>({config:next})};
};
(async()=>{
 await app.selectTrailingEdgeShape('rounded');
 assert.equal(requests.length,1);assert(requests[0].url.endsWith('/trailing_edge'));
 assert.equal(requests[0].body.section,'all');assert.equal(requests[0].body.trailing_edge_shape,'rounded');
 const next=updates.filter(u=>u.id==='impeller-config-replacement').at(-1).props.data.config;
 assert(next.sections.every(s=>s.thickness.trailing_edge_shape==='rounded'));
 assert.deepEqual(next.sections.map(s=>s.thickness.maximum_thickness_m),[.006,.0048]);
 assert.equal(source.sections[1].thickness.trailing_edge_shape,undefined);
 window.__impellerDraftState={config:next,revision:4};window.__impellerSelectSection('hub');
 assert.equal(window.__impellerTrailingEdgeView,'rounded');
 assert.equal(requests.length,1);
})().catch(error=>{console.error(error);process.exitCode=1;});
""")


def test_completed_trailing_finish_choice_does_not_override_undo_presentation():
    run_client(r"""
const copy=x=>JSON.parse(JSON.stringify(x));
const source={sections:[{camberline:{family:'turning'},thickness:{family:'naca'}},{camberline:{family:'turning'},thickness:{family:'naca'}}]};
window.__impellerDraftState={config:source,revision:1};let requests=0;
global.fetch=async(url,options)=>{requests++;const body=JSON.parse(options.body),next=copy(body.config);next.sections.forEach(s=>s.thickness.trailing_edge_shape=body.trailing_edge_shape);return {ok:true,json:async()=>({config:next})};};
(async()=>{
 await app.selectTrailingEdgeShape('rounded');
 const replacement=updates.filter(u=>u.id==='impeller-config-replacement').at(-1).props.data;
 window.__impellerDraftState={config:replacement.config,revision:2};window.__impellerSelectSection('hub');
 assert.equal(window.__impellerFamilySelections.choices['edge:all'],undefined);
 window.__impellerDraftState={config:source,revision:3};window.__impellerSelectSection('shroud');
 assert.equal(window.__impellerTrailingEdgeView,'cut_off');
 assert.equal(updates.filter(u=>u.id==='impeller-naca-trailing-edge-shape').at(-1).props.value,'cut_off');
 assert.equal(requests,1);
})().catch(error=>{console.error(error);process.exitCode=1;});
""")


def test_pending_units_stay_with_their_section_and_complete_while_hidden():
    run_client(r"""
const copy=x=>JSON.parse(JSON.stringify(x));
const source={sections:[{camberline:{family:'turning'},thickness:{family:'naca'}},{camberline:{family:'turning'},thickness:{family:'naca'}}]};
window.__impellerDraftState={config:source,revision:1};window.__impellerSelectSection('hub');
let release,requests=0;global.fetch=async(url,options)=>{requests++;const body=JSON.parse(options.body);return new Promise(resolve=>{release=()=>{const next=copy(body.config);next.sections[0].thickness.specification=body.specification;resolve({ok:true,json:async()=>({config:next})});};});};
(async()=>{
 const pending=app.selectThicknessSpecification('normalized');
 assert.equal(window.__impellerThicknessSpecificationView,'normalized');
 window.__impellerSelectSection('shroud');
 assert.equal(window.__impellerThicknessSpecificationView,'dimensional');
 assert.equal(updates.filter(u=>u.id==='impeller-thickness-specification').at(-1).props.value,'dimensional');
 window.__impellerSelectSection('hub');
 assert.equal(window.__impellerThicknessSpecificationView,'normalized');
 assert.equal(await app.selectThicknessSpecification('normalized'),noUpdate);
 assert.equal(requests,1);window.__impellerSelectSection('shroud');
 release();await pending;
 const next=updates.filter(u=>u.id==='impeller-config-replacement').at(-1).props.data.config;
 window.__impellerDraftState={config:next,revision:2};window.__impellerSelectSection('shroud');
 assert.equal(window.__impellerFamilySelections.choices['specification:hub'],undefined);
 assert.equal(window.__impellerThicknessSpecificationView,'dimensional');
 window.__impellerSelectSection('hub');assert.equal(window.__impellerThicknessSpecificationView,'normalized');
 window.__impellerDraftState={config:source,revision:3};window.__impellerSelectSection('hub');
 assert.equal(window.__impellerThicknessSpecificationView,'dimensional');
 assert.equal(requests,1);
})().catch(error=>{console.error(error);process.exitCode=1;});
""")
