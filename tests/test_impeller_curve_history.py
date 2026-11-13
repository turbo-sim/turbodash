"""Curve undo histories stay tied to the loaded span-control layout."""

from importlib.util import find_spec
from pathlib import Path
import shutil
import subprocess

import pytest

SOURCE = (
    Path(__file__).resolve().parents[1]
    / "turbodash/apps/app_impeller/assets/impeller_geometry_plots.js"
)


def run_history(script):
    node = shutil.which("node")
    if not node:
        module = find_spec("playwright")
        if module and module.origin:
            candidate = Path(module.origin).parent / "driver/node.exe"
            if candidate.is_file():
                node = str(candidate)
    if not node:
        pytest.skip("Node.js is needed for curve-history checks")
    setup = r"""
const fs=require('fs'),vm=require('vm'),assert=require('assert'),commits=[];
global.document={readyState:'loading',addEventListener(){},getElementById(){return null;}};
global.CustomEvent=class {constructor(type,options){this.type=type;this.detail=options?.detail;}};
global.window={dispatchEvent(){},dash_clientside:{set_props(){}},__impellerCommitAngleEdit:(candidate,source)=>{commits.push({candidate,source});return true;},__impellerCommitThicknessEdit:(candidate,source)=>{commits.push({candidate,source});return true;}};
const source=fs.readFileSync(process.argv[1],'utf8').replace("if(document.readyState==='loading')", "window.__testHistory={acceptedHistory,travel,key};if(document.readyState==='loading')");
vm.runInThisContext(source);
const {acceptedHistory,travel,key}=window.__testHistory,copy=value=>JSON.parse(JSON.stringify(value));
const section=(v,angle=-35)=>({v,camberline:{inlet_metal_angle_deg:angle},thickness:{maximum_thickness_m:.005}});
function accept(sections,revision=0){window.__impellerAccepted={config:{sections:copy(sections)},revision};window.__impellerDraftState={config:{sections:copy(sections)},revision};for(const kind of ['angles','thickness'])acceptedHistory(kind);}
"""
    result = subprocess.run(
        [node, "-e", setup + script, str(SOURCE)], text=True, capture_output=True
    )
    assert result.returncode == 0, result.stdout + result.stderr


def test_loading_more_span_controls_starts_fresh_curve_histories():
    run_history(r"""
accept([section(0),section(1,-55)]);
accept([section(0),section(.4,-45),section(1,-55)],1);
for(const state of [window.__impellerMetalAngleEditing,window.__impellerThicknessEditing]) {
 assert.equal(state.history.length,1);assert.equal(state.history[0].length,3);assert.equal(state.position,0);
}
travel('angles',false);travel('thickness',false);assert.equal(commits.length,0);
""")


def test_moving_span_controls_resets_history_even_when_count_is_unchanged():
    run_history(r"""
accept([section(0),section(.4,-45),section(1,-55)]);
accept([section(0,-36),section(.4,-45),section(1,-55)],1);
assert.equal(window.__impellerMetalAngleEditing.history.length,2);
accept([section(0,-36),section(.6,-45),section(1,-55)],2);
assert.equal(window.__impellerMetalAngleEditing.history.length,1);
assert.equal(window.__impellerMetalAngleEditing.position,0);
""")


def test_ordinary_curve_undo_preserves_thickness_and_waits_for_current_geometry():
    run_history(r"""
accept([section(0),section(1,-55)]);
const changed=[section(0,-36),section(1,-55)];accept(changed,1);
window.__impellerDraftState={config:{sections:[...changed.slice(0,1),section(.5,-45),changed[1]]},revision:2};
travel('angles',false);assert.equal(commits.length,0);
window.__impellerDraftState={config:{sections:copy(changed)},revision:1};
travel('angles',false);assert.equal(commits.length,1);
assert.equal(commits[0].candidate.sections[0].camberline.inlet_metal_angle_deg,-35);
assert.deepEqual(commits[0].candidate.sections.map(s=>s.thickness),changed.map(s=>s.thickness));
""")


def test_keyboard_preview_cannot_overwrite_a_later_reset_with_identical_parameters():
    run_history(r"""
(async()=>{
 accept([section(0),section(1,-55)]);
 let release;global.fetch=(url,options)=>new Promise(resolve=>{const body=JSON.parse(options.body);release=()=>{const candidate=copy(body.config);candidate.sections[0].thickness.maximum_thickness_m=.00505;resolve({ok:true,json:async()=>({config:candidate})});};});
 const handle={kind:'peak',section:'hub',index:0,path:'sections.0.thickness.maximum_thickness_m',sourcePosition:[.3,5],direction:[0,1]};
 key('thickness',{key:'ArrowUp',preventDefault(){}},handle,{});
 assert(window.__impellerThicknessEditing.pending);
 accept([section(0),section(1,-55)],1);
 release();for(let i=0;i<8;i++)await new Promise(resolve=>setImmediate(resolve));
 assert.equal(commits.length,0);assert.equal(window.__impellerThicknessEditing.pending,null);
 assert.equal(window.__impellerAccepted.config.sections[0].thickness.maximum_thickness_m,.005);
})().catch(error=>{console.error(error);process.exitCode=1;});
""")


def test_keyboard_control_waits_for_pending_geometry_then_commits_one_current_edit():
    run_history(r"""
(async()=>{
 accept([section(0),section(1,-55)]);let requests=0;
 global.fetch=async(url,options)=>{requests++;const body=JSON.parse(options.body),candidate=copy(body.config);candidate.sections[0].thickness.maximum_thickness_m=.00505;return {ok:true,json:async()=>({config:candidate})};};
 const handle={kind:'peak',section:'hub',index:0,path:'sections.0.thickness.maximum_thickness_m',sourcePosition:[.3,5],direction:[0,1]};
 window.__impellerDraftState.revision=1;key('thickness',{key:'ArrowUp',preventDefault(){}},handle,{});assert.equal(requests,0);
 window.__impellerDraftState.revision=0;key('thickness',{key:'ArrowUp',preventDefault(){}},handle,{});
 for(let i=0;i<8;i++)await new Promise(resolve=>setImmediate(resolve));
 assert.equal(requests,1);assert.equal(commits.length,1);assert.equal(commits[0].candidate.sections[0].thickness.maximum_thickness_m,.00505);
})().catch(error=>{console.error(error);process.exitCode=1;});
""")
