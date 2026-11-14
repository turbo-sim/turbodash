"""View-only section requests remain coalesced and tied to accepted geometry."""

from importlib.util import find_spec
from pathlib import Path
import shutil
import subprocess

import pytest


SOURCE = (
    Path(__file__).resolve().parents[1]
    / "turbodash/apps/app_impeller/assets/impeller_geometry_plots.js"
)


def run_client(script):
    node = shutil.which("node")
    if not node:
        module = find_spec("playwright")
        if module and module.origin:
            candidate = Path(module.origin).parent / "driver/node.exe"
            if candidate.is_file():
                node = str(candidate)
    if not node:
        pytest.skip("Node.js is needed for client request checks")
    setup = r"""
const fs=require('fs'),vm=require('vm'),assert=require('assert');
const updates=[],requests=[],errorNode={textContent:''};
global.document={readyState:'loading',addEventListener(){},getElementById(id){return id==='impeller-error'?errorNode:null;}};
global.window={dash_clientside:{set_props:(id,props)=>{updates.push({id,props});if(id==='impeller-error')errorNode.textContent=props.children;}}};
global.requestAnimationFrame=callback=>setImmediate(callback);
global.fetch=(url,options)=>new Promise(resolve=>requests.push({url,body:JSON.parse(options.body),resolve}));
vm.runInThisContext(fs.readFileSync(process.argv[1],'utf8'));
const api=window.__impellerGeometryPlots,app=window.dash_clientside.impeller,state=window.__impellerProfileView;
const packet=(span,fingerprint='first')=>({kind:'profiles',span,fingerprint,curves:{section:{conformal:[[0,0],[1,0]]}}});
function accept(fingerprint='first',revision=0){window.__impellerAccepted={fingerprint,revision,config:{design:fingerprint}};api.update('profiles',packet(0,fingerprint));}
async function flush(){for(let i=0;i<8;i++)await new Promise(resolve=>setImmediate(resolve));}
async function respond(index,span,fingerprint='first',error){requests[index].resolve({ok:!error,json:async()=>error?{error}:{span,fingerprint,geometry_plot:packet(span,fingerprint)}});await flush();}
(async()=>{
"""
    result = subprocess.run(
        [
            node,
            "-e",
            setup + script + "\n})().catch(error=>{console.error(error);process.exitCode=1;});",
            str(SOURCE),
        ],
        text=True,
        capture_output=True,
    )
    assert result.returncode == 0, result.stdout + result.stderr


def test_continuous_span_requests_keep_only_latest_and_reuse_cached_sections():
    run_client(r"""
accept();const accepted=JSON.stringify(window.__impellerAccepted);
assert.equal(requests.length,0);
app.profileSpanOptions(.3);
for(const value of [.4,.5,.6,.75,.75])app.profileSpanOptions(value);
assert.equal(requests.length,1);assert.equal(state.queued.span,.75);
await respond(0,.3);
assert.equal(state.display.span,0);assert.equal(requests.length,2);
assert.equal(requests[1].body.span,.75);
await respond(1,.75);
assert.equal(state.display.span,.75);assert.equal(state.applied,1);
app.profileSpanOptions(.3);
assert.equal(state.display.span,.3);assert.equal(requests.length,2);
for(const view of ['conformal','local_circumference','xy','yz','zx'])app.geometryViewOptions(view,4);
api.setOptions({section:'shroud'});
assert.equal(state.display.span,.3);assert.equal(api.options.profileSpan,.3);
assert.equal(requests.length,2);assert.equal(JSON.stringify(window.__impellerAccepted),accepted);
assert.equal(updates.filter(item=>item.id==='impeller-profile-span-value').at(-1).props.children,'0.30');
""")


def test_native_bundle_shares_maps_and_rejects_superseded_revisions():
    run_client(r"""
global.CustomEvent=class {constructor(type,options){this.type=type;this.detail=options?.detail;}};
window.dispatchEvent=()=>{};
accept('first',3);
const maps={hub:{u:[0,1],m:[0,100]}},meridional={revision:3};
const bundle={revision:3,fingerprint:'first',plots:{maps,angles:{kind:'angles'},thickness:{kind:'thickness'},profiles:packet(0)},meridional};
assert.equal(app.renderGeometryPlots(bundle),3);
assert.strictEqual(api.packets.angles.maps,maps);assert.strictEqual(api.packets.thickness.maps,maps);
assert(!bundle.plots.angles.maps,'transport is not duplicated or mutated');
assert.strictEqual(window.__impellerPendingMeridional,meridional);
const displayed=api.packets.angles;
window.__impellerAccepted={revision:4,fingerprint:'newest',config:{}};
assert.equal(app.renderGeometryPlots(bundle),window.dash_clientside.no_update);
assert.strictEqual(api.packets.angles,displayed,'late native bundles retain the current scene');
assert.strictEqual(window.__impellerPendingMeridional,meridional);
""")


def test_returning_to_inflight_span_reuses_the_request_without_losing_the_result():
    run_client(r"""
accept();app.profileSpanOptions(.3);app.profileSpanOptions(.4);app.profileSpanOptions(.3);
assert.equal(requests.length,1);assert.equal(state.queued,null);
await respond(0,.3);
assert.equal(state.display.span,.3);assert.equal(state.applied,1);assert.equal(requests.length,1);
""")


def test_new_accepted_geometry_discards_old_results_and_old_cache():
    run_client(r"""
accept();app.profileSpanOptions(.5);
accept('second',1);
assert.equal(requests.length,1);assert.equal(state.queued.fingerprint,'second');
await respond(0,.5);
assert.equal(requests.length,2);assert.equal(state.applied,0);
assert.equal(state.cache.has((.5).toFixed(12)),false);
await respond(1,.5,'second');
assert.equal(state.display.fingerprint,'second');assert.equal(state.display.span,.5);
assert.equal(state.applied,1);assert.equal(window.__impellerAccepted.revision,1);
""")


def test_accepted_revision_change_keeps_an_inflight_response_from_publishing():
    run_client(r"""
accept();app.profileSpanOptions(.5);
accept('first',1);
await respond(0,.5);
assert.equal(state.applied,0);assert.equal(state.display.span,0);
assert.equal(requests.length,2);assert.equal(state.inflight.revision,1);
await respond(1,.5);
assert.equal(state.applied,1);assert.equal(state.display.span,.5);
""")


def test_section_errors_leave_geometry_unchanged_and_cached_span_recovers():
    run_client(r"""
accept();const accepted=JSON.stringify(window.__impellerAccepted);
app.profileSpanOptions(.4);
await respond(0,.4,'first','Accepted geometry is no longer cached.');
assert.equal(state.display.span,0);assert.equal(errorNode.textContent,'Accepted geometry is no longer cached.');
assert.equal(JSON.stringify(window.__impellerAccepted),accepted);
app.profileSpanOptions(0);
assert.equal(errorNode.textContent,'');assert.equal(requests.length,1);
app.profileSpanOptions(.6);
await respond(1,.6,'wrong');
assert.equal(state.display.span,0);assert.match(errorNode.textContent,/current geometry/);
app.profileSpanOptions(.7);
await respond(2,.8);
assert.equal(state.display.span,0);assert.match(errorNode.textContent,/selected span/);
app.profileSpanOptions(.9);
await respond(3,.9);
assert.equal(state.display.span,.9);assert.equal(errorNode.textContent,'');
""")
