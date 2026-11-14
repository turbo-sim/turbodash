"""Native mesh scenes retain the mesh workbench's current-result guards."""

from importlib.util import find_spec
from pathlib import Path
import shutil
import subprocess

import pytest

SOURCE = Path(__file__).parents[1] / "turbodash/apps/app_impeller/assets/impeller_mesh_views.js"


def run_client(script):
    node = shutil.which("node")
    if not node:
        module = find_spec("playwright")
        candidate = Path(module.origin).parent / "driver/node.exe" if module else None
        node = str(candidate) if candidate and candidate.is_file() else None
    if not node:
        pytest.skip("Node is needed for native mesh transaction checks")
    setup = r"""
const fs=require('fs'),vm=require('vm'),assert=require('assert');
const noUpdate=Symbol('no-update'),hosts=new Map(),created=[];
global.window={dash_clientside:{no_update:noUpdate}};
global.document={readyState:'loading',addEventListener(){},getElementById:id=>hosts.get(id)};
vm.runInThisContext(fs.readFileSync(process.argv[1],'utf8'));
const client=window.dash_clientside.impellerMeshViews;
const accepted={revision:4,fingerprint:'geometry'},handle={fingerprint:'job',geometry_fingerprint:'geometry'};
const scene=coordinate=>({kind:'mesh',coordinate,fingerprint:'geometry',curves:[{segments:true,points:[[0,0],[1,0]]}],showLegend:false});
const packet={revision:4,geometry_fingerprint:'geometry',job_fingerprint:'job',option_values:[2,3],coordinate:'m',profile:scene('m'),meridional:scene('meridional'),message:'',summary:'4 cells'};
const empty={kind:'mesh',empty:true,curves:[],patches:[]};
function plots(candidate=packet,prior=packet.profile,other=packet.meridional){return client.plots(candidate,handle,true,accepted,4,'m',2,3,prior,other,'','4 cells');}
"""
    result = subprocess.run([node, "-e", setup + script, str(SOURCE)], text=True, capture_output=True)
    assert result.returncode == 0, result.stdout + result.stderr


def test_current_native_reference_remains_visible_without_a_volume_mesh():
    run_client(r"""
const result=plots();assert.strictEqual(result[0].curves,packet.profile.curves);assert.strictEqual(result[1].curves,packet.meridional.curves);
assert.equal(result[3],noUpdate);
// A reference artifact can be current while the later volume stage failed.
const reference={...packet,volume_available:false,message:'3D generation failed; reference mesh retained.'};
assert.strictEqual(plots(reference)[0].curves,packet.profile.curves);
assert.equal(plots(reference)[2],reference.message);
assert(!JSON.stringify(result).includes('scattergl'));
""")


def test_stale_native_packets_clear_once_and_repeated_empty_views_publish_nothing():
    run_client(r"""
for(const stale of [null,{...packet,revision:3},{...packet,job_fingerprint:'old'},
 {...packet,geometry_fingerprint:'old'},{...packet,coordinate:'m_prime'},
 {...packet,option_values:[3,2]}]){
 const result=plots(stale);assert.equal(result[0].empty,true);assert.equal(result[1].empty,true);
 assert.deepEqual(result[0].curves,[]);assert.deepEqual(result[0].patches,[]);
 const again=client.plots(stale,handle,true,accepted,4,'m',2,3,empty,empty,'','');
 assert(again.every(value=>value===noUpdate));
}
window.__impellerAccepted={revision:5,fingerprint:'new'};assert.equal(plots()[0].empty,true);
window.__impellerAccepted=accepted;window.__impellerDraftRevision=5;assert.equal(plots()[0].empty,true);
window.__impellerDraftRevision=4;window.__impellerWallPending=true;assert.equal(plots()[0].empty,true);
""")


def test_native_mount_reuses_shared_renderer_and_preserves_camera_in_same_chart():
    run_client(r"""
for(const kind of ['profile','meridional'])hosts.set('impeller-mesh-'+kind,{dataset:{},classes:new Set(),classList:{toggle(name,value){if(value)this.owner.classes.add(name);else this.owner.classes.delete(name);}},setAttribute(){}});
for(const host of hosts.values())host.classList.owner=host;
window.ImpellerGeometryPlot=class {
 constructor(host,settings){this.host=host;this.settings=settings;created.push(this);}
 setData(data){this.data=data;if(!this.bounds)this.bounds=[[0,0],[1,1]];return this;}
};
client.renderMeshPlots(packet.profile,packet.meridional);
assert.equal(created.length,2);assert.equal(created[0].settings.kind,'mesh-profile');
assert.strictEqual(created[0].data.curves,packet.profile.curves);
const camera=[[-3,-2],[4,5]];created[0].bounds=camera;
client.renderMeshPlots({...packet.profile,fingerprint:'next-job'},packet.meridional);
assert.strictEqual(created[0].bounds,camera);assert.equal(created.length,2,'plot updates retain their canvas');
client.renderMeshPlots(empty,empty);assert(hosts.get('impeller-mesh-profile').classes.has('impeller-mesh-empty'));
assert.strictEqual(created[0].bounds,camera,'stale clearing does not destroy the camera');
client.renderMeshPlots(packet.profile,packet.meridional);assert.strictEqual(created[0].bounds,camera);
client.renderMeshPlots({...packet.profile,coordinate:'m_prime'},packet.meridional);
assert.notStrictEqual(created[0].bounds,camera,'a different coordinate chart receives a new fit');
""")


def test_progress_polls_do_not_republish_cells_and_late_scene_callbacks_are_ignored():
    run_client(r"""
window.__impellerAccepted=accepted;
const first=plots(packet,empty,empty);
const poll=plots({...packet,message:'Sweeping volume'},first[0],first[1]);
assert.equal(poll[0],noUpdate);assert.equal(poll[1],noUpdate);
assert.equal(poll[2],'Sweeping volume');
window.__impellerWallPending=true;const cleared=plots(null,first[0],first[1]);window.__impellerWallPending=false;
client.renderMeshPlots(first[0],first[1]);assert.equal(window.__impellerMeshPlots.scenes.profile,undefined,'obsolete valid scene cannot mount after invalidation');
client.renderMeshPlots(cleared[0],cleared[1]);assert.equal(window.__impellerMeshPlots.scenes.profile.empty,true);
const latest=plots(packet,cleared[0],cleared[1]);client.renderMeshPlots(latest[0],latest[1]);
client.renderMeshPlots(cleared[0],cleared[1]);assert.equal(window.__impellerMeshPlots.scenes.profile.empty,undefined,'late clear cannot replace the new valid scene');
window.__impellerAccepted={revision:5,fingerprint:'new'};client.renderMeshPlots(latest[0],latest[1]);
assert.equal(window.__impellerMeshPlots.scenes.profile.empty,true,'a later accepted revision is checked again at render time');
""")


def test_empty_or_hidden_mesh_views_create_no_webgl_contexts():
    run_client(r"""
const host={clientWidth:0,dataset:{},classList:{toggle(){}},setAttribute(){}};
hosts.set('impeller-mesh-profile',host);hosts.set('impeller-mesh-meridional',host);
window.ImpellerGeometryPlot=class {constructor(){throw new Error('A hidden or empty view must not create a WebGL context');}};
client.renderMeshPlots(empty,empty);client.renderMeshPlots(packet.profile,packet.meridional);
assert.equal(Object.keys(window.__impellerMeshPlots.plots).length,0);
assert.strictEqual(window.__impellerMeshPlots.scenes.profile,packet.profile,'hidden scenes remain available for the visibility observer');
""")


def test_same_input_regeneration_rejects_old_job_and_uploads_new_saved_cells():
    run_client(r"""
const firstHandle={...handle,id:'first-job'},nextHandle={...handle,id:'next-job'};
const firstPacket={...packet,job_id:'first-job'},nextPacket={...packet,job_id:'next-job',profile:{...packet.profile,curves:[{name:'new topology',points:[[0,0],[2,0]],segments:true}]}};
const invoke=(value,h,prior)=>client.plots(value,h,true,accepted,4,'m',2,3,prior,empty,'','');
const first=invoke(firstPacket,firstHandle,empty)[0];
const late=invoke(firstPacket,nextHandle,first)[0];
assert.equal(late.empty,true,'same fingerprint cannot authorize a different job id');
const next=invoke(nextPacket,nextHandle,first)[0];
assert.notEqual(next,noUpdate,'new job with identical inputs must publish its actual topology');
assert.notEqual(next._mesh_key,first._mesh_key);
assert.strictEqual(next.curves,nextPacket.profile.curves);
assert.equal(invoke(firstPacket,nextHandle,next)[0],noUpdate,'late old job does not clear an already-current regenerated view');
client.renderMeshPlots(next,empty);client.renderMeshPlots(first,empty);
assert.strictEqual(window.__impellerMeshPlots.scenes.profile.curves,nextPacket.profile.curves,'late old-store render cannot replace regenerated cells');
""")


def test_physical_grid_completion_updates_once_and_late_outlines_cannot_replace_it():
    run_client(r"""
const initial=plots(packet,empty,empty);
const completed={...packet,meridional:{...packet.meridional,data_revision:'100',meta:{span_layers:48}}};
const final=plots(completed,initial[0],initial[1]);
assert.equal(final[0],noUpdate,'unchanged reference topology is retained');
assert.equal(final[1].meta.span_layers,48,'new physical grid replaces initial outlines');
const again=plots(completed,initial[0],final[1]);
assert.equal(again[1],noUpdate,'progress polls do not resend physical cells');
const late=plots(packet,initial[0],final[1]);
assert.equal(late[1],noUpdate,'late outlines must not replace the finished spanwise grid');
""")
