"""Automatic wall transactions and read-only meridional context."""

from copy import deepcopy
from importlib.util import find_spec
from pathlib import Path
import shutil
import subprocess

from dash import Dash
import numpy as np
import pytest

from turbodash.apps.app_impeller import model, walls
from turbodash.apps.shared.wall_editor import WallEditor

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture(scope="module")
def accepted():
    config = model.default_config()
    config["numerics"].update(
        streamwise_points=61, spanwise_points=5, integration_points=501
    )
    geometry = model.validate_config(config)
    return geometry, walls.overlay_data(geometry, geometry._app_disk, 7)


def test_context_uses_physical_meridional_edges_and_nose_in_mm(accepted):
    geometry, overlay = accepted
    assert overlay["revision"] == 7
    assert overlay["fingerprint"] == geometry.fingerprint
    assert overlay["wall_identity"] == walls.identity(geometry.config)
    lines = {line["name"]: line for line in overlay["lines"]}
    v = np.linspace(0, 1, 33)
    np.testing.assert_array_equal(
        lines["Leading edge"]["points"], 1000 * geometry.mapping.point(0, v)
    )
    np.testing.assert_array_equal(
        lines["Trailing edge"]["points"], 1000 * geometry.mapping.point(1, v)
    )
    np.testing.assert_array_equal(
        lines["Hub nose"]["points"], 1000 * geometry._app_disk.nose_profile_zr
    )


def test_context_is_readonly_and_native_initial_fit_includes_nose(accepted):
    geometry, overlay = accepted
    scene = walls.make_scene(geometry.config, overlay=overlay)
    assert set(scene["state"]["objects"]) == {"hub", "shroud"}
    assert scene["auto_commit"] is True
    assert scene["overlay"] == overlay
    assert scene["state"]["rendering"]["width"] == 560
    assert scene["state"]["rendering"]["height"] == 440
    marker_x = np.concatenate(
        [record["points"][0] for record in scene["state"]["markers"]]
    )
    nose = np.asarray(
        next(line["points"] for line in overlay["lines"] if line["name"] == "Hub nose")
    )
    assert marker_x.min() <= nose[:, 0].min()
    disk = np.asarray(overlay["patches"][0]["points"])
    assert marker_x.max() >= disk[:, 0].max()
    result = walls.config_from_state(geometry.config, scene["state"])
    assert result == geometry.config


@pytest.mark.parametrize("bore", [False, True])
def test_disk_patch_is_the_actual_material_profile_including_back_and_bore(
    accepted, bore
):
    geometry = accepted[0]
    if bore:
        config = deepcopy(geometry.config)
        config["disk"].update(
            nose_length_m=0.0, bore_radius_m=0.025, back_thickness_m=0.05
        )
        geometry = model.validate_config(config)
    overlay = walls.overlay_data(geometry, geometry._app_disk, 9)
    patch = overlay["patches"][0]
    assert patch["name"] == "Impeller disk" and patch["closed"] is True
    assert 0 < patch["opacity"] < 0.5
    actual = np.asarray(patch["points"])
    np.testing.assert_array_equal(actual, 1000 * geometry._app_disk.profile_zr)
    disk = geometry._app_disk
    assert actual[:, 0].max() == 1000 * max(
        disk.metadata["back_face_z_m"],
        disk.metadata["backface_center_z_m"],
        disk.hub_profile_zr[:, 0].max(),
    )
    if bore:
        assert actual[:, 1].min() == 25.0
    else:
        assert actual[:, 1].min() == 0.0


def test_shared_default_is_manual_and_impeller_registers_independent_updates(accepted):
    geometry, overlay = accepted
    shared = WallEditor(walls._ChannelModel)
    assert shared.auto_commit is False
    assert shared.width == 1100
    app = Dash(__name__)
    layout = walls.register(app, geometry.config, overlay=overlay)
    for method, store in (
        ("updateOverlay", "impeller-channel-overlay"),
        ("acknowledge", "impeller-wall-ack"),
        ("retryAuto", "impeller-wall-retry"),
    ):
        callback = app.callback_map[f"wall-editor-{method}-ready.data"]
        assert callback["inputs"] == [{"id": store, "property": "data"}]
    assert layout.children[1].data["auto_commit"] is True
    assert app.callback_map["wall-editor-scene.data"]["inputs"] == [
        {"id": "impeller-wall-revision", "property": "data"}
    ]


def run_host(script):
    node = shutil.which("node")
    module = find_spec("playwright")
    if not node and module and module.origin:
        candidate = Path(module.origin).parent / "driver/node.exe"
        if candidate.is_file():
            node = str(candidate)
    if not node:
        pytest.skip("Node.js is needed for native host transaction checks")
    source = ROOT / "turbodash/apps/shared/assets/wall_editor.mjs"
    setup = r"""
const fs=require('fs'),vm=require('vm'),assert=require('assert');
const updates=[],events=[];
global.CustomEvent=class {constructor(type,options){this.type=type;this.detail=options.detail;}};
global.window={__turbodashWallRevision:0,dispatchEvent:event=>events.push(event),
  dash_clientside:{set_props:(id,props)=>updates.push({id,props})}};
vm.runInThisContext(fs.readFileSync(process.argv[1],'utf8').replace(/^export /gm,''));
const copy=value=>JSON.parse(JSON.stringify(value)),flush=()=>new Promise(setImmediate);
const state=x=>({objects:Object.fromEntries(['hub','shroud'].map(name=>[name,{geometry:{parameters:{
  control_points:{values:[[0,x,2],[1,2,3]]},weights:{values:[1,1,1]}}}}]))});
const config={dimensions:{length:1},hub:{},shroud:{},control_point_displacements:{}};
function session(snapshot,committed=state(0)) {
  const s={identity:'i0',config:copy(config),state:copy(snapshot),auto:true,isCurrent:()=>true,
    nativeSession:'session-1',serial:0,acknowledgedSerial:0,sent:new Map(),
    committedKey:geometryKey(committed)};
  s.controller={ready:async()=>{},snapshot:()=>copy(s.state)};current=s;return s;
}
const commits=()=>updates.filter(update=>update.id==='wall-commit');
(async()=>{
"""
    result = subprocess.run(
        [
            node,
            "-e",
            setup
            + script
            + "\n})().catch(error=>{console.error(error);process.exitCode=1;});",
            str(source),
        ],
        capture_output=True,
        text=True,
        encoding="utf-8",
    )
    assert result.returncode == 0, result.stdout + result.stderr


def test_auto_waits_for_settled_geometry_and_ack_retains_newer_edits():
    run_host(r"""
const s=session(state(1));let release;
s.controller.ready=()=>new Promise(resolve=>{release=resolve;});
queueAuto(s);assert.equal(commits().length,0);release();await flush();
assert.equal(commits().length,1);
const first=commits()[0].props.data;
assert.equal(first.automatic,true);assert.equal(first.serial,1);assert.equal(first.identity,'i0');
assert.equal(events.at(-1).detail.pending,true);
s.controller.ready=async()=>{};
s.state.camera={zoom:2};s.state.active='shroud';queueAuto(s);await flush();
assert.equal(commits().length,1,'camera and selection must not recommit geometry');
// A second native edit completes before the first server result arrives.
s.state=state(2);
const next=copy(config);next.control_point_displacements={hub:{2:[.1,.2]}};
acknowledge({native_session:s.nativeSession,serial:1,identity:'i1',config:next,wall_revision:0});
await flush();assert.equal(commits().length,2);
assert.equal(commits()[1].props.data.identity,'i1');
assert.equal(commits()[1].props.data.serial,2);
acknowledge({native_session:s.nativeSession,serial:2,identity:'i2',config:next,wall_revision:0});
await flush();assert.equal(events.at(-1).detail.pending,false);
queueAuto(s);await flush();assert.equal(commits().length,2,'ACK must not cause feedback');
""")


def test_noop_style_retry_and_rejected_auto_commit_are_scoped():
    run_host(r"""
const s=session(state(0));s.state.camera={zoom:3};queueAuto(s);await flush();
assert.equal(commits().length,0);
for(const object of Object.values(s.state.objects)) object.geometry.parameters.control_points.values.push([0,0,0]);
queueAuto(s);await flush();assert.equal(commits().length,0,'zero planar padding is not a geometry edit');
s.state=state(1);queueAuto(s);await flush();assert.equal(commits().length,1);
const newer=copy(config);newer.blade_angle=-40;
retryAuto({native_session:s.nativeSession,identity:'i0',config:newer,wall_revision:0});
await flush();assert.equal(commits().length,2);assert.equal(s.config.blade_angle,-40);
acknowledge({native_session:'other-session',serial:2,identity:'bad',config:newer,wall_revision:0});
assert.equal(s.identity,'i0');
acknowledge({native_session:s.nativeSession,serial:2,error:'Invalid candidate'});
await flush();assert.equal(events.at(-1).detail.pending,false);
assert.equal(events.at(-1).detail.error,'Invalid candidate');
queueAuto(s);await flush();assert.equal(commits().length,2,'same rejected state must not loop');
// Fixing an unrelated invalid draft produces an accepted packet and retries the
// still-dirty native shape, without requiring another pointer gesture.
retryAuto({accepted:true,identity:'i0',config:newer,wall_revision:0});
await flush();assert.equal(commits().length,3);
acknowledge({native_session:s.nativeSession,serial:3,identity:'i1',config:newer,wall_revision:0});
await flush();
retryAuto({accepted:true,identity:'i1',config:newer,wall_revision:0});
await flush();assert.equal(commits().length,3,'clean accepted packets must not generate work');
s.state=state(2);queueAuto(s);await flush();assert.equal(commits().length,4);
s.isCurrent=()=>false;s.state=state(3);queueAuto(s);await flush();assert.equal(commits().length,4);
""")


def test_native_validation_blocks_exports_until_clean_settle_or_ack():
    run_host(r"""
const s=session(state(0));let release;
const job=evaluateNative(s,()=>new Promise(resolve=>{release=resolve;}));
assert.equal(events.at(-1).detail.pending,true);
acceptNativeState(s,state(0));
assert.equal(events.at(-1).detail.pending,true,'native validation is still in flight');
assert.equal(commits().length,0,'pointer preview must not build the full design');
release();await job;
assert.equal(events.at(-1).detail.pending,true,'wait for native acceptance/reversion');
acceptNativeState(s,state(0));assert.equal(events.at(-1).detail.pending,false);
// Native 422/reversion returns to the accepted shape and releases the guard.
await evaluateNative(s,async()=>{throw new Error('Invalid channel');}).catch(()=>{});
assert.equal(events.at(-1).detail.pending,true);
acceptNativeState(s,state(0));assert.equal(events.at(-1).detail.pending,false);
// An accepted native shape remains guarded through its full server transaction.
await evaluateNative(s,async()=>{});acceptNativeState(s,state(1));await flush();
assert.equal(commits().length,1);assert.equal(events.at(-1).detail.pending,true);
acceptNativeState(s,state(1));await flush();
assert.equal(events.at(-1).detail.pending,true,'dirty state must not clear pending');
acknowledge({native_session:s.nativeSession,serial:1,error:'Invalid design'});
assert.equal(events.at(-1).detail.error,'Invalid design');
acceptNativeState(s,state(1));await flush();
assert.equal(events.at(-1).detail.error,'Invalid design','dirty style state must retain rejection');
""")


def test_parameter_retry_retains_command_and_history_target_for_unrelated_edits():
    run_host(r"""
const s=session(state(0)),resends=[];
const command={parameter_edit:{name:'hub',index:1,position:[10,20]}};
s.serial=1;s.sent.set(1,{key:geometryKey(s.state),command,historyTarget:2});
s.sendEngineering=body=>{
  resends.push(body);
  s.sent.set(++s.serial,{key:geometryKey(s.state),command:body.commit,...body.history});
};
const next=copy(config);next.blade_angle=-43;
assert.equal(retryAuto({native_session:'other',identity:'i0',config:next,wall_revision:0}).superseded,true);
assert.equal(retryAuto({native_session:s.nativeSession,identity:'other',config:next,wall_revision:0}).superseded,true);
const wrongWall=copy(next);wrongWall.hub={bow:.02};
assert.equal(retryAuto({native_session:s.nativeSession,identity:'i0',config:wrongWall,wall_revision:0}).superseded,true);
assert.equal(resends.length,0);
retryAuto({native_session:s.nativeSession,identity:'i0',config:next,wall_revision:0});
assert.equal(resends.length,1,'an engineering command needs retry even with unchanged native geometry');
assert.deepEqual(resends[0],{commit:command,history:{historyTarget:2}});
assert.equal(s.config.blade_angle,-43,'retry must retain the newer unrelated draft');
retryAuto({accepted:true,identity:'i0',config:next,wall_revision:0});
assert.equal(resends.length,1,'accepted plot updates must not resend an in-flight command');
acknowledge({native_session:s.nativeSession,serial:2,error:'Invalid engineering parameter'});
retryAuto({native_session:s.nativeSession,identity:'i0',config:next,wall_revision:0});
assert.equal(resends.length,1,'a rejected command must not be retried indefinitely');
""")


def test_parameter_success_acknowledges_history_before_wall_remount():
    run_host(r"""
const clientSource=require('path').resolve(require('path').dirname(process.argv[1]),'../../app_impeller/assets/impeller_state.js');
window.dash_clientside.no_update=Symbol('no-update');
vm.runInThisContext(fs.readFileSync(clientSource,'utf8'));
const draft={...copy(config),rake:{mode:'trailing_edge',angle_deg:0},
  sections:[{camberline:{interpolation:'angle'}}]};
const s=session(state(0));s.config=copy(draft);s.serial=1;
s.isCurrent=()=>window.__turbodashWallRevision===0;
s.sent.set(1,{key:geometryKey(s.state),command:{parameter_edit:{name:'hub',index:1,position:[10,20]}}});
const recorded=[];s.engineering={accepted:(next,sent)=>recorded.push({config:next,sent,revision:window.__turbodashWallRevision})};
window.__turbodashWallAcknowledge=acknowledge;
const next=copy(draft);next.hub={inlet_tangent_length_m:.06};
const replacement={base_revision:3,config:next,force_wall_refresh:true,native_wall_commit:true,
  native_session:s.nativeSession,serial:1,wall_identity:'i1'};
window.dash_clientside.callback_context={triggered_id:'impeller-config-replacement',
  triggered:[{prop_id:'impeller-config-replacement.data'}]};
const result=window.dash_clientside.impeller.edit([],[],'trailing_edge','angle',0,replacement,
  draft,3,draft,{},[],[],0);
assert.equal(recorded.length,1,'accepted parameter config must enter history before remount');
assert.equal(recorded[0].revision,0);assert.deepEqual(recorded[0].config,next);
assert.equal(s.acknowledgedSerial,1);assert.equal(s.sent.size,0);
assert.equal(result[2],1);assert.equal(window.__turbodashWallRevision,1);
const delivered=updates.find(u=>u.id==='impeller-wall-ack').props.data;
assert.equal(acknowledge(delivered).superseded,true,'late store delivery must not record the edit twice');
assert.equal(recorded.length,1);
""")
