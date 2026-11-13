"""Continuous pointer motion must keep receiving Python wall previews."""

from importlib.util import find_spec
from pathlib import Path
import shutil
import subprocess

import pytest

SOURCE = (
    Path(__file__).resolve().parents[1]
    / "turbodash/apps/shared/assets/wall_handles.mjs"
)


def run_queue(script):
    node = shutil.which("node")
    if not node:
        module = find_spec("playwright")
        if module and module.origin:
            candidate = Path(module.origin).parent / "driver/node.exe"
            if candidate.is_file():
                node = str(candidate)
    if not node:
        pytest.skip("Node.js is needed for drag-preview checks")
    setup = r"""
import assert from 'node:assert/strict';
const {createPreviewQueue}=await import(process.argv[1]);
const frames=new Map(),requests=[],results=[],errors=[];
let frameSerial=0,current=true,active=0,maximumActive=0;
const requestFrame=callback=>{const id=++frameSerial;frames.set(id,callback);return id;};
const cancelFrame=id=>frames.delete(id);
const frame=()=>{const batch=[...frames.values()];frames.clear();batch.forEach(callback=>callback());};
const settle=async()=>{await Promise.resolve();await Promise.resolve();};
const queue=createPreviewQueue({
  post:body=>{active++;maximumActive=Math.max(maximumActive,active);return new Promise((resolve,reject)=>{
    requests.push({body,resolve:value=>{active--;resolve(value);},reject:error=>{active--;reject(error);}});
  });},
  onResult:(result,context)=>results.push({result,context}),
  onError:(error,context)=>errors.push({error,context}),
  isCurrent:()=>current,requestFrame,cancelFrame,
});
"""
    result = subprocess.run(
        [node, "--input-type=module", "-e", setup + script, SOURCE.as_uri()],
        text=True,
        capture_output=True,
    )
    assert result.returncode == 0, result.stdout + result.stderr


def test_continuous_moves_receive_previews_and_bound_python_requests():
    run_queue(r"""
const gesture={id:1};
queue.submit({position:0},gesture);
frame();
assert.equal(requests.length,1,'first movement should start on next frame without a pause');
for(let position=1;position<=120;position++) {
  queue.submit({position},gesture);
  frame(); // Pointer motion continues while Python is still responding.
}
assert.equal(requests.length,1,'only one Python request may be in flight');
requests[0].resolve({curves:'first Python preview'});
await settle();
assert.deepEqual(results,[{result:{curves:'first Python preview'},context:gesture}],
  'continued movement must not suppress a useful response from the same gesture');
frame();
assert.equal(requests.length,2);
assert.equal(requests[1].body.position,120,'waiting moves should coalesce to the latest position');
requests[1].resolve({curves:'latest Python preview'});
await settle();
assert.equal(results.length,2);
assert.equal(maximumActive,1);
queue.dispose();
""")


def test_ending_a_gesture_discards_its_queued_and_inflight_previews():
    run_queue(r"""
queue.submit({position:1},{id:'old'});frame();
queue.submit({position:2},{id:'old'});
queue.clear(); // Pointer release, Escape, or cancellation.
queue.submit({position:3},{id:'new'});
requests[0].resolve({curves:'stale'});
await settle();
assert.equal(results.length,0,'a response from an ended gesture must not repaint');
frame();
assert.equal(requests.length,2);
assert.equal(requests[1].body.position,3,'old waiting positions must be discarded');
requests[1].resolve({curves:'new'});
await settle();
assert.equal(results[0].context.id,'new');
queue.dispose();
""")


def test_replaced_session_and_disposal_cannot_publish_or_send_previews():
    run_queue(r"""
queue.submit({position:1},{id:1});frame();
current=false;
requests[0].resolve({curves:'obsolete session'});
await settle();
assert.equal(results.length,0);
queue.submit({position:2},{id:1});frame();
assert.equal(requests.length,1,'a replaced session must not send queued work');
current=true;
queue.submit({position:3},{id:2});frame();
queue.submit({position:4},{id:2});
queue.dispose();
requests[1].resolve({curves:'disposed'});
await settle();frame();
assert.equal(results.length,0);
assert.equal(requests.length,2);
assert.equal(frames.size,0);
""")


def test_only_current_gesture_errors_are_reported_and_queue_recovers():
    run_queue(r"""
queue.submit({position:1},{id:'cancelled'});frame();
queue.clear();
queue.submit({position:2},{id:'current'});
requests[0].reject(new Error('obsolete error'));
await settle();
assert.equal(errors.length,0);
frame();
requests[1].reject(new Error('current error'));
await settle();
assert.equal(errors.length,1);
assert.equal(errors[0].context.id,'current');
queue.submit({position:3},{id:'current'});frame();
requests[2].resolve({curves:'recovered'});
await settle();
assert.equal(results.length,1);
queue.dispose();
""")
