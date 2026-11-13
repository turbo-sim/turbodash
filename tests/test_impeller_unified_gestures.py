"""One tangent point chooses length or fixed-distance angular interaction."""

from importlib.util import find_spec
from pathlib import Path
import shutil
import subprocess

import pytest

SOURCE = (
    Path(__file__).resolve().parents[1]
    / "turbodash/apps/shared/assets/wall_handles.mjs"
)


def run_gesture(script):
    node = shutil.which("node")
    if not node:
        module = find_spec("playwright")
        if module and module.origin:
            candidate = Path(module.origin).parent / "driver/node.exe"
            if candidate.is_file():
                node = str(candidate)
    if not node:
        pytest.skip("Node.js is needed for tangent gesture checks")
    setup = r"""
import assert from 'node:assert/strict';
const {handleGestureMode,initiatingButtonHeld,createAngleTracker}=await import(process.argv[1]);
const tangent={kind:'tangent'},radius={kind:'radius'};
const point=(angle,radius=10,pivot=[0,0])=>[
  pivot[0]+radius*Math.cos(angle*Math.PI/180),pivot[1]+radius*Math.sin(angle*Math.PI/180)];
const close=(value,expected)=>assert(Math.abs(value-expected)<1e-9,`${value} != ${expected}`);
"""
    result = subprocess.run(
        [node, "--input-type=module", "-e", setup + script, SOURCE.as_uri()],
        text=True,
        capture_output=True,
        encoding="utf-8",
    )
    assert result.returncode == 0, result.stdout + result.stderr


def test_same_point_button_mapping_and_primary_pointer_policy():
    run_gesture(r"""
assert.equal(handleGestureMode({button:0},tangent),'reach');
assert.equal(handleGestureMode({button:2},tangent),'angle');
assert.equal(handleGestureMode({button:0,altKey:true},tangent),'angle');
assert.equal(handleGestureMode({button:0,altKey:true},radius),'reach');
assert.equal(handleGestureMode({button:2},radius),null);
assert.equal(handleGestureMode({button:1},tangent),null);
assert.equal(handleGestureMode({button:0,isPrimary:false},tangent),null);
assert.equal(handleGestureMode({button:2,isPrimary:false},tangent),null);
""")


def test_held_button_does_not_switch_during_chorded_mouse_buttons():
    run_gesture(r"""
assert.equal(initiatingButtonHeld({buttons:3},0),true);
assert.equal(initiatingButtonHeld({buttons:3},2),true);
assert.equal(initiatingButtonHeld({buttons:2},0),false);
assert.equal(initiatingButtonHeld({buttons:2},2),true);
assert.equal(initiatingButtonHeld({buttons:1},2),false);
assert.equal(initiatingButtonHeld({buttons:0},0),false);
assert.equal(initiatingButtonHeld({buttons:0},2),false);
""")


def test_rotation_unwraps_branch_cut_and_multiple_complete_turns():
    run_gesture(r"""
const tracker=createAngleTracker(170,[0,0],point(170),170);
close(tracker.update(point(179)),179);
close(tracker.update(point(-179)),181);
for(let angle=190;angle<=890;angle+=10) close(tracker.update(point(angle)),angle);
const reverse=createAngleTracker(-170,[0,0],point(-170),-170);
close(reverse.update(point(-179)),-179);
close(reverse.update(point(179)),-181);
for(let angle=-190;angle>=-530;angle-=10) close(reverse.update(point(angle)),angle);
""")


def test_pointer_offset_does_not_jump_at_drag_start():
    run_gesture(r"""
const pivot=[3,5],tracker=createAngleTracker(25,pivot,point(32,10,pivot),25);
close(tracker.update(point(32,10,pivot)),25);
close(tracker.update(point(42,10,pivot)),35);
""")


def test_zero_length_and_near_pivot_rays_use_the_stored_tangent():
    run_gesture(r"""
const pivot=[4,-2];
const outlet=createAngleTracker(30,pivot,pivot,210,1.5);
close(outlet.update(point(15,.5,pivot)),30);
close(outlet.update(point(220,3,pivot)),40);
close(outlet.update(pivot),40);
close(outlet.update(point(230,3,pivot)),50);
const inlet=createAngleTracker(75,pivot,pivot,75,1.5);
close(inlet.update(point(80,3,pivot)),80);
""")
