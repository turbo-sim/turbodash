"""Every two-direction control has separate left and right parameter edits."""

from copy import deepcopy
from importlib.util import find_spec
from pathlib import Path
import shutil
import subprocess

import pytest

from turbodash.apps.app_impeller import (
    angle_handles,
    model,
    thickness_controls,
    thickness_handles,
)


@pytest.fixture(scope="module")
def config():
    return model.default_config()


@pytest.mark.parametrize("index", [1, 2, 3])
def test_free_angle_point_moves_one_coordinate_per_mouse_button(config, index):
    source = angle_handles.select_family(config, "quartic_bezier", "hub")
    original = deepcopy(source)
    parameters = source["sections"][0]["camberline"]
    handle = angle_handles.descriptors(source)["hub"]["handles"][index]
    position = handle["position"]
    moved_angle = angle_handles.edit(
        source, "hub", index, [position[0] + 0.02, position[1] + 5], mode="ordinate"
    )
    moved_location = angle_handles.edit(
        source, "hub", index, [position[0] + 0.02, position[1] + 5], mode="location"
    )
    left = moved_angle["sections"][0]["camberline"]
    right = moved_location["sections"][0]["camberline"]
    assert left[f"control_{index}_angle_deg"] == pytest.approx(
        parameters[f"control_{index}_angle_deg"] + 5
    )
    assert left[f"control_{index}_location"] == parameters[f"control_{index}_location"]
    assert right[f"control_{index}_location"] == pytest.approx(
        parameters[f"control_{index}_location"] + 0.02
    )
    assert (
        right[f"control_{index}_angle_deg"] == parameters[f"control_{index}_angle_deg"]
    )
    assert (
        moved_angle["sections"][-1]
        == moved_location["sections"][-1]
        == source["sections"][-1]
    )
    assert source == original


@pytest.mark.parametrize("family", ["turning", "quartic_bezier"])
def test_angle_descriptors_publish_exact_button_paths_and_directions(config, family):
    source = angle_handles.select_family(config, family, "shroud")
    handles = angle_handles.descriptors(source)["shroud"]["handles"]
    for handle in handles:
        gestures = handle["gestures"]
        assert gestures["left"]["path"] == handle["path"]
        assert gestures["left"]["direction"] is not None
        if handle["kind"] == "endpoint":
            assert set(gestures) == {"left"}
        else:
            assert set(gestures) == {"left", "right"}
            assert gestures["right"]["path"] == handle["alternate_path"]
            assert gestures["right"]["mode"] != gestures["left"]["mode"]
    if family == "quartic_bezier":
        assert handles[1]["gestures"]["left"]["direction"] == [0, 1]
        assert handles[1]["gestures"]["right"]["direction"] == [1, 0]
        assert handles[1]["path"].endswith("control_1_angle_deg")
        assert handles[1]["alternate_path"].endswith("control_1_location")


@pytest.mark.parametrize("family", ["denton", "naca"])
def test_thickness_descriptors_match_the_separate_button_parameters(config, family):
    source = thickness_controls.select_family(config, family, "hub")
    handles = thickness_handles.descriptors(source)["hub"]["handles"]
    peak = handles[0]
    assert peak["gestures"]["left"]["path"].endswith("maximum_thickness_m")
    assert peak["gestures"]["left"]["direction"] == [0, 1]
    assert peak["gestures"]["right"]["path"].endswith("maximum_thickness_location")
    assert peak["gestures"]["right"]["direction"] == [1, 0]
    for handle in handles[1:]:
        if family == "naca" and handle["kind"] == "trailing":
            assert handle["gestures"]["right"]["kind"] == "angle"
            assert handle["gestures"]["right"]["path"].endswith(
                "trailing_edge_wedge_angle_deg"
            )
        else:
            assert set(handle["gestures"]) == {"left"}


def test_frontend_routes_descriptor_modes_and_highlights_the_same_parameter():
    node = shutil.which("node")
    if not node:
        module = find_spec("playwright")
        candidate = (
            Path(module.origin).parent / "driver/node.exe"
            if module and module.origin
            else None
        )
        node = str(candidate) if candidate and candidate.is_file() else None
    if not node:
        pytest.skip("Node is needed for gesture transport checks")
    source = (
        Path(__file__).parents[1]
        / "turbodash/apps/app_impeller/assets/impeller_geometry_plots.js"
    ).read_text(encoding="utf-8")
    functions = "\n".join(
        line
        for line in source.splitlines()
        if line.startswith(("function modeFor(", "function pathFor("))
    )
    script = functions + """
const assert=require('assert');
const point={kind:'point',path:'control_1_angle_deg',alternate_path:'control_1_location',gestures:{left:{mode:'ordinate',path:'control_1_angle_deg'},right:{mode:'location',path:'control_1_location'}}};
assert.equal(modeFor('angles',point,false),'ordinate');
assert.equal(modeFor('angles',point,true),'location');
assert.equal(pathFor('angles',point,'ordinate'),'control_1_angle_deg');
assert.equal(pathFor('angles',point,'location'),'control_1_location');
const endpoint={kind:'endpoint',gestures:{left:{mode:'endpoint',path:'inlet_angle'}}};
assert.equal(modeFor('angles',endpoint,true),null);
"""
    result = subprocess.run([node, "-e", script], capture_output=True, text=True)
    assert result.returncode == 0, result.stdout + result.stderr
