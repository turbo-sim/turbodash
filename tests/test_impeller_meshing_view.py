"""The mesh workbench keeps units and delayed artifact responses coherent."""

from importlib.util import find_spec
from pathlib import Path
import shutil
import subprocess

import numpy as np
import pytest

from turbodash.apps.app_impeller import meshing_view as view


def test_mesh_options_leave_automatic_sizes_to_backend_and_preserve_invalid_integer():
    values = [item[2] for item in view.SETTINGS] + [
        ["enabled"],
        ["enabled"],
        "auto",
        "shroud",
        ["enabled"],
    ]
    options = view.options_from_values(values)
    assert "blade_size_mm" not in options
    assert "target_size_mm" not in options
    assert "inflation_thickness_mm" not in options
    assert "inlet_chords" not in options
    assert options["span_layers"] == 25
    assert "span_stretch" not in options
    assert options["spanwise_distribution"] == "endwall"
    assert options["inflation_enabled"] is True
    assert options["recombine"] is True
    assert options["pinch_side"] == "shroud"
    assert options["pinch_ratio"] == 1
    assert "algorithm" not in options
    assert "outlet_chords" not in options
    assert options["core_quality_optimization"] is True
    values[view.OPTION_KEYS.index("span_layers")] = 4.5
    values[view.OPTION_KEYS.index("inflation_enabled")] = []
    options = view.options_from_values(values)
    assert options["span_layers"] == 4.5
    assert options["inflation_enabled"] is False


def test_mesh_layout_uses_native_stores_and_compact_plot_actions():
    from dash import dcc

    def walk(component):
        yield component
        children = getattr(component, "children", None)
        for child in children if isinstance(children, (list, tuple)) else [children]:
            if child is not None and not isinstance(child, (str, int, float)):
                yield from walk(child)

    components = list(walk(view.build_layout()))
    assert not any(isinstance(component, dcc.Graph) for component in components)
    identities = {getattr(component, "id", None) for component in components if isinstance(getattr(component, "id", None), str)}
    for kind in ("profile", "meridional"):
        assert f"impeller-mesh-{kind}" in identities
        assert f"impeller-mesh-{kind}-data" in identities
        assert f"impeller-mesh-{kind}-fit" in identities
    assert "impeller-mesh-target_size_mm" in identities
    assert "impeller-mesh-inflation_thickness_mm" not in identities
    assert "impeller-mesh-blade_size_mm" not in identities
    assert "impeller-mesh-domain_size_mm" not in identities


def test_mesh_inputs_are_grouped_in_the_left_sidebar_and_mounted_once():
    from collections import Counter
    from dash import html
    from turbodash.apps.app_impeller import layout
    from turbodash.apps.app_impeller.model import default_config

    def walk(component):
        yield component
        children = getattr(component, "children", None)
        for child in children if isinstance(children, (list, tuple)) else [children]:
            if child is not None and not isinstance(child, (str, int, float)):
                yield from walk(child)

    def ids(component):
        return Counter(
            item.id for item in walk(component)
            if isinstance(getattr(item, "id", None), str)
        )

    controls = view.build_sidebar()
    views = view.build_layout(include_controls=False)
    app_layout = layout.build_layout(
        default_config(), html.Div(), html.Div(),
        meshing_controls=controls, meshing_layout=views,
    )
    workspace = app_layout.children[-1]
    assert workspace.children[0].id == "impeller-geometry-controls"
    assert workspace.children[1] is controls
    assert controls.style == {"display": "none"}
    all_ids, control_ids, view_ids = ids(app_layout), ids(controls), ids(views)
    for key in view.OPTION_KEYS:
        identity = f"impeller-mesh-{key}"
        assert all_ids[identity] == control_ids[identity] == 1
        assert view_ids[identity] == 0
    panels = {item.id: ids(item) for item in walk(controls)
              if getattr(item, "className", None) == "impeller-mesh-control-panel"}
    expected = {
        "reference": ("target_size_mm", "first_height_mm", "inflation_growth", "inlet_chords",
                      "interspace_length_mm", "pinch_ratio", "diffuser_length_mm", "algorithm", "recombine"),
        "spanwise": ("deformation_method", "span_layers", "endwall_hub_first_height_mm"),
    }
    for section, keys in expected.items():
        for key in keys:
            assert panels[f"impeller-mesh-section-{section}"][f"impeller-mesh-{key}"] == 1
    assert set(panels) == {"impeller-mesh-section-reference", "impeller-mesh-section-spanwise"}
    nodes = {item.id: item for item in walk(controls) if isinstance(getattr(item, "id", None), str)}
    for section, _label in view.MESH_SECTIONS:
        advanced = nodes[f"impeller-mesh-{section}-advanced"]
        button = nodes[f"impeller-mesh-{section}-advanced-toggle"]
        assert advanced.hidden is True
        assert button.children == "Show advanced options"
        assert button.to_plotly_json()["props"]["aria-controls"] == advanced.id
    assert ids(nodes["impeller-mesh-reference-advanced"])["impeller-mesh-algorithm"] == 1
    assert ids(nodes["impeller-mesh-spanwise-advanced"])["impeller-mesh-deformation_method"] == 1
    assert view_ids["impeller-mesh-summary"] == view_ids["mesh-scene"] == 1


@pytest.mark.parametrize("state", ["running", "failed"])
def test_reference_plots_survive_volume_failure_and_do_not_require_volume_files(
    state, monkeypatch, tmp_path
):
    class CallbackApp:
        def __init__(self):
            self.callbacks = {}

        def callback(self, *args, **kwargs):
            def register(function):
                self.callbacks[function.__name__] = function
                return function

            return register

        def clientside_callback(self, *args, **kwargs):
            pass

    monkeypatch.setattr(view, "register_vtk_assets", lambda app: None)
    monkeypatch.setattr(
        view.vtk, "register_vtk_callbacks", lambda *args, **kwargs: None
    )
    monkeypatch.setattr(
        view,
        "mesh_scenes",
        lambda *args: ({"curves": [{"points": [[1, 2], [2, 3]]}]}, {"curves": []}),
    )
    monkeypatch.setattr(
        view,
        "inspect_mesh",
        lambda *args, **kwargs: pytest.fail("Partial mesh must not inspect a volume"),
    )
    app = CallbackApp()
    view.register_inspection_callbacks(app, lambda _: tmp_path)
    handle = {"id": "retained-reference", "fingerprint": "mesh", "geometry_fingerprint": "geometry"}
    status = {
        "state": state,
        "message": "Core deformation failed" if state == "failed" else "Sweeping",
        "reference_available": True,
        "manifest": {
            "stage": "reference",
            "reference_summary": {"section_nodes": 25, "section_cells": 20},
        },
    }
    assert view.reference_available(status) and not view.volume_available(status)
    packet, _ = app.callbacks["show_mesh"](
        handle, status, True, "m_prime_normalized", {}, 2
    )
    assert packet["job_id"] == handle["id"]
    assert len(packet["profile"]["curves"][0]["points"]) == 2
    assert "2D cells: 20" in packet["summary"]
    assert "2D reference mesh" in packet["message"]
    if state == "failed":
        assert "3D generation failed" in packet["message"]
    inspected = app.callbacks["inspect"](
        handle, status, True, "surface", "skewness", "Z", 50, 1, 20, 0.8, {}, 2
    )
    assert inspected["job_id"] == handle["id"]
    assert not inspected["viewer"]["rows"]
    assert "2D reference mesh" in inspected["message"]
    assert app.callbacks["enable_inspection"]("surface", status, True) == (True,) * 6
    assert "profile" not in app.callbacks["show_mesh"](
        handle, status, False, "m_prime_normalized", {}, 3
    )[0]


def test_summary_uses_real_mesh_cell_dictionary_and_whole_generation_duration():
    status = {
        "manifest": {
            "reference_summary": {"section_cells": 20},
            "summary": {
                "volume_nodes": 90,
                "cells": {"prisms": 60, "hexahedra": 0},
                "quality": {"min_sicn": 0.15},
                "elapsed_s": 1.0,
            },
            "report": {"metrics": {"skewness": {"max": 0.8}}},
            "elapsed_s": 3.5,
        }
    }
    result = view.summary_text(status)
    assert "2D cells: 20" in result
    assert "3D cells: 60" in result
    assert "Generation: 3.50 s" in result
    assert "Maximum skewness: 0.8" in result


def test_no_job_inspection_callbacks_do_not_publish_unused_result_packets(monkeypatch):
    from types import SimpleNamespace
    from dash.exceptions import PreventUpdate

    callbacks = {}
    app = SimpleNamespace(
        callback=lambda *args, **kwargs: lambda function: callbacks.setdefault(function.__name__, function),
        clientside_callback=lambda *args, **kwargs: None,
    )
    monkeypatch.setattr(view, "register_vtk_assets", lambda app: None)
    monkeypatch.setattr(view.vtk, "register_vtk_callbacks", lambda *args, **kwargs: None)
    view.register_inspection_callbacks(
        app, lambda _: pytest.fail("Unused inspectors must not read mesh artifacts")
    )
    for revision in (0, 1, 2):
        with pytest.raises(PreventUpdate):
            callbacks["show_mesh"](None, None, False, "m_prime_normalized", {}, revision)
        with pytest.raises(PreventUpdate):
            callbacks["inspect"](
                None, None, False, "surface", "skewness", "Z", 50, 1, 20, 0.8, {}, revision
            )
    # Existing meshes still publish an invalidation packet; the browser's
    # accepted/revision guard clears displayed data immediately.
    handle = {"fingerprint": "mesh", "geometry_fingerprint": "old-geometry"}
    status = {"state": "complete"}
    assert "profile" not in callbacks["show_mesh"](
        handle, status, False, "m_prime_normalized", {}, 3
    )[0]
    assert "viewer" not in callbacks["inspect"](
        handle, status, False, "surface", "skewness", "Z", 50, 1, 20, 0.8, {}, 3
    )


def test_volume_progress_does_not_republish_immutable_reference_mesh(monkeypatch):
    from copy import deepcopy
    from types import SimpleNamespace
    from dash.exceptions import PreventUpdate

    callbacks, loads = {}, []
    app = SimpleNamespace(
        callback=lambda *args, **kwargs: lambda function: callbacks.setdefault(function.__name__, function),
        clientside_callback=lambda *args, **kwargs: None,
    )
    monkeypatch.setattr(view, "register_vtk_assets", lambda app: None)
    monkeypatch.setattr(view.vtk, "register_vtk_callbacks", lambda *args, **kwargs: None)
    monkeypatch.setattr(view, "mesh_scenes", lambda *args: loads.append(args) or ({"curves": []}, {"curves": []}))
    view.register_inspection_callbacks(app, lambda handle: "/saved/" + handle["id"])
    show = callbacks["show_mesh"]
    handle = {"id": "first", "fingerprint": "mesh", "geometry_fingerprint": "geometry"}
    accepted = {"fingerprint": "geometry", "revision": 2}
    pending = {"state": "running", "fraction": 0.1}
    packet, key = show(handle, pending, True, "m_prime_normalized", accepted, 2, None, 17)
    assert "profile" not in packet and not loads
    ready = {**pending, "reference_available": True, "manifest": {
        "stage": "reference", "reference_summary": {"section_cells": 20},
    }}
    packet, key = show(handle, ready, True, "m_prime_normalized", accepted, 2, key, 17)
    assert "profile" in packet and len(loads) == 1
    for fraction in (.3, .5, .9):
        progress = {**ready, "fraction": fraction, "message": f"Volume progress {fraction}"}
        with pytest.raises(PreventUpdate):
            show(handle, progress, True, "m_prime_normalized", accepted, 2, key, 17)
    assert len(loads) == 1
    failed = {**ready, "state": "failed", "message": "Volume failed"}
    packet, key = show(handle, failed, True, "m_prime_normalized", accepted, 2, key, 17)
    assert "failed" in packet["message"] and "profile" in packet
    complete = deepcopy(ready)
    complete.update(state="complete", manifest={"stage": "volume", "summary": {"cells": 300}})
    packet, key = show(handle, complete, True, "m_prime_normalized", accepted, 2, key, 17)
    assert "3D cells: 300" in packet["summary"] and packet["message"] == ""
    assert len(loads) == 3
    for coordinate, revision, options, selected in (
        ("m", 2, 17, handle),
        ("m", 2, 19, handle),
        ("m", 3, 19, handle),
        ("m", 3, 19, {**handle, "id": "second"}),
    ):
        packet, key = show(selected, complete, True, coordinate, accepted, revision, key, options)
        assert "profile" in packet
        assert packet["job_id"] == selected["id"]
    assert len(loads) == 7
    packet, key = show(selected, complete, False, "m", accepted, 3, key, 19)
    assert "profile" not in packet
    with pytest.raises(PreventUpdate):
        show(selected, complete, False, "m", accepted, 3, key, 19)
    assert len(loads) == 7


def test_idle_mesh_views_skip_repeated_empty_updates_and_clear_real_meshes():
    node = shutil.which("node")
    if not node:
        spec = find_spec("playwright")
        candidate = Path(spec.origin).parent / "driver/node.exe" if spec and spec.origin else None
        node = str(candidate) if candidate and candidate.is_file() else None
    if not node:
        pytest.skip("Node.js required for transaction checks")
    source = Path(view.__file__).parent / "assets/impeller_mesh_views.js"
    script = r"""
const fs=require('fs'),vm=require('vm'),assert=require('assert');
const skip=Symbol('noUpdate');global.window={dash_clientside:{no_update:skip}};
vm.runInThisContext(fs.readFileSync(process.argv[1],'utf8'));
const ui=window.dash_clientside.impellerMeshViews,selection=['surface','skewness','Z',50,1,20,.8];
let previousPlots=[null,null,'',''],previousViewer=[null,''];
let accepted={fingerprint:'first',revision:1},handle=null,current=false;
const plots=packet=>ui.plots(packet,handle,current,accepted,accepted.revision,'m_prime_normalized',16,[],...previousPlots);
const inspect=packet=>ui.inspection(packet,handle,current,accepted,accepted.revision,...selection,16,[],...previousViewer);
const apply=(previous,updates)=>updates.map((value,index)=>value===skip?previous[index]:value);
previousPlots=apply(previousPlots,plots(null));previousViewer=apply(previousViewer,inspect(null));
assert(previousPlots[0].empty);
assert.equal(previousViewer[0].rows.length,0);
for(let revision=2;revision<7;revision++){
  accepted={fingerprint:'idle-'+revision,revision};
  assert(plots(null).every(value=>value===skip),'idle edits must not repaint empty native scenes');
  assert(inspect(null).every(value=>value===skip),'idle edits must not trigger VTK controls/legend callbacks');
}
accepted={fingerprint:'valid',revision:7};
handle={fingerprint:'mesh',geometry_fingerprint:'valid'};current=true;
const packet={revision:7,geometry_fingerprint:'valid',job_fingerprint:'mesh',option_values:[16,[]],coordinate:'m_prime_normalized',
  profile:{kind:'mesh',coordinate:'m_prime_normalized',curves:[{points:[[0,0],[1,1]]}]},meridional:{kind:'mesh',coordinate:'meridional',curves:[{points:[[0,1],[1,2]]}]},message:'Ready',summary:'12 cells',
  inspection_options:selection,viewer:{key:'real-mesh',rows:[{id:'passage'}]}};
previousPlots=plots(packet);previousViewer=inspect(packet);
assert.strictEqual(previousPlots[0].curves,packet.profile.curves);assert.strictEqual(previousViewer[0],packet.viewer);
const updated={...packet,message:'Updated inspection',viewer:{key:'new-view',rows:[{id:'passage'}]}};
assert.strictEqual(inspect(updated)[0],updated.viewer,'valid inspector updates still reach the renderer');
// Invalidate solely through acceptance, before server result callbacks return.
accepted={fingerprint:'edited',revision:8};
previousPlots=plots(packet);previousViewer=inspect(packet);
assert(previousPlots[0].empty,'old saved mesh must clear immediately');
assert.equal(previousViewer[0].rows.length,0,'old VTK actors must clear immediately');
assert(plots(packet).every(value=>value===skip));assert(inspect(packet).every(value=>value===skip));
// Remounted empty stores are repainted once rather than trusting global state.
previousViewer=[null,''];assert.notStrictEqual(inspect(packet)[0],skip);
"""
    result = subprocess.run([node, "-e", script, str(source)], text=True, capture_output=True)
    assert result.returncode == 0, result.stdout + result.stderr


def test_delayed_mesh_packets_cannot_replace_current_geometry_or_inspection():
    node = shutil.which("node")
    if not node:
        spec = find_spec("playwright")
        candidate = (
            Path(spec.origin).parent / "driver/node.exe"
            if spec and spec.origin
            else None
        )
        node = str(candidate) if candidate and candidate.is_file() else None
    if not node:
        pytest.skip("Node.js required for transaction checks")
    source = Path(view.__file__).parent / "assets/impeller_mesh_views.js"
    script = r"""
const fs=require('fs'),vm=require('vm'),assert=require('assert');
const noUpdate=Symbol('noUpdate');
global.window={dash_clientside:{no_update:noUpdate}};
vm.runInThisContext(fs.readFileSync(process.argv[1],'utf8'));
const ui=window.dash_clientside.impellerMeshViews;
const handle={fingerprint:'mesh1',geometry_fingerprint:'geo1'};
const accepted={fingerprint:'geo1',revision:2};
const args=[handle,true,accepted,2];
const packet={job_fingerprint:'mesh1',geometry_fingerprint:'geo1',revision:2,
 option_values:[16,[]],coordinate:'m_prime_normalized',profile:{tag:'current'},meridional:{tag:'channel'}};
const render=(p=packet,opts=[16,[]])=>ui.plots(p,...args,'m_prime_normalized',...opts,null,null,'','');
assert.strictEqual(render()[0].tag,'current');
assert.strictEqual(render({...packet,geometry_fingerprint:'old'})[0].tag,undefined);
assert.strictEqual(render({...packet,job_fingerprint:'old'})[0].tag,undefined);
assert.strictEqual(render(packet,[12,[]])[0].tag,undefined);
window.__impellerDraftRevision=3;
assert.strictEqual(render()[0].tag,undefined);
window.__impellerDraftRevision=2;
window.__impellerWallPending=true;
assert.strictEqual(render()[0].tag,undefined);
window.__impellerWallPending=false;
const selection=['worst','skewness','Z',50,1,20,.8];
const inspection={...packet,inspection_options:selection,viewer:{tag:'current-viewer'}};
assert.strictEqual(ui.inspection(inspection,...args,...selection,16,[],null,'')[0].tag,'current-viewer');
const changed=[...selection];changed[1]='orthogonality';
assert.strictEqual(ui.inspection(inspection,...args,...changed,16,[],null,'')[0].tag,undefined);
vm.runInThisContext(fs.readFileSync(process.argv[2],'utf8'));
const transactions=window.dash_clientside.impellerMeshing;
assert.strictEqual(transactions.status({state:'complete'},true,accepted,2)[5],'Download CGNS mesh ZIP');
assert.strictEqual(transactions.status({state:'failed',reference_available:true},true,accepted,2)[5],'Download 2D mesh ZIP');
const request=transactions.requestDownload(1,handle,accepted,2,16,[]);
assert.strictEqual(request.revision,2);
const download={identity:'mesh1',geometry_fingerprint:'geo1',revision:2,option_values:[16,[]],download:{filename:'mesh.zip'}};
assert.strictEqual(transactions.completeDownload(download,handle,accepted,2,16,[]).filename,'mesh.zip');
assert.strictEqual(transactions.completeDownload(download,handle,accepted,2,12,[]),noUpdate);
window.__impellerDraftRevision=3;
assert.strictEqual(transactions.requestDownload(2,handle,accepted,2,16,[]),noUpdate);
assert.strictEqual(transactions.completeDownload(download,handle,accepted,2,16,[]),noUpdate);
window.__impellerDraftRevision=2;window.__impellerWallPending=true;
assert.strictEqual(transactions.completeDownload(download,handle,accepted,2,16,[]),noUpdate);
"""
    result = subprocess.run(
        [
            node,
            "-e",
            script,
            str(source),
            str(source.with_name("impeller_meshing_state.js")),
        ],
        text=True,
        capture_output=True,
    )
    assert result.returncode == 0, result.stdout + result.stderr
