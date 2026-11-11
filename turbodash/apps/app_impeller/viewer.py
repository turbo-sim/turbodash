"""Persistent Three.js preview for the Dash impeller workbench.

The iframe loads the same renderer and navigation cube as the offline report
once. Accepted geometry arrives by same-origin messages, so editing never
recreates the canvas or resets the user's camera and display controls.
"""

from __future__ import annotations

from dataclasses import replace

import numpy as np
from dash import Input, Output, dcc, html
from flask import Response

from turbodash.geometry.impeller.disk import build_disk, _revolve_profile
from turbodash.geometry.impeller.geometry import _build_section, _SectionInterpolator
from turbodash.geometry.impeller.output import (
    _grid_surface,
    _xyz,
    blade_surface,
)
from turbodash.visualization.impeller_assets import inline_viewer_assets

FRAME_ROUTE = "/_impeller_preview"


def _display_geometry(geometry):
    """Sample the exact section family on a fixed, bounded display grid."""
    v = np.linspace(0, 1, 9)
    interpolate = geometry._section_interpolator or _SectionInterpolator(
        geometry.config, geometry.mapping
    )
    controls = [interpolate(float(span)) for span in v]
    features = [
        value
        for control in controls
        for value in (
            control["thickness"]["maximum_thickness_location"],
            control["thickness"]["leading_edge_fraction"],
            1 - control["thickness"]["trailing_edge_fraction"],
        )
    ]
    u = np.unique(np.r_[0.5 * (1 - np.cos(np.linspace(0, np.pi, 81))), features])
    u = u[np.r_[True, np.diff(u) > 1e-13]]
    u[0], u[-1] = 0.0, 1.0
    sections = [
        _build_section(
            geometry.mapping,
            control,
            u,
            geometry.config["numerics"]["integration_points"],
            rake=geometry.rake_control,
        )
        for control in controls
    ]
    return replace(
        geometry,
        u=u,
        v=v,
        sections=sections,
        plus=np.stack([s.plus for s in sections]),
        minus=np.stack([s.minus for s in sections]),
        camber=np.stack([s.camber for s in sections]),
    )


def _sample_rows(points, count):
    points = np.asarray(points)
    indices = np.unique(
        np.rint(np.linspace(0, len(points) - 1, min(count, len(points)))).astype(int)
    )
    return points[indices]


def _display_disk(disk):
    """Reuse a checked profile without repeating its validation or root union."""
    hub = _sample_rows(disk.hub_profile_zr, 41)
    nose = getattr(disk, "nose_profile_zr", None)
    if nose is not None:
        nose = _sample_rows(nose, 25)
        profile = np.vstack((nose[:-1], hub, disk.profile_zr[-2:]))
        edge_regions = np.zeros(len(profile), dtype=np.int64)
        edge_regions[-3:] = [1, 2, 3]
    else:
        profile = np.vstack((hub, disk.profile_zr[-3:]))
        edge_regions = np.zeros(len(profile), dtype=np.int64)
        edge_regions[-4:] = [1, 2, 3, 4]
    mesh, regions = _revolve_profile(profile, 48, edge_regions)
    return mesh, regions, len(hub)


def payload(geometry, disk=None):
    """Build one indexed blade and reference surfaces for a validated geometry.

    Fixed display limits are independent of the authoritative sampling grid.
    Accepted inputs, fingerprint and full-resolution exports remain unchanged.
    """
    disk = (
        disk
        if disk is not None
        else build_disk(
            geometry,
            stream_samples=101,
            angular_samples=16,
            nose_samples=81,
            include_root_stations=False,
        )
    )

    def mesh_data(mesh):
        return {"vertices": mesh.vertices.tolist(), "faces": mesh.faces.tolist()}

    display = _display_geometry(geometry)
    blade = blade_surface(display, cap_samples=3)
    # blade_surface orders the side faces first, then the hub and tip caps.
    # The welded topology is kept intact; regions split only display normals.
    ring_size = 2 * len(display.u) - 2
    side_faces = 2 * (len(display.v) - 1) * ring_size
    cap_faces = (len(blade.faces) - side_faces) // 2
    face_regions = np.repeat([0, 1, 2], [side_faces, cap_faces, cap_faces])
    rings = blade.vertices[: len(display.v) * ring_size].reshape(
        len(display.v), ring_size, 3
    )
    disk_mesh, disk_regions, disk_hub_samples = _display_disk(disk)
    shroud_points = geometry.channel.point(np.linspace(0, 1, 17), 1.0)
    shroud = _grid_surface(
        _xyz(shroud_points[:, None, :], np.linspace(0, 2 * np.pi, 49)), "shroud"
    )
    return {
        "blade": mesh_data(blade)
        | {
            "face_regions": face_regions.tolist(),
            "sample_grid": {
                "spanwise_samples": len(display.v),
                "streamwise_samples": len(display.u),
                "ring_size": ring_size,
            },
        },
        "disk": mesh_data(disk_mesh)
        | {
            "angular_samples": 48,
            "hub_profile_samples": disk_hub_samples,
            "face_regions": disk_regions.tolist(),
        },
        "shroud": mesh_data(shroud),
        "blade_count": geometry.blade_count,
        "edges": {
            "leading": geometry.camber[:, 0].tolist(),
            "trailing": geometry.camber[:, -1].tolist(),
            "hub": np.vstack((rings[0], rings[0, 0])).tolist(),
            "tip": np.vstack((rings[-1], rings[-1, 0])).tolist(),
        },
        "fingerprint": geometry.fingerprint,
        "preview": {
            "approximate": True,
            "streamwise_samples": len(display.u),
            "spanwise_samples": len(display.v),
        },
    }


def viewer_layout(app=None):
    """Return the bottom preview pane; the parent owns impeller-viewer-data."""
    url = app.get_relative_path(FRAME_ROUTE) if app is not None else FRAME_ROUTE
    return html.Div(
        [
            dcc.Store(id="impeller-viewer-ready"),
            html.Iframe(
                id="impeller-3d-frame",
                src=url,
                title="Interactive impeller geometry",
                allow="fullscreen",
                style={
                    "width": "100%",
                    "height": "640px",
                    "border": "0",
                    "display": "block",
                },
            ),
        ],
        className="impeller-live-preview",
    )


def register(app):
    """Serve one cached frame and bridge accepted Dash data to that frame."""
    document = _frame_html()
    route = app.config.routes_pathname_prefix.rstrip("/") + FRAME_ROUTE

    @app.server.get(route, endpoint="impeller_preview_frame")
    def preview_frame():
        return Response(
            document, mimetype="text/html", headers={"Cache-Control": "no-cache"}
        )

    app.clientside_callback(
        _DELIVER,
        Output("impeller-viewer-ready", "data"),
        Input("impeller-viewer-data", "data"),
    )


def _frame_html():
    return (
        """<!doctype html><html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>Impeller preview</title></head><body>
<div class="preview-shell">
  <div class="viewport-wrap">
    <div id="impeller-viewer" aria-label="Interactive impeller model"></div>
    <span class="viewer-units">z = shaft axis · coordinates in metres</span>
    <span id="viewer-status" role="status">Loading 3D viewer…</span>
  </div>
  <aside class="display-controls" aria-label="3D display settings"><h3>Display</h3>
    <details class="display-section" open><summary>Camera</summary>
      <label class="display-row" for="camera-view">Projection
        <select id="camera-view"><option value="3d">3D perspective</option><option value="+xy">+XY (from +Z)</option><option value="-xy">−XY (from −Z)</option><option value="+yz">+YZ (from +X)</option><option value="-yz">−YZ (from −X)</option><option value="+zx">+ZX (from +Y)</option><option value="-zx">−ZX (from −Y)</option></select></label>
      <label class="display-row" for="blade-mode">Blade display
        <select id="blade-mode"><option value="row">Full row</option><option value="single">Single blade</option></select></label>
      <label class="display-row" for="background-color">Background
        <input type="color" id="background-color" value="#edf3f6" aria-label="Background color"></label>
    </details>
    <details class="display-section" open><summary>Geometry</summary>
      <div class="object-style"><label><input type="checkbox" id="show-blades" checked> Blades</label><input type="color" id="blade-color" value="#438d9e" aria-label="Blade color"></div>
      <label class="display-row" for="blade-opacity">Opacity <input type="range" id="blade-opacity" min="0" max="1" step="0.05" value="1" aria-label="Blade opacity"></label>
      <div class="object-style"><label><input type="checkbox" id="show-disk" checked> Impeller disk</label><input type="color" id="disk-color" value="#a7b4be" aria-label="Disk color"></div>
      <label class="display-row" for="disk-opacity">Opacity <input type="range" id="disk-opacity" min="0" max="1" step="0.05" value="1" aria-label="Disk opacity"></label>
      <div class="object-style"><label><input type="checkbox" id="show-shroud"> Shroud reference</label><input type="color" id="shroud-color" value="#7da2b2" aria-label="Shroud color"></div>
      <label class="display-row" for="shroud-opacity">Opacity <input type="range" id="shroud-opacity" min="0" max="1" step="0.01" value="0.16" aria-label="Shroud opacity"></label>
      <label class="display-check"><input type="checkbox" id="show-edges"> Blade boundaries</label>
    </details>
    <details class="display-section"><summary>Blade sampling</summary>
      <div class="object-style"><label><input type="checkbox" id="show-sample-grid"> Sample grid</label><input type="color" id="sample-grid-color" value="#344e5e" aria-label="Sample grid color"></div>
      <div class="object-style"><label><input type="checkbox" id="show-sample-points"> Sampled points</label><input type="color" id="sample-point-color" value="#ba6f1d" aria-label="Sample point color"></div>
      <label class="display-row" for="sample-point-size">Point size <input type="range" id="sample-point-size" min="1" max="8" step="1" value="3" aria-label="Sample point size"></label>
      <p>The grid joins the displayed chord and span samples. It omits triangulation diagonals. Sampling overlays do not change STL export.</p>
    </details>
    <div class="display-actions"><button id="reset-view" type="button">Reset view</button>
      <button id="fullscreen-view" type="button">Fullscreen</button></div>
    <p>Drag to rotate. Scroll to zoom. Right-drag to pan.</p>
    <p>Click the orientation cube to align the model.</p>
    <p class="disk-caption">The hub nose and disk follow the current engineering controls. Download full STL below exports the fused assembly.</p>
  </aside>
</div>
<script>window.impellerReport=null;
"""
        + _RECEIVE
        + "</script>"
        + inline_viewer_assets()
        + "<style>"
        + _STYLE
        + "</style></body></html>"
    )


_DELIVER = """function(data) {
  if(!data) return window.dash_clientside.no_update;
  const frame=document.getElementById('impeller-3d-frame');
  if(!frame) return window.dash_clientside.no_update;
  let bridge=window.__impellerPreviewBridge;
  if(!bridge || bridge.frame!==frame) {
    if(bridge) window.removeEventListener('message',bridge.listener);
    bridge={frame,sequence:0,latest:null};
    bridge.send=()=>{if(bridge.latest && frame.contentWindow) frame.contentWindow.postMessage({
      type:'turbodash-impeller-geometry',sequence:bridge.sequence,geometry:bridge.latest
    },window.location.origin);};
    bridge.listener=event=>{
      if(event.origin!==window.location.origin || event.source!==frame.contentWindow) return;
      if(event.data?.type==='turbodash-impeller-ready') bridge.send();
    };
    window.addEventListener('message',bridge.listener);
    frame.addEventListener('load',bridge.send);
    window.__impellerPreviewBridge=bridge;
  }
  bridge.sequence+=1;bridge.latest=data;bridge.send();
  return {sequence:bridge.sequence,fingerprint:data.fingerprint};
}"""


_RECEIVE = """
let pendingGeometry=null,appliedSequence=-1;
function receiveGeometry() {
  if(!pendingGeometry || !window.impellerViewer || pendingGeometry.sequence<=appliedSequence) return;
  const packet=pendingGeometry;
  try {
    window.impellerViewer.updateGeometry(packet.geometry);
    appliedSequence=packet.sequence;
    document.getElementById('impeller-viewer').dataset.sequence=String(appliedSequence);
    window.parent.postMessage({type:'turbodash-impeller-applied',sequence:appliedSequence,
      fingerprint:packet.geometry.fingerprint},window.location.origin);
  } catch(error) {
    document.getElementById('viewer-status').textContent='Could not update the preview: '+error.message;
    window.parent.postMessage({type:'turbodash-impeller-error',sequence:packet.sequence,
      error:error.message},window.location.origin);
  }
}
window.addEventListener('message',event=>{
  if(event.source!==window.parent || event.origin!==window.location.origin) return;
  const packet=event.data;
  if(packet?.type!=='turbodash-impeller-geometry' || !Number.isInteger(packet.sequence)
    || packet.sequence<=appliedSequence || packet.sequence<(pendingGeometry?.sequence ?? -1)) return;
  pendingGeometry=packet;receiveGeometry();
});
window.addEventListener('impeller-viewer-ready',()=>{
  receiveGeometry();
  window.parent.postMessage({type:'turbodash-impeller-ready'},window.location.origin);
});
"""


_STYLE = """
*{box-sizing:border-box}html,body{margin:0;width:100%;height:100%;font:13px 'Segoe UI',Arial,sans-serif;color:#233541;background:#fafcfc}
.preview-shell{height:100%;display:flex;min-width:0}.viewport-wrap{position:relative;flex:1 1 0;min-width:0;background:radial-gradient(ellipse at 40% 35%,#fff,#e7eef2)}
.display-controls{flex:0 0 240px;width:240px;overflow:auto;padding:16px;background:#fafcfc;border-left:1px solid #d6e0e5}
.display-controls h3{font-size:15px;margin:0 0 10px}.display-section{border-bottom:1px solid #dce5ea;padding:12px 0}.display-section summary{font-size:12px;font-weight:600;cursor:pointer;margin-bottom:10px}.display-section:not([open]) summary{margin-bottom:0}
.display-row{display:flex;align-items:center;justify-content:space-between;gap:9px;font-size:11px;margin:11px 0}.display-row select{width:126px;min-width:0}.display-row input[type=range]{width:112px;min-width:0}
.display-controls select{border:1px solid #bbcbd3;border-radius:5px;background:white;padding:6px;font:inherit;color:inherit}
.object-style{display:flex;align-items:center;justify-content:space-between;gap:8px;margin:12px 0 5px;font-size:12px}.object-style label,.display-check{display:flex;align-items:center;gap:6px;font-size:12px}.display-check{margin-top:17px}.display-controls input[type=checkbox]{margin:0;accent-color:#176b89}.display-controls input[type=color]{width:33px;height:27px;padding:2px;border:1px solid #bdcdd5;border-radius:5px;background:#fff;cursor:pointer;flex-shrink:0}
input[type=range]{accent-color:#176b89}.display-actions{display:flex;gap:7px;flex-wrap:wrap;margin:18px 0}
button{font:12px 'Segoe UI',sans-serif;border:1px solid #c1d0d8;background:white;color:#345563;padding:7px 9px;border-radius:5px;cursor:pointer}button:hover{background:#e8f0f8}
.display-controls p{font-size:11px;line-height:1.65;color:#627888}.disk-caption{border-top:1px solid #d9e3e9;padding-top:13px;margin-top:24px}
.viewer-units{position:absolute;left:14px;top:16px;pointer-events:none;font-size:10px;color:#718995}
#viewer-status{position:absolute;bottom:15px;right:16px;left:190px;font-size:11px;color:#657d87;pointer-events:none}
.viewport-wrap>.td-vtk-host#impeller-viewer{position:absolute;inset:0;width:100%;height:100%;min-height:0;max-height:none;border:0;border-radius:0;background:transparent}
.viewport-wrap:fullscreen{width:100vw;height:100vh;background:#edf3f6}button:focus-visible,select:focus-visible,input:focus-visible{outline:2px solid #2462d1;outline-offset:3px}
@media(max-width:650px){.preview-shell{flex-direction:column;overflow:auto}.viewport-wrap{flex:0 0 390px;min-height:390px}.display-controls{flex:0 0 auto;width:100%;overflow:visible;padding:10px 14px;border-left:0;border-top:1px solid #d6e0e5}.display-controls h3{display:none}.display-section{padding:10px 0}.display-row select,.display-row input[type=range]{width:140px}.display-actions{margin:12px 0}#viewer-status{left:150px;font-size:10px}.viewer-units{font-size:9px}}
"""
