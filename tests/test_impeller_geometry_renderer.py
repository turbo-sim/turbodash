"""Persistent native canvases resize only when their viewport changes."""

from importlib.util import find_spec
from pathlib import Path
import shutil
import subprocess

import pytest


def test_geometry_updates_and_panning_retain_the_existing_drawing_buffer():
    node = shutil.which("node")
    if not node:
        module = find_spec("playwright")
        candidate = Path(module.origin).parent / "driver/node.exe" if module else None
        node = str(candidate) if candidate and candidate.is_file() else None
    if not node:
        pytest.skip("Node is needed for native drawing buffer checks")
    source = Path(__file__).parents[1] / "turbodash/apps/app_impeller/assets/impeller_geometry_plots.js"
    script = r"""
const fs=require('fs'),vm=require('vm'),assert=require('assert');
global.document={readyState:'loading',addEventListener(){}};
global.window={dash_clientside:{}};
const source=fs.readFileSync(process.argv[1],'utf8').replace("if(document.readyState==='loading')", "window.__testPlot=GeometryPlot;if(document.readyState==='loading')");
vm.runInThisContext(source);
const plot=Object.create(window.__testPlot.prototype),resizes=[];
plot.renderer={setDrawingBufferSize:(...args)=>resizes.push(args)};
plot.resizeRenderer(800,420);
// Data edits, pointer previews, pans, and fits keep the same viewport.
for(let frame=0;frame<40;frame++)plot.resizeRenderer(800,420);
assert.deepEqual(resizes,[[800,420,1]],'same-size canvas assignments clear its buffer');
plot.resizeRenderer(920,420);plot.resizeRenderer(920,440);
assert.deepEqual(resizes.slice(1),[[920,420,1],[920,440,1]],'both viewport axes remain responsive');
for(const ratio of [1.5,2]){window.devicePixelRatio=ratio;plot.resizeRenderer(920,440);plot.resizeRenderer(920,440);}
assert.deepEqual(resizes.slice(3),[[920,440,1.5],[920,440,2]],'DPR changes resize the buffer once without changing logical axes');
plot.drawingLimits={width:1200,height:1200};plot.resizeRenderer(920,440);
assert.equal(resizes.at(-1)[2],1200/920,'large high-DPR canvases respect GPU buffer limits');
assert(window.__testPlot.prototype.render.toString().includes('this.resizeRenderer(d.width,d.height)'));
"""
    result = subprocess.run([node, "-e", script, str(source)], text=True, capture_output=True)
    assert result.returncode == 0, result.stdout + result.stderr


def test_native_redraw_retains_shader_programs_and_releases_retired_resources():
    node = shutil.which("node")
    if not node:
        module = find_spec("playwright")
        candidate = Path(module.origin).parent / "driver/node.exe" if module else None
        node = str(candidate) if candidate and candidate.is_file() else None
    if not node:
        pytest.skip("Node is needed for native material lifecycle checks")
    source = Path(__file__).parents[1] / "turbodash/apps/app_impeller/assets/impeller_geometry_plots.js"
    script = r"""
const fs=require('fs'),vm=require('vm'),assert=require('assert');
const element=()=>({style:{},setAttribute(){},getBoundingClientRect(){return {width:20,height:20};}});
global.document={readyState:'loading',addEventListener(){},createElement:element};
global.CustomEvent=class {};
global.window={dash_clientside:{}};
const programs=new Map(),materials=[],geometries=[];
let compilations=0;
class Material {
  constructor(program){this.program=program;this.acquired=false;this.disposals=0;materials.push(this);}
  acquire(){if(this.acquired)return;const count=programs.get(this.program)||0;if(!count)compilations++;programs.set(this.program,count+1);this.acquired=true;}
  dispose(){this.disposals++;assert.equal(this.disposals,1,'shared retired materials are released once');if(this.acquired)programs.set(this.program,programs.get(this.program)-1);}
}
class Geometry {
  constructor(){this.disposals=0;geometries.push(this);}
  setAttribute(){}
  dispose(){this.disposals++;assert.equal(this.disposals,1);}
}
const group=()=>({children:[],add(object){this.children.push(object);},remove(object){this.children.splice(this.children.indexOf(object),1);}});
window.__testThree={BufferGeometry:Geometry,Float32BufferAttribute:class {},LineBasicMaterial:class extends Material {constructor(){super('grid');}},LineSegments:class {constructor(geometry,material){this.geometry=geometry;this.material=material;}}};
const source=fs.readFileSync(process.argv[1],'utf8').replace("if(document.readyState==='loading')", "THREE=window.__testThree;window.__testPlot=GeometryPlot;if(document.readyState==='loading')");
vm.runInThisContext(source);
const plot=Object.create(window.__testPlot.prototype);
Object.assign(plot,{retiredMaterials:new Set(),host:{clientWidth:800,dispatchEvent(){}},grid:group(),content:group(),data:{curves:[]},scene:{},camera:{},axes:{replaceChildren(){}},
  dimensions:()=>({width:800,height:420,left:84,right:24,top:18,bottom:74}),visibleBounds:()=>[[0,0],[1,1]],resizeRenderer(){},cameraFor(){},niceTicks:()=>[],drawMeshes(){},drawHandles(){},drawLegend(){}});
plot.drawPatches=function(){const material=new Material('line');this.content.add({geometry:new Geometry(),material});};
plot.renderer={setScissorTest(){},clear(){},setViewport(){},setScissor(){},render(){
  for(const material of plot.retiredMaterials)assert.equal(material.disposals,0,'old programs must survive until the replacement draw');
  for(const objects of [plot.grid.children,plot.content.children])for(const object of objects)for(const material of Array.isArray(object.material)?object.material:[object.material])material.acquire();
}};
for(let frame=0;frame<8;frame++){
  const before=materials.filter(material=>!material.disposals),oldGeometry=geometries.filter(geometry=>!geometry.disposals);
  // Include a shared material array: retirement must deduplicate ownership.
  if(frame===1){const shared=plot.content.children[0].material;plot.content.add({geometry:new Geometry(),material:[shared]});oldGeometry.push(geometries.at(-1));}
  plot.contentDirty=true;plot.render();
  assert(before.every(material=>material.disposals===1));
  assert(oldGeometry.every(geometry=>geometry.disposals===1),'replaced buffers are freed immediately');
  assert.equal(plot.retiredMaterials.size,0,'no retired batch survives a completed draw');
  assert.deepEqual([...programs.values()],[1,1],'only current grid and curve references remain');
}
assert.equal(compilations,2,'unchanged shader variants compile only on the initial draw');
const before=materials.filter(material=>!material.disposals);
plot.contentDirty=true;plot.renderer.render=()=>{throw new Error('draw failed');};
assert.throws(()=>plot.render(),/draw failed/);
assert(before.every(material=>material.disposals===1),'failed draws still release the retired scene');
assert.equal(plot.retiredMaterials.size,0);
"""
    result = subprocess.run([node, "-e", script, str(source)], text=True, capture_output=True)
    assert result.returncode == 0, result.stdout + result.stderr


def test_mesh_edges_are_batched_independent_segments_without_quad_diagonals():
    node = shutil.which("node")
    if not node:
        module = find_spec("playwright")
        candidate = Path(module.origin).parent / "driver/node.exe" if module else None
        node = str(candidate) if candidate and candidate.is_file() else None
    if not node:
        pytest.skip("Node is needed for native segment checks")
    source = Path(__file__).parents[1] / "turbodash/apps/app_impeller/assets/impeller_geometry_plots.js"
    script = r"""
const fs=require('fs'),vm=require('vm'),assert=require('assert');
global.document={readyState:'loading',addEventListener(){}};global.window={dash_clientside:{}};
class Geometry {setPositions(points){this.positions=points;}}
class SegmentsGeometry extends Geometry {}
class Material {constructor(){this.userData={};}}
class Line {constructor(geometry,material){this.geometry=geometry;this.material=material;this.distanceCalls=0;}computeLineDistances(){this.distanceCalls++;}}
class Segments extends Line {}
window.__types={Geometry,SegmentsGeometry,Material,Line,Segments};
window.__basicThree={BufferGeometry:class {setAttribute(name,value){this[name]=value;}},BufferAttribute:class {constructor(array,itemSize){this.array=array;this.itemSize=itemSize;}},LineBasicMaterial:Material,LineSegments:class {constructor(geometry,material){this.geometry=geometry;this.material=material;this.userData={};}}};
const source=fs.readFileSync(process.argv[1],'utf8').replace("if(document.readyState==='loading')",
 "THREE=window.__basicThree;LineGeometry=window.__types.Geometry;LineSegmentsGeometry=window.__types.SegmentsGeometry;LineMaterial=window.__types.Material;Line2=window.__types.Line;LineSegments2=window.__types.Segments;window.__plotType=GeometryPlot;if(document.readyState==='loading')");
vm.runInThisContext(source);
const plot=Object.create(window.__plotType.prototype),objects=[];plot.content={add:object=>objects.push(object)};
const quad=[[0,0],[1,0],[1,0],[1,1],[1,1],[0,1],[0,1],[0,0]],points=Array.from({length:2000},()=>quad).flat();
plot.line({points,segments:true,color:'#333',width:1});
assert.equal(objects.length,1,'thousands of cell edges use one draw object');
assert(objects[0] instanceof Segments);assert(objects[0].geometry instanceof SegmentsGeometry);
assert(objects[0].geometry.positions instanceof Float32Array);
assert.equal(objects[0].geometry.positions.length,points.length*3);
assert.deepEqual([...objects[0].geometry.positions.slice(0,24)],quad.flatMap(p=>[...p,0]),'only supplied perimeter pairs reach the GPU');
assert.equal(objects[0].distanceCalls,0,'solid mesh edges do not build unused dash-distance buffers');
plot.line({points:quad,segments:true,dash:true});assert.equal(objects[1].distanceCalls,1);
plot.line({points:[[0,0],[1,1],[2,1]]});
assert(!(objects[2] instanceof Segments));assert.equal(objects[2].distanceCalls,1,'curve behavior is retained');
plot.line({points,hairline:true,segments:true,name:'Cell edges'});
assert(objects[3] instanceof window.__basicThree.LineSegments,'fine cell grids use native GPU lines');
assert.deepEqual([...objects[3].geometry.position.array.slice(0,24)],quad.flatMap(p=>[...p,0]));
assert.equal(objects[3].userData.plotCurveName,'Cell edges');
"""
    result = subprocess.run([node, "-e", script, str(source)], text=True, capture_output=True)
    assert result.returncode == 0, result.stdout + result.stderr
