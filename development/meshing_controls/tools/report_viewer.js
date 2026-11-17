import * as THREE from 'mesh/three';

const DATA = JSON.parse(document.getElementById('mesh-data').textContent);
const byId = id => document.getElementById(id);
const decoded = new Map();
function unpack(value, type) {
  const bytes = Uint8Array.from(atob(value), x=>x.charCodeAt(0));
  return new type(bytes.buffer);
}
function getMesh(caseId, level) {
  const key = `${caseId}/${level}`;
  if(decoded.has(key)) return decoded.get(key);
  const raw = DATA.cases[caseId].meshes[level];
  if(!raw) return null;
  const mesh = {...raw, key};
  for(const [name, kind] of Object.entries({xy:Float64Array,offsets:Uint32Array,indices:Uint32Array,
    area:Float64Array,layer:Uint16Array,inflation:Uint8Array,skew:Float32Array,
    neighbour:Float32Array,tags:Uint32Array})) mesh[name]=unpack(raw[name],kind);
  decoded.set(key, mesh);
  return mesh;
}
function cellNodes(mesh, i) { return mesh.indices.subarray(mesh.offsets[i],mesh.offsets[i+1]); }
function numbers(value) { return Number(value).toLocaleString(undefined,{maximumSignificantDigits:7}); }
function niceTicks(lo,hi) {
  const span=hi-lo, base=10**Math.floor(Math.log10(span/5));
  const step=[1,2,2.5,5,10].map(x=>x*base).find(x=>span/x<=7) || base*10;
  const ticks=[];
  for(let x=Math.ceil((lo-step*1e-7)/step)*step;x<=hi+step*1e-7;x+=step) ticks.push(Math.abs(x)<step*1e-8?0:x);
  return ticks;
}
function tickLabel(value,span) {
  const decimals=Math.max(0,Math.min(12,1-Math.floor(Math.log10(span/5))));
  return value.toFixed(decimals).replace(/(\.\d*?)0+$/,'$1').replace(/\.$/,'');
}
const svgNode=(name,attrs,text)=>{const n=document.createElementNS('http://www.w3.org/2000/svg',name);for(const[k,v]of Object.entries(attrs))n.setAttribute(k,v);if(text!==undefined)n.textContent=text;return n;};

class Pane {
  constructor(id, explorer) {
    this.id=id;this.explorer=explorer;this.host=byId(id);this.plot=this.host.querySelector('.plot');this.svg=this.host.querySelector('svg');
    this.level=this.host.querySelector('.level-select');this.info=this.host.querySelector('.cell-info');
    this.scene=new THREE.Scene();this.scene.background=new THREE.Color('white');
    this.camera=new THREE.OrthographicCamera(-1,1,1,-1,.1,100);
    this.renderer=new THREE.WebGLRenderer({antialias:true,preserveDrawingBuffer:true});
    this.renderer.outputColorSpace=THREE.SRGBColorSpace;this.renderer.setClearColor('white');
    const gl=this.renderer.getContext(),viewportLimits=gl.getParameter(gl.MAX_VIEWPORT_DIMS),bufferLimit=gl.getParameter(gl.MAX_RENDERBUFFER_SIZE);
    this.drawingLimits={width:Math.min(viewportLimits[0],bufferLimit),height:Math.min(viewportLimits[1],bufferLimit)};
    this.renderer.domElement.setAttribute('aria-label',`${DATA.cases[explorer.caseId].title}, ${id.includes('-left-')?'left':'right'} mesh view. Drag to pan, scroll to zoom, click a cell to inspect.`);
    this.renderer.domElement.title='Drag to pan · scroll to zoom about the pointer · click a cell to inspect · Home to fit';
    this.renderer.domElement.tabIndex=0;this.plot.prepend(this.renderer.domElement);
    this.fillMaterial=new THREE.MeshBasicMaterial({vertexColors:true,side:THREE.DoubleSide,depthTest:false});
    this.edgeMaterial=new THREE.LineBasicMaterial({color:'#323232',transparent:true,opacity:.73,depthTest:false});
    this.view={cx:0,cy:0,width:1};this.worstIndex=-1;this.selected=null;
    new ResizeObserver(()=>this.resize()).observe(this.plot);
    // Browser zoom and moving the window between displays can change DPR
    // without changing the plot's CSS dimensions.
    this.onDisplayScaleChange=()=>{this.watchDisplayScale();this.resize();};
    this.watchDisplayScale();
    window.addEventListener('resize',()=>this.resize());
    this.level.addEventListener('change',()=>loadPane(this,true));
    this.host.querySelector('.worst-button').addEventListener('click',()=>this.worst());
    this.host.querySelector('.fit-button').addEventListener('click',()=>this.fit(true));
    const canvas=this.renderer.domElement;
    canvas.addEventListener('wheel',event=>{
      event.preventDefault();if(!this.mesh)return;
      const p=this.worldAt(event.clientX,event.clientY);if(!p)return;
      const ratio=Math.exp(Math.max(-.8,Math.min(.8,event.deltaY*.0015)));
      const width=Math.min(this.homeWidth*50,Math.max(this.homeWidth*1e-7,this.view.width*ratio));
      const f=width/this.view.width;
      this.view={cx:p.x+(this.view.cx-p.x)*f,cy:p.y+(this.view.cy-p.y)*f,width};this.changed();
    },{passive:false});
    canvas.addEventListener('pointerdown',event=>{
      if(!this.worldAt(event.clientX,event.clientY))return;
      canvas.setPointerCapture(event.pointerId);this.drag={x:event.clientX,y:event.clientY,cx:this.view.cx,cy:this.view.cy,moved:0};
    });
    canvas.addEventListener('pointermove',event=>{
      if(!this.drag)return;
      const dx=event.clientX-this.drag.x,dy=event.clientY-this.drag.y;
      this.drag.moved=Math.max(this.drag.moved,Math.hypot(dx,dy));
      this.view.cx=this.drag.cx-dx*this.view.width/this.innerW;
      this.view.cy=this.drag.cy+dy*this.view.width/this.innerW;this.changed();
    });
    canvas.addEventListener('pointerup',event=>{
      if(!this.drag)return;
      if(this.drag.moved<4)this.pick(event.clientX,event.clientY);
      this.drag=null;
    });
    canvas.addEventListener('keydown',event=>{
      if(event.key==='Home'||event.key==='0'){this.fit(true);event.preventDefault();}
      if(event.key==='+'||event.key==='='){this.view.width*=.7;this.changed();event.preventDefault();}
      if(event.key==='-'){this.view.width/= .7;this.changed();event.preventDefault();}
    });
    this.resize();
  }
  clearObjects() {
    for(const obj of [...this.scene.children]){this.scene.remove(obj);obj.traverse(child=>{child.geometry?.dispose();if(child.userData.disposeMaterial)child.material?.dispose();});}
  }
  setMesh(mesh, keepView=false) {
    const previous=this.view;this.clearObjects();this.mesh=mesh;this.worstIndex=-1;this.selected=null;
    this.origin=[(mesh.bounds[0]+mesh.bounds[2])/2,(mesh.bounds[1]+mesh.bounds[3])/2];
    const positions=[],faceCells=[],edgePositions=[];
    for(let i=0;i<mesh.cells;i++) {
      const nodes=cellNodes(mesh,i);
      for(let j=1;j<nodes.length-1;j++) {
        for(const node of [nodes[0],nodes[j],nodes[j+1]])positions.push(mesh.xy[node*2]-this.origin[0],mesh.xy[node*2+1]-this.origin[1],0);
        faceCells.push(i);
      }
      for(let j=0;j<nodes.length;j++)for(const node of[nodes[j],nodes[(j+1)%nodes.length]])edgePositions.push(mesh.xy[node*2]-this.origin[0],mesh.xy[node*2+1]-this.origin[1],.01);
    }
    this.faceCells=new Uint32Array(faceCells);
    const geometry=new THREE.BufferGeometry();geometry.setAttribute('position',new THREE.Float32BufferAttribute(positions,3));
    geometry.setAttribute('color',new THREE.BufferAttribute(new Float32Array(positions.length),3));geometry.computeBoundingSphere();
    this.surface=new THREE.Mesh(geometry,this.fillMaterial);this.surface.renderOrder=1;this.scene.add(this.surface);
    const edgeGeometry=new THREE.BufferGeometry();edgeGeometry.setAttribute('position',new THREE.Float32BufferAttribute(edgePositions,3));
    this.edges=new THREE.LineSegments(edgeGeometry,this.edgeMaterial);this.edges.renderOrder=2;this.scene.add(this.edges);
    const blade=DATA.cases[this.explorer.caseId].blade;
    const shape=new THREE.Shape();blade.forEach((p,i)=>i?shape.lineTo(p[0]-this.origin[0],p[1]-this.origin[1]):shape.moveTo(p[0]-this.origin[0],p[1]-this.origin[1]));
    const metal=new THREE.Mesh(new THREE.ShapeGeometry(shape),new THREE.MeshBasicMaterial({color:'#a8aeb3',side:THREE.DoubleSide,depthTest:false}));
    metal.renderOrder=3;metal.userData.disposeMaterial=true;this.scene.add(metal);
    this.highlight=new THREE.Group();this.highlight.renderOrder=5;this.scene.add(this.highlight);
    this.homeWidth=Math.max(mesh.bounds[2]-mesh.bounds[0],(mesh.bounds[3]-mesh.bounds[1])*(this.innerW/this.innerH||1))*1.08;
    const growth=Number(mesh.summary.actual_growth).toPrecision(4),requested=Number(mesh.summary.requested_growth).toPrecision(4);
    this.host.querySelector('.mesh-meta').textContent=`${mesh.cells.toLocaleString()} cells · ${mesh.summary.triangles} triangles · ${mesh.summary.layers} layers · growth ${growth}${Math.abs(mesh.summary.actual_growth-mesh.summary.requested_growth)>1e-8?` (max ${requested})`:''} · Gmsh ${mesh.summary.algorithm}`;
    this.host.querySelector('.mesh-meta').title=`Reference-chart targets [mm]: core cap ${numbers(mesh.summary.target_size)}, first height ${numbers(mesh.summary.first_height)}, thickness ${numbers(mesh.summary.thickness)}. Resolution multiplier ${numbers(mesh.summary.resolution_scale)}.`;
    this.info.innerHTML='<span>No cell selected.</span>';
    if(keepView)this.view=previous;else this.fit(false);
    this.recolor();this.render();
  }
  resize() {
    this.w=Math.max(1,this.plot.clientWidth);this.h=Math.max(1,this.plot.clientHeight);this.pad={l:61,r:18,t:20,b:49};
    this.innerW=Math.max(1,this.w-this.pad.l-this.pad.r);this.innerH=Math.max(1,this.h-this.pad.t-this.pad.b);
    this.syncDrawingBuffer();this.svg.setAttribute('viewBox',`0 0 ${this.w} ${this.h}`);
    this.render();
  }
  watchDisplayScale() {
    this.displayScaleQuery?.removeEventListener('change',this.onDisplayScaleChange);
    this.displayScaleQuery=window.matchMedia(`(resolution: ${window.devicePixelRatio||1}dppx)`);
    this.displayScaleQuery.addEventListener('change',this.onDisplayScaleChange);
  }
  syncDrawingBuffer() {
    const requested=Number(window.devicePixelRatio)||1;
    const ratio=Math.min(requested,this.drawingLimits.width/this.w,this.drawingLimits.height/this.h);
    if(this.bufferWidth===this.w&&this.bufferHeight===this.h&&this.bufferRatio===ratio)return;
    // CSS dimensions stay bound to .plot. Only the backing buffer uses
    // physical pixels; viewport/scissor and the SVG axes use logical pixels.
    this.renderer.setDrawingBufferSize(this.w,this.h,ratio);
    this.bufferWidth=this.w;this.bufferHeight=this.h;this.bufferRatio=ratio;
  }
  fit(propagate=false) {
    if(!this.mesh)return;
    const b=this.mesh.bounds;this.homeWidth=Math.max(b[2]-b[0],(b[3]-b[1])*this.innerW/this.innerH)*1.08;
    this.view={cx:(b[0]+b[2])/2,cy:(b[1]+b[3])/2,width:this.homeWidth};
    if(propagate)this.changed();else this.render();
  }
  changed() {this.render();if(this.explorer.sync.checked)for(const pane of this.explorer.panes)if(pane!==this){pane.view={...this.view};pane.render();}}
  render() {
    if(!this.mesh||!this.innerW)return;
    this.syncDrawingBuffer();
    const height=this.view.width*this.innerH/this.innerW;
    Object.assign(this.camera,{left:-this.view.width/2,right:this.view.width/2,top:height/2,bottom:-height/2});
    this.camera.position.set(this.view.cx-this.origin[0],this.view.cy-this.origin[1],10);this.camera.updateProjectionMatrix();
    this.renderer.setScissorTest(false);this.renderer.setViewport(0,0,this.w,this.h);this.renderer.clear();
    this.renderer.setScissorTest(true);this.renderer.setScissor(this.pad.l,this.pad.b,this.innerW,this.innerH);this.renderer.setViewport(this.pad.l,this.pad.b,this.innerW,this.innerH);
    this.renderer.render(this.scene,this.camera);this.renderer.setScissorTest(false);this.axes(height);
  }
  axes(height) {
    this.svg.replaceChildren();const p=this.pad,x0=this.view.cx-this.view.width/2,x1=this.view.cx+this.view.width/2,y0=this.view.cy-height/2,y1=this.view.cy+height/2;
    const text=(x,y,value,attrs={})=>this.svg.append(svgNode('text',{x,y,fill:'#111','font-size':11,'font-family':'Segoe UI, Arial, sans-serif',...attrs},value));
    const line=(x1,y1,x2,y2)=>this.svg.append(svgNode('line',{x1,y1,x2,y2,stroke:'#111','stroke-width':1}));
    this.svg.append(svgNode('rect',{x:p.l,y:p.t,width:this.innerW,height:this.innerH,fill:'none',stroke:'#111','stroke-width':1.2}));
    for(const tick of niceTicks(x0,x1)){const x=p.l+(tick-x0)/this.view.width*this.innerW;line(x,p.t,x,p.t+6);line(x,p.t+this.innerH,x,p.t+this.innerH-6);text(x,p.t+this.innerH+18,tickLabel(tick,this.view.width),{'text-anchor':'middle'});}
    for(const tick of niceTicks(y0,y1)){const y=p.t+(y1-tick)/height*this.innerH;line(p.l,y,p.l+6,y);line(p.l+this.innerW,y,p.l+this.innerW-6,y);text(p.l-8,y+4,tickLabel(tick,height),{'text-anchor':'end'});}
    text(p.l+this.innerW/2,this.h-5,"m′ [dimensionless]",{'font-size':13,'text-anchor':'middle'});
    text(15,p.t+this.innerH/2,'θ [rad]',{'font-size':13,'text-anchor':'middle',transform:`rotate(-90 15 ${p.t+this.innerH/2})`});
  }
  worldAt(clientX,clientY) {
    const r=this.renderer.domElement.getBoundingClientRect();
    const x=(clientX-r.left)*this.w/r.width-this.pad.l,y=(clientY-r.top)*this.h/r.height-this.pad.t;
    if(x<0||x>this.innerW||y<0||y>this.innerH)return null;
    return{x:this.view.cx+(x/this.innerW-.5)*this.view.width,y:this.view.cy+(.5-y/this.innerH)*this.view.width*this.innerH/this.innerW,px:x,py:y};
  }
  recolor() {
    if(!this.mesh)return;const mode=this.explorer.colorSelect.value,colors=this.surface.geometry.attributes.color, color=new THREE.Color();
    const limits=mode==='region'?null:this.explorer.colorLimits(mode);
    let out=0;
    for(const i of this.faceCells) {
      if(mode==='region')color.set(this.mesh.inflation[i]?'#bedcf0':'#ffebcb');
      else {
        const value=mode==='area'?this.mesh.area[i]:mode==='neighbour'?this.mesh.neighbour[i]:this.mesh.skew[i];
        const fraction=mode==='skew'?(value-limits[0])/(limits[1]-limits[0]):Math.log(Math.max(value,limits[0])/limits[0])/Math.log(limits[1]/limits[0]);
        color.setHSL(.61*(1-Math.max(0,Math.min(1,fraction))),.78,.53);
      }
      for(let vertex=0;vertex<3;vertex++) {colors.array[out++]=color.r;colors.array[out++]=color.g;colors.array[out++]=color.b;}
    }
    colors.needsUpdate=true;this.edges.visible=this.explorer.showEdges.checked;this.render();
  }
  pick(x,y) {
    const p=this.worldAt(x,y);if(!p)return;
    const ray=new THREE.Raycaster();ray.setFromCamera(new THREE.Vector2(p.px/this.innerW*2-1,1-p.py/this.innerH*2),this.camera);
    const hits=ray.intersectObject(this.surface);if(hits.length)this.inspect(this.faceCells[hits[0].faceIndex]);
  }
  clearHighlight() {
    for(const obj of [...this.highlight.children]){this.highlight.remove(obj);obj.geometry?.dispose();obj.material?.dispose();}
  }
  markCell(i,color) {
    const positions=[],nodes=cellNodes(this.mesh,i);
    for(let j=1;j<nodes.length-1;j++)for(const node of[nodes[0],nodes[j],nodes[j+1]])positions.push(this.mesh.xy[node*2]-this.origin[0],this.mesh.xy[node*2+1]-this.origin[1],.05);
    const geometry=new THREE.BufferGeometry();geometry.setAttribute('position',new THREE.Float32BufferAttribute(positions,3));
    const mesh=new THREE.Mesh(geometry,new THREE.MeshBasicMaterial({color,side:THREE.DoubleSide,depthTest:false}));mesh.renderOrder=6;mesh.userData.disposeMaterial=true;this.highlight.add(mesh);
  }
  inspect(i) {
    this.selected=i;this.clearHighlight();this.markCell(i,'#d95f22');
    const m=this.mesh,region=m.inflation[i]?`Inflation / inferred layer ${m.layer[i]}`:'Core';
    this.info.innerHTML=`<b>Cell ${i} · Gmsh element ${m.tags[i]}</b><dl><dt>Type / region</dt><dd>${cellNodes(m,i).length===3?'Triangle':'Quadrilateral'} / ${region}</dd><dt>Area [reference mm²]</dt><dd>${numbers(m.area[i])}</dd><dt>Maximum neighbour area ratio</dt><dd>${numbers(m.neighbour[i])}</dd><dt>Equiangular skewness</dt><dd>${numbers(m.skew[i])}</dd></dl>`;
    this.render();
  }
  worst() {
    if(!this.mesh?.pairs.length)return;
    this.worstIndex=(this.worstIndex+1)%this.mesh.pairs.length;
    const pair=this.mesh.pairs[this.worstIndex];this.clearHighlight();this.markCell(pair.inflation,'#006fa4');this.markCell(pair.core,'#e56824');
    const nodes=[...cellNodes(this.mesh,pair.inflation),...cellNodes(this.mesh,pair.core)];
    const xs=nodes.map(i=>this.mesh.xy[i*2]),ys=nodes.map(i=>this.mesh.xy[i*2+1]);
    this.view={cx:(Math.max(...xs)+Math.min(...xs))/2,cy:(Math.max(...ys)+Math.min(...ys))/2,width:Math.max(Math.max(...xs)-Math.min(...xs),(Math.max(...ys)-Math.min(...ys))*this.innerW/this.innerH)*7};
    const last=this.mesh.area[pair.inflation],core=this.mesh.area[pair.core];
    this.info.innerHTML=`<b>Interface pair ${this.worstIndex+1} / ${this.mesh.pairs.length}</b><dl><dt>Area ratio</dt><dd>${numbers(pair.area_ratio)} (${pair.core_over_last_area<1?'contraction into core':'expansion into core'})</dd><dt>Last inflation / first core</dt><dd>Cells ${pair.inflation} / ${pair.core} · core ${pair.core_vertices===3?'triangle':'quad'}</dd><dt>Areas [reference mm²]</dt><dd>${numbers(last)} / ${numbers(core)}</dd><dt>Inferred column exit</dt><dd>${pair.column_exit?'Yes':'Side / ambiguous membership'}</dd></dl>`;
    this.changed();
  }
}
let panes=[];
let observedDisplayScale=Number(window.devicePixelRatio)||1;
function checkDisplayScale() {
  const current=Number(window.devicePixelRatio)||1;
  // Some browser/display changes omit both resize and resolution events.
  // One shared frame check updates the panes only when the ratio changes.
  if(current!==observedDisplayScale) {
    observedDisplayScale=current;
    for(const pane of panes){pane.watchDisplayScale();pane.resize();}
  }
  requestAnimationFrame(checkDisplayScale);
}
function loadPane(pane,keepView=false) {
  const mesh=getMesh(pane.explorer.caseId,Number(pane.level.value));
  if(mesh)pane.setMesh(mesh,keepView);
  pane.explorer.recolor();
}
class Explorer {
  constructor(caseId) {
    this.caseId=caseId;this.host=byId(`${caseId}-explorer`);
    this.colorSelect=this.host.querySelector('.color-select');
    this.sync=this.host.querySelector('.sync-view');this.showEdges=this.host.querySelector('.show-edges');
    this.panes=['left','right'].map(side=>new Pane(`${caseId}-${side}-pane`,this));
    this.colorSelect.addEventListener('change',()=>this.recolor());
    this.showEdges.addEventListener('change',()=>this.recolor());
    this.host.querySelector('.fit-all').addEventListener('click',()=>{
      this.panes[0].fit(true);if(!this.sync.checked)this.panes[1].fit(false);
    });
    this.sync.addEventListener('change',()=>{if(this.sync.checked)this.panes[0].changed();});
  }
  colorLimits(mode) {
    if(mode==='skew')return[0,1];let minimum=Infinity,maximum=0;
    for(const pane of this.panes)if(pane.mesh){const range=pane.mesh.ranges[mode];minimum=Math.min(minimum,range[0]);maximum=Math.max(maximum,range[1]);}
    return mode==='neighbour'?[1,Math.max(1.01,maximum)]:[minimum,Math.max(minimum*1.01,maximum)];
  }
  recolor() {
    for(const pane of this.panes)pane.recolor();
    const mode=this.colorSelect.value;
    this.host.querySelector('.color-legend').textContent=mode==='region'?'Pale blue: inferred inflation · pale orange: core · grey: blade metal':`${mode==='area'?'Area [reference mm²]':mode==='neighbour'?'Maximum adjacent-cell area ratio':'Equiangular skewness'} · shared color scale ${this.colorLimits(mode).map(numbers).join(' to ')}${mode==='skew'?'':' (logarithmic)'}`;
  }
  load() {
    for(const pane of this.panes)loadPane(pane);
    const bounds=Object.values(DATA.cases[this.caseId].meshes).map(mesh=>mesh.bounds);
    const all=[Math.min(...bounds.map(b=>b[0])),Math.min(...bounds.map(b=>b[1])),Math.max(...bounds.map(b=>b[2])),Math.max(...bounds.map(b=>b[3]))];
    const first=this.panes[0];first.view={cx:(all[0]+all[2])/2,cy:(all[1]+all[3])/2,width:Math.max(all[2]-all[0],(all[3]-all[1])*first.innerW/first.innerH)*1.08};first.changed();
    if(!this.sync.checked)this.panes[1].fit(false);
  }
  getState() {
    return{geometry:this.caseId,colorMode:this.colorSelect.value,synchronized:this.sync.checked,showEdges:this.showEdges.checked,
      views:this.panes.map(p=>({...p.view,level:Number(p.level.value),selected:p.selected,worstIndex:p.worstIndex,cells:p.mesh?.cells}))};
  }
}
try {
  const explorers=Object.fromEntries(Object.keys(DATA.cases).map(caseId=>[caseId,new Explorer(caseId)]));
  panes=Object.values(explorers).flatMap(explorer=>explorer.panes);
  requestAnimationFrame(checkDisplayScale);
  requestAnimationFrame(()=>{for(const explorer of Object.values(explorers))explorer.load();byId('viewer-loading').hidden=true;window.meshReportReady=true;});
  window.meshReportViewer={explorers,panes,getState:()=>({cases:Object.fromEntries(Object.entries(explorers).map(([caseId,explorer])=>[caseId,explorer.getState()]))}),selectCell:(caseId,pane,i)=>explorers[caseId].panes[pane].inspect(i),focusWorst:(caseId,pane)=>explorers[caseId].panes[pane].worst()};
} catch(error) {
  byId('viewer-loading').textContent=`Interactive rendering could not start: ${error.message}. Open this standalone file in a browser with WebGL enabled.`;
  console.error(error);
}
