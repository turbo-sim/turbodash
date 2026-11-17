import * as THREE from 'mesh/three';

const DATA=JSON.parse(document.getElementById('study-data').textContent);
const byId=id=>document.getElementById(id), mode=byId('color-mode'), sync=byId('sync-cameras');
const unpack=(value,Type)=>new Type(Uint8Array.from(atob(value),c=>c.charCodeAt(0)).buffer);
const number=value=>value===null||value===undefined?'—':Number(value).toLocaleString(undefined,{maximumSignificantDigits:6});
const wallLabel=name=>name==='main_blade'?'Main blade':name==='splitter'?'Splitter':'Ambiguous';
const levels=DATA.levels.map(raw=>{
  const mesh={...raw};
  for(const[key,Type]of Object.entries({xy:Float64Array,offsets:Uint32Array,indices:Uint32Array,area:Float64Array,
    inflation:Uint8Array,family:Int16Array,layer:Uint16Array,skew:Float32Array,neighbour:Float32Array,tags:Uint32Array}))mesh[key]=unpack(raw[key],Type);
  return mesh;
});
const cellNodes=(mesh,i)=>mesh.indices.subarray(mesh.offsets[i],mesh.offsets[i+1]);
const svgNode=(name,attrs,text)=>{const n=document.createElementNS('http://www.w3.org/2000/svg',name);for(const[k,v]of Object.entries(attrs))n.setAttribute(k,v);if(text!==undefined)n.textContent=text;return n;};
function ticks(lo,hi){const base=10**Math.floor(Math.log10((hi-lo)/5)),step=[1,2,2.5,5,10].map(x=>x*base).find(x=>(hi-lo)/x<=6)||base*10;const out=[];for(let x=Math.ceil(lo/step)*step;x<=hi+step*1e-7;x+=step)out.push(Math.abs(x)<step*1e-8?0:x);return out;}
function tickText(x,span){return x.toFixed(Math.max(0,Math.min(12,1-Math.floor(Math.log10(span/5))))).replace(/(\.\d*?)0+$/,'$1').replace(/\.$/,'');}
function limits(){const key=mode.value;if(key==='skew')return[0,1];return[Math.min(...levels.map(m=>m.ranges[key][0])),Math.max(...levels.map(m=>m.ranges[key][1]))];}

class DrawingSurface{
  constructor(host){
    this.host=host;this.renderer=new THREE.WebGLRenderer({antialias:true,preserveDrawingBuffer:true});
    this.renderer.outputColorSpace=THREE.SRGBColorSpace;this.renderer.setClearColor('white');
    this.renderer.domElement.tabIndex=0;host.prepend(this.renderer.domElement);
    const gl=this.renderer.getContext(),v=gl.getParameter(gl.MAX_VIEWPORT_DIMS),r=gl.getParameter(gl.MAX_RENDERBUFFER_SIZE);
    this.limits=[Math.min(v[0],r),Math.min(v[1],r)];
    this.scene=new THREE.Scene();this.scene.background=new THREE.Color('white');
    this.camera=new THREE.OrthographicCamera(-1,1,1,-1,.001,100000);
    new ResizeObserver(()=>this.resize()).observe(host);
    window.addEventListener('resize',()=>this.resize());
  }
  buffer(){
    const ratio=Math.min(Number(devicePixelRatio)||1,this.limits[0]/this.w,this.limits[1]/this.h);
    if(this.oldW!==this.w||this.oldH!==this.h||this.oldRatio!==ratio){this.renderer.setDrawingBufferSize(this.w,this.h,ratio);this.oldW=this.w;this.oldH=this.h;this.oldRatio=ratio;}
  }
  resize(){this.w=Math.max(1,this.host.clientWidth);this.h=Math.max(1,this.host.clientHeight);this.buffer();this.render();}
}

let panes=[];
class MeshPane extends DrawingSurface{
  constructor(index){
    const section=byId(`mesh-${index}`),host=section.querySelector('.plot');super(host);
    this.section=section;this.mesh=levels[index];this.svg=host.querySelector('svg');this.info=section.querySelector('.cell-info');
    this.pad={l:64,r:18,t:20,b:49};this.selected=null;this.worstIndex=-1;
    this.renderer.domElement.setAttribute('aria-label',`${this.mesh.label} actual midspan mesh. Drag to pan, scroll to zoom, click a cell to inspect.`);
    this.renderer.domElement.title='Drag to pan · scroll to zoom about the pointer · click a cell · Home to fit';
    const m=this.mesh;this.origin=[(m.bounds[0]+m.bounds[2])/2,(m.bounds[1]+m.bounds[3])/2];
    const positions=[],edges=[],faceCells=[];
    for(let i=0;i<m.cells;i++){
      const nodes=cellNodes(m,i);
      for(let j=1;j<nodes.length-1;j++){for(const n of[nodes[0],nodes[j],nodes[j+1]])positions.push(m.xy[n*2]-this.origin[0],m.xy[n*2+1]-this.origin[1],0);faceCells.push(i);}
      for(let j=0;j<nodes.length;j++)for(const n of[nodes[j],nodes[(j+1)%nodes.length]])edges.push(m.xy[n*2]-this.origin[0],m.xy[n*2+1]-this.origin[1],.01);
    }
    this.faceCells=new Uint32Array(faceCells);
    const geometry=new THREE.BufferGeometry();geometry.setAttribute('position',new THREE.Float32BufferAttribute(positions,3));geometry.setAttribute('color',new THREE.BufferAttribute(new Float32Array(positions.length),3));
    this.surface=new THREE.Mesh(geometry,new THREE.MeshBasicMaterial({vertexColors:true,side:THREE.DoubleSide,depthTest:false}));this.surface.renderOrder=1;this.scene.add(this.surface);
    const edgeGeometry=new THREE.BufferGeometry();edgeGeometry.setAttribute('position',new THREE.Float32BufferAttribute(edges,3));
    this.edges=new THREE.LineSegments(edgeGeometry,new THREE.LineBasicMaterial({color:'#333333',transparent:true,opacity:.76,depthTest:false}));this.edges.renderOrder=2;this.scene.add(this.edges);
    for(const[name,points]of Object.entries(m.contours))if(points.length){
      const shape=new THREE.Shape();points.forEach((p,i)=>i?shape.lineTo(p[0]-this.origin[0],p[1]-this.origin[1]):shape.moveTo(p[0]-this.origin[0],p[1]-this.origin[1]));
      const metal=new THREE.Mesh(new THREE.ShapeGeometry(shape),new THREE.MeshBasicMaterial({color:name==='splitter'?'#b7aaa0':'#a6b0b8',side:THREE.DoubleSide,depthTest:false}));metal.renderOrder=3;this.scene.add(metal);
    }
    this.highlight=new THREE.Group();this.scene.add(this.highlight);
    const s=m.summary;
    section.querySelector('.mesh-meta').textContent=`${m.cells.toLocaleString()} cells · ${s.triangles} triangles · ${number(s.layers)} layers · growth ${number(s.actual_growth)} (max ${number(s.requested_growth)})`;
    section.querySelector('.fit-button').addEventListener('click',()=>this.fit(true));
    section.querySelector('.worst-button').addEventListener('click',()=>this.worst());
    section.querySelector('.wall-select').addEventListener('change',()=>{this.worstIndex=-1;});
    const canvas=this.renderer.domElement;
    canvas.addEventListener('wheel',event=>{event.preventDefault();const p=this.worldAt(event.clientX,event.clientY);if(!p)return;const scale=Math.exp(Math.max(-.8,Math.min(.8,event.deltaY*.0015))),width=Math.min(this.homeWidth*30,Math.max(this.homeWidth*1e-7,this.view.width*scale)),f=width/this.view.width;this.view={cx:p.x+(this.view.cx-p.x)*f,cy:p.y+(this.view.cy-p.y)*f,width};this.changed();},{passive:false});
    canvas.addEventListener('pointerdown',e=>{if(!this.worldAt(e.clientX,e.clientY))return;canvas.setPointerCapture(e.pointerId);this.drag={x:e.clientX,y:e.clientY,cx:this.view.cx,cy:this.view.cy,moved:0};});
    canvas.addEventListener('pointermove',e=>{if(!this.drag)return;const dx=e.clientX-this.drag.x,dy=e.clientY-this.drag.y;this.drag.moved=Math.max(this.drag.moved,Math.hypot(dx,dy));this.view.cx=this.drag.cx-dx*this.view.width/this.innerW;this.view.cy=this.drag.cy+dy*this.view.width/this.innerW;this.changed();});
    canvas.addEventListener('pointerup',e=>{if(!this.drag)return;if(this.drag.moved<4)this.pick(e.clientX,e.clientY);this.drag=null;});
    canvas.addEventListener('keydown',e=>{if(e.key==='Home'||e.key==='0'){this.fit(true);e.preventDefault();}if(e.key==='+'||e.key==='='){this.view.width*=.7;this.changed();e.preventDefault();}if(e.key==='-'){this.view.width/=.7;this.changed();e.preventDefault();}});
    this.resize();this.fit(false);this.recolor();
  }
  resize(){this.w=Math.max(1,this.host.clientWidth);this.h=Math.max(1,this.host.clientHeight);this.buffer();if(!this.pad)return;this.innerW=Math.max(1,this.w-this.pad.l-this.pad.r);this.innerH=Math.max(1,this.h-this.pad.t-this.pad.b);this.svg.setAttribute('viewBox',`0 0 ${this.w} ${this.h}`);this.render();}
  fit(propagate=false){const b=this.mesh.bounds;this.homeWidth=Math.max(b[2]-b[0],(b[3]-b[1])*this.innerW/this.innerH)*1.09;this.view={cx:(b[0]+b[2])/2,cy:(b[1]+b[3])/2,width:this.homeWidth};propagate?this.changed():this.render();}
  changed(){this.render();if(sync.checked)for(const p of panes)if(p!==this){p.view={...this.view};p.render();}}
  render(){
    if(!this.view||!this.innerW)return;this.buffer();const height=this.view.width*this.innerH/this.innerW;
    Object.assign(this.camera,{left:-this.view.width/2,right:this.view.width/2,top:height/2,bottom:-height/2});
    this.camera.position.set(this.view.cx-this.origin[0],this.view.cy-this.origin[1],10);this.camera.updateProjectionMatrix();
    this.renderer.setScissorTest(false);this.renderer.setViewport(0,0,this.w,this.h);this.renderer.clear();
    this.renderer.setScissorTest(true);this.renderer.setScissor(this.pad.l,this.pad.b,this.innerW,this.innerH);this.renderer.setViewport(this.pad.l,this.pad.b,this.innerW,this.innerH);this.renderer.render(this.scene,this.camera);this.renderer.setScissorTest(false);this.axes(height);
  }
  axes(height){
    this.svg.replaceChildren();const p=this.pad,x0=this.view.cx-this.view.width/2,x1=this.view.cx+this.view.width/2,y0=this.view.cy-height/2,y1=this.view.cy+height/2;
    const text=(x,y,value,a={})=>this.svg.append(svgNode('text',{x,y,fill:'#111','font-size':11,'font-family':'Segoe UI, Arial, sans-serif',...a},value));
    const line=(x1,y1,x2,y2)=>this.svg.append(svgNode('line',{x1,y1,x2,y2,stroke:'#111','stroke-width':1}));
    this.svg.append(svgNode('rect',{x:p.l,y:p.t,width:this.innerW,height:this.innerH,fill:'none',stroke:'#111','stroke-width':1.2}));
    for(const tick of ticks(x0,x1)){const x=p.l+(tick-x0)/this.view.width*this.innerW;line(x,p.t,x,p.t+6);line(x,p.t+this.innerH,x,p.t+this.innerH-6);text(x,p.t+this.innerH+18,tickText(tick,this.view.width),{'text-anchor':'middle'});}
    for(const tick of ticks(y0,y1)){const y=p.t+(y1-tick)/height*this.innerH;line(p.l,y,p.l+6,y);line(p.l+this.innerW,y,p.l+this.innerW-6,y);text(p.l-8,y+4,tickText(tick,height),{'text-anchor':'end'});}
    text(p.l+this.innerW/2,this.h-5,'m′ [dimensionless]',{'font-size':13,'text-anchor':'middle'});text(15,p.t+this.innerH/2,'θ [rad]',{'font-size':13,'text-anchor':'middle',transform:`rotate(-90 15 ${p.t+this.innerH/2})`});
  }
  worldAt(clientX,clientY){const r=this.renderer.domElement.getBoundingClientRect(),x=(clientX-r.left)*this.w/r.width-this.pad.l,y=(clientY-r.top)*this.h/r.height-this.pad.t;if(x<0||x>this.innerW||y<0||y>this.innerH)return null;return{x:this.view.cx+(x/this.innerW-.5)*this.view.width,y:this.view.cy+(.5-y/this.innerH)*this.view.width*this.innerH/this.innerW,px:x,py:y};}
  recolor(){
    const m=this.mesh,colors=this.surface.geometry.attributes.color,c=new THREE.Color(),range=mode.value==='region'?null:limits();let out=0;
    for(const i of this.faceCells){
      if(mode.value==='region')c.set(m.inflation[i]?(m.family[i]===1?'#b9ded1':m.family[i]===0?'#bddcf0':'#d6c9e9'):'#ffebcb');
      else{const value=mode.value==='area'?m.area[i]:mode.value==='neighbour'?m.neighbour[i]:m.skew[i],f=mode.value==='skew'?value:Math.log(Math.max(value,range[0])/range[0])/Math.log(Math.max(range[1]/range[0],1.0001));c.setHSL(.61*(1-Math.max(0,Math.min(1,f))),.78,.53);}
      for(let j=0;j<3;j++){colors.array[out++]=c.r;colors.array[out++]=c.g;colors.array[out++]=c.b;}
    }colors.needsUpdate=true;this.edges.visible=byId('show-edges').checked;this.render();
  }
  pick(x,y){const p=this.worldAt(x,y);if(!p)return;const ray=new THREE.Raycaster();ray.setFromCamera(new THREE.Vector2(p.px/this.innerW*2-1,1-p.py/this.innerH*2),this.camera);const hit=ray.intersectObject(this.surface)[0];if(hit)this.inspect(this.faceCells[hit.faceIndex]);}
  clearHighlight(){for(const o of[...this.highlight.children]){this.highlight.remove(o);o.geometry.dispose();o.material.dispose();}}
  markCell(i,color){const m=this.mesh,nodes=cellNodes(m,i),positions=[];for(let j=1;j<nodes.length-1;j++)for(const n of[nodes[0],nodes[j],nodes[j+1]])positions.push(m.xy[n*2]-this.origin[0],m.xy[n*2+1]-this.origin[1],.05);const g=new THREE.BufferGeometry();g.setAttribute('position',new THREE.Float32BufferAttribute(positions,3));const o=new THREE.Mesh(g,new THREE.MeshBasicMaterial({color,side:THREE.DoubleSide,depthTest:false}));o.renderOrder=5;this.highlight.add(o);}
  inspect(i){this.selected=i;this.clearHighlight();this.markCell(i,'#df6a22');const m=this.mesh,name=m.inflation[i]?`${wallLabel(m.wall_names[m.family[i]])} inflation · layer ${m.layer[i]}`:'Core';this.info.innerHTML=`<b>Cell ${i} · Gmsh element ${m.tags[i]}</b><dl><dt>Region</dt><dd>${name}</dd><dt>Area [reference mm²]</dt><dd>${number(m.area[i])}</dd><dt>Neighbour area ratio</dt><dd>${number(m.neighbour[i])}</dd><dt>Equiangular skewness</dt><dd>${number(m.skew[i])}</dd></dl>`;this.render();}
  worst(){const selected=this.section.querySelector('.wall-select').value,pairs=this.mesh.pairs.filter(p=>selected==='all'||p.wall===selected);if(!pairs.length){this.info.textContent='No reconstructed inflation/core interface for this wall.';return;}this.worstIndex=(this.worstIndex+1)%pairs.length;const pair=pairs[this.worstIndex],m=this.mesh;this.clearHighlight();this.markCell(pair.inflation,'#006fa4');this.markCell(pair.core,'#e56824');const nodes=[...cellNodes(m,pair.inflation),...cellNodes(m,pair.core)],xs=nodes.map(i=>m.xy[i*2]),ys=nodes.map(i=>m.xy[i*2+1]);this.view={cx:(Math.max(...xs)+Math.min(...xs))/2,cy:(Math.max(...ys)+Math.min(...ys))/2,width:Math.max(Math.max(...xs)-Math.min(...xs),(Math.max(...ys)-Math.min(...ys))*this.innerW/this.innerH)*7};this.info.innerHTML=`<b>${wallLabel(pair.wall)} interface ${this.worstIndex+1} / ${pairs.length}</b><dl><dt>Symmetric area ratio</dt><dd>${number(pair.ratio)}</dd><dt>Last inflation / first core</dt><dd>Cells ${pair.inflation} / ${pair.core}</dd><dt>Areas [reference mm²]</dt><dd>${number(m.area[pair.inflation])} / ${number(m.area[pair.core])}</dd><dt>Direction into core</dt><dd>${pair.core_over_last>=1?'Expansion':'Contraction'}</dd></dl>`;this.changed();}
}

class GeometryView extends DrawingSurface{
  constructor(){
    super(byId('geometry-plot'));this.target=new THREE.Vector3();this.azimuth=.8;this.elevation=.45;
    this.scene.add(new THREE.AmbientLight(0xffffff,2.4));const sun=new THREE.DirectionalLight(0xffffff,2);sun.position.set(1,-2,3);this.scene.add(sun);
    this.objects=[];
    for(const s of DATA.surfaces){const geometry=new THREE.BufferGeometry();geometry.setAttribute('position',new THREE.BufferAttribute(unpack(s.xyz,Float32Array),3));geometry.setIndex(new THREE.BufferAttribute(unpack(s.triangles,Uint32Array),1));geometry.computeVertexNormals();const color=s.name.includes('splitter')?'#ce8050':s.name.includes('main')?'#507c96':'#c6ccd0',mesh=new THREE.Mesh(geometry,new THREE.MeshStandardMaterial({color,side:THREE.DoubleSide,roughness:.65,metalness:.1}));mesh.name=s.name;this.objects.push(mesh);this.scene.add(mesh);}
    for(const[name,points]of Object.entries(DATA.geometry.midspan_lines||{})){const g=new THREE.BufferGeometry().setFromPoints(points.map(p=>new THREE.Vector3(...p)));const line=new THREE.Line(g,new THREE.LineBasicMaterial({color:name.includes('splitter')?'#aa3e0c':'#052f44',depthTest:false}));line.renderOrder=5;this.scene.add(line);}
    const box=new THREE.Box3();for(const object of this.objects)box.expandByObject(object);this.center=box.getCenter(new THREE.Vector3());this.extent=Math.max(...box.getSize(new THREE.Vector3()).toArray(),1);
    const canvas=this.renderer.domElement;canvas.setAttribute('aria-label','Actual sampled main-blade and splitter 3D geometry. Drag to orbit, right-drag to pan, scroll to zoom.');
    canvas.addEventListener('contextmenu',e=>e.preventDefault());
    canvas.addEventListener('wheel',e=>{e.preventDefault();this.scale=Math.max(this.extent*.005,Math.min(this.extent*50,this.scale*Math.exp(Math.max(-.7,Math.min(.7,e.deltaY*.001)))));this.render();},{passive:false});
    canvas.addEventListener('pointerdown',e=>{canvas.setPointerCapture(e.pointerId);this.drag={x:e.clientX,y:e.clientY,a:this.azimuth,e:this.elevation,target:this.target.clone(),pan:e.button===2||e.shiftKey};});
    canvas.addEventListener('pointermove',e=>{if(!this.drag)return;const dx=e.clientX-this.drag.x,dy=e.clientY-this.drag.y;if(this.drag.pan){const right=new THREE.Vector3().setFromMatrixColumn(this.camera.matrixWorld,0),up=new THREE.Vector3().setFromMatrixColumn(this.camera.matrixWorld,1);this.target.copy(this.drag.target).addScaledVector(right,-dx*this.scale/this.w).addScaledVector(up,dy*this.scale/this.w);}else{this.azimuth=this.drag.a-dx*.008;this.elevation=Math.max(-1.5,Math.min(1.5,this.drag.e+dy*.008));}this.render();});
    canvas.addEventListener('pointerup',()=>{this.drag=null;});canvas.addEventListener('keydown',e=>{if(e.key==='Home'){this.fit();e.preventDefault();}});
    byId('geometry-fit').addEventListener('click',()=>this.fit());this.resize();this.fit();
  }
  fit(){this.target.copy(this.center);this.scale=this.extent*1.4*Math.max(1,this.w/this.h);this.azimuth=.8;this.elevation=.45;this.render();}
  render(){if(!this.target||!this.scale)return;this.buffer();const height=this.scale*this.h/this.w;Object.assign(this.camera,{left:-this.scale/2,right:this.scale/2,top:height/2,bottom:-height/2});const distance=this.extent*5;this.camera.position.set(this.target.x+distance*Math.cos(this.elevation)*Math.cos(this.azimuth),this.target.y+distance*Math.cos(this.elevation)*Math.sin(this.azimuth),this.target.z+distance*Math.sin(this.elevation));this.camera.up.set(0,0,1);this.camera.lookAt(this.target);this.camera.updateProjectionMatrix();this.renderer.setViewport(0,0,this.w,this.h);this.renderer.render(this.scene,this.camera);}
}

try{
  const geometry=new GeometryView();panes=levels.map((_,i)=>new MeshPane(i));
  const legend=()=>{byId('color-legend').textContent=mode.value==='region'?'Blue: main-blade inflation · green: splitter inflation · pale orange: core · grey/brown: blade metal':`${mode.value==='area'?'Area [reference mm²]':mode.value==='neighbour'?'Maximum adjacent-cell area ratio':'Equiangular skewness'} · shared scale ${limits().map(number).join(' to ')}${mode.value==='skew'?'':' (logarithmic)'}`;};
  mode.addEventListener('change',()=>{panes.forEach(p=>p.recolor());legend();});byId('show-edges').addEventListener('change',()=>panes.forEach(p=>p.recolor()));byId('fit-all').addEventListener('click',()=>{panes[0].fit(true);if(!sync.checked)panes.slice(1).forEach(p=>p.fit(false));});sync.addEventListener('change',()=>{if(sync.checked)panes[0].changed();});
  byId('transition-view').addEventListener('click',()=>{
    const contour=panes[0].mesh.contours.main_blade;if(!contour?.length)return;
    const xs=contour.map(p=>p[0]),lo=Math.min(...xs),extent=Math.max(...xs)-lo,cx=lo+.45*extent;
    const nearby=contour.filter(p=>Math.abs(p[0]-cx)<.025*extent);
    const closest=nearby.length?nearby:[...contour].sort((a,b)=>Math.abs(a[0]-cx)-Math.abs(b[0]-cx)).slice(0,8);
    const cy=closest.reduce((sum,p)=>sum+p[1],0)/closest.length,view={cx,cy,width:.30*extent};
    for(const pane of panes){pane.clearHighlight();pane.selected=null;pane.worstIndex=-1;pane.info.textContent='Click a cell to inspect it.';pane.view={...view};pane.render();}
  });
  let previous=devicePixelRatio;function checkScale(){if(previous!==devicePixelRatio){previous=devicePixelRatio;for(const p of[geometry,...panes])p.resize();}requestAnimationFrame(checkScale);}requestAnimationFrame(checkScale);
  legend();byId('viewer-status').hidden=true;window.splitterReport={panes,geometry,levels,getState:()=>panes.map(p=>({...p.view,selected:p.selected,worstIndex:p.worstIndex}))};window.splitterReportReady=true;
}catch(error){byId('viewer-status').textContent=`Rendering could not start: ${error.message}. Open this file in a WebGL-enabled browser.`;console.error(error);}
