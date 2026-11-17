import * as THREE from 'mesh/three';

performance.mark('mesh-metadata-start');
const DATA=JSON.parse(document.getElementById('study-data').textContent);
const byId=id=>document.getElementById(id),methods=DATA.methods;
function unpack(text,Type){
 const source=Uint8Array.from(atob(text),c=>c.charCodeAt(0)),size=Type.BYTES_PER_ELEMENT;
 if(DATA.array_encoding!=='byte-shuffle'||size===1)return new Type(source.buffer);
 const count=source.length/size,out=new Uint8Array(source.length);
 for(let b=0;b<size;b++)for(let i=0;i<count;i++)out[i*size+b]=source[b*count+i];
 return new Type(out.buffer);
}
async function loadMethod(m){
 if(m.xy)return m;
 if(typeof DecompressionStream==='undefined')throw new Error('Use a current browser with gzip DecompressionStream support.');
 const source=byId(m.blob_id);if(!source)throw new Error('Missing embedded mesh '+m.name);
 const bytes=Uint8Array.from(atob(source.textContent.trim()),c=>c.charCodeAt(0));
 const stream=new Blob([bytes]).stream().pipeThrough(new DecompressionStream('gzip'));
 const raw=JSON.parse(await new Response(stream).text());
 Object.assign(m,{indices:unpack(raw.indices,Uint32Array),offsets:unpack(raw.offsets,Uint32Array),inflation:unpack(raw.inflation,Uint8Array),xy:unpack(raw.xy,Float64Array),physical:unpack(raw.physical_skew,Float32Array),areas:unpack(raw.areas,Float32Array),chart:unpack(raw.chart_skew,Float32Array),fields:Object.fromEntries(Object.entries(raw.fields||{}).map(([k,v])=>[k,unpack(v,Float32Array)]))});
 source.remove();performance.mark('mesh-decoded-'+m.name);return m;
}
performance.mark('mesh-metadata-ready');
const number=x=>typeof x==='number'?(x!==0&&Math.abs(x)<1e-4?x.toExponential(3):x.toLocaleString(undefined,{maximumSignificantDigits:6})):x===null||x===undefined?'—':String(x);
const escape=x=>String(x).replace(/[&<>"']/g,c=>({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}[c]));
const cellNodes=(m,i)=>m.indices.subarray(m.offsets[i],m.offsets[i+1]);
const localStation=m=>m.fixed_station?0:station;
let station=0,panes=[];
const svg=(name,attrs,value)=>{const n=document.createElementNS('http://www.w3.org/2000/svg',name);for(const[k,v]of Object.entries(attrs))n.setAttribute(k,v);if(value!==undefined)n.textContent=value;return n;};
function ticks(lo,hi){const base=10**Math.floor(Math.log10((hi-lo)/5)),step=[1,2,2.5,5,10].map(x=>x*base).find(x=>(hi-lo)/x<=6)||base*10;const out=[];for(let x=Math.ceil(lo/step)*step;x<=hi+step*1e-7;x+=step)out.push(Math.abs(x)<step*1e-8?0:x);return out;}
function tickText(x,span){return x.toFixed(Math.max(0,Math.min(12,1-Math.floor(Math.log10(span/5))))).replace(/(\.\d*?)0+$/,'$1').replace(/\.$/,'');}
function fieldSpec(key=byId('colour').value){return DATA.field_specs[key]||{label:key==='chart'?'Chart equiangular skewness':'Physical section-face skewness',min:0,max:1,bad_high:true,log:false};}
function colourLevel(value,spec){const lo=spec.min??0,hi=spec.max??1;let normalized=spec.log?(Math.log(Math.max(value,lo))/Math.LN10-Math.log(lo)/Math.LN10)/(Math.log(hi)/Math.LN10-Math.log(lo)/Math.LN10):(value-lo)/(hi-lo);if(spec.bad_high===false)normalized=1-normalized;return Math.max(0,Math.min(1,normalized));}
function colourLegend(){const key=byId('colour').value,spec=fieldSpec(key);if(key==='regions'){byId('colour-legend').textContent='Reference inflation topology is blue; the core is cream. The complete wall collar is prescribed identically for every method. Drag to pan, scroll to zoom, click a cell.';for(const pane of panes)pane.section.querySelector('.worst').textContent='Worst cell';return;}byId('colour-legend').textContent=key==='plain'?'Original cell polygons with uniform fill. The plotted coordinates are m′–θ. Drag to pan, scroll to zoom, click a cell.':`${spec.label}: ${spec.quality===false?'blue is lower, red is higher':'blue is better, red is worse'} · shared ${spec.log?'logarithmic':'linear'} scale ${number(spec.min)}–${number(spec.max)}${spec.unit?' '+spec.unit:''}. ${spec.description||'The plotted coordinates are m′–θ; physical quality is measured in XYZ.'}`;for(const pane of panes)pane.section.querySelector('.worst').textContent=spec.quality===false?'Peak field':'Worst cell';}

const globalBounds=[Infinity,Infinity,-Infinity,-Infinity];
for(const m of methods)if(m.has_mesh){globalBounds[0]=Math.min(globalBounds[0],m.bounds[0]);globalBounds[1]=Math.min(globalBounds[1],m.bounds[1]);globalBounds[2]=Math.max(globalBounds[2],m.bounds[2]);globalBounds[3]=Math.max(globalBounds[3],m.bounds[3]);}
const stationBounds=DATA.stations.map((_,i)=>{const boxes=methods.filter(m=>m.has_mesh).map(m=>m.station_bounds[m.fixed_station?0:i]);return[Math.min(...boxes.map(b=>b[0])),Math.min(...boxes.map(b=>b[1])),Math.max(...boxes.map(b=>b[2])),Math.max(...boxes.map(b=>b[3]))];});

class Pane{
  constructor(method,index){
    this.index=index;this.method=method;this.section=byId('pane-'+index);this.host=this.section.querySelector('.plot');this.host.querySelector('.mesh-loading')?.remove();this.svg=this.host.querySelector('svg');this.info=this.section.querySelector('.cell-info');this.pad={l:65,r:19,t:20,b:48};
    this.origin=[(globalBounds[0]+globalBounds[2])/2,(globalBounds[1]+globalBounds[3])/2];this.selected=null;
    this.renderer=new THREE.WebGLRenderer({antialias:true,preserveDrawingBuffer:true});this.renderer.outputColorSpace=THREE.SRGBColorSpace;this.renderer.setClearColor('#ffffff');
    const canvas=this.renderer.domElement;canvas.tabIndex=0;canvas.setAttribute('aria-label',method.label+' actual mesh. Drag to pan, scroll to zoom, click to inspect a cell.');this.host.prepend(canvas);
    const gl=this.renderer.getContext(),v=gl.getParameter(gl.MAX_VIEWPORT_DIMS),r=gl.getParameter(gl.MAX_RENDERBUFFER_SIZE);this.maxSize=[Math.min(v[0],r),Math.min(v[1],r)];
    this.scene=new THREE.Scene();this.camera=new THREE.OrthographicCamera(-1,1,1,-1,.01,1000);this.camera.position.z=10;
    const triangles=[],edges=[],owners=[];
    for(let i=0;i<this.method.ncell;i++){const nodes=cellNodes(this.method,i);for(let j=1;j<nodes.length-1;j++){triangles.push(nodes[0],nodes[j],nodes[j+1]);owners.push(i);}for(let j=0;j<nodes.length;j++)edges.push(nodes[j],nodes[(j+1)%nodes.length]);}
    this.triangleNodes=new Uint32Array(triangles);this.edgeNodes=new Uint32Array(edges);this.faceCells=new Uint32Array(owners);
    const geometry=new THREE.BufferGeometry();geometry.setAttribute('position',new THREE.BufferAttribute(new Float32Array(triangles.length*3),3));geometry.setAttribute('color',new THREE.BufferAttribute(new Float32Array(triangles.length*3),3));
    this.surface=new THREE.Mesh(geometry,new THREE.MeshBasicMaterial({vertexColors:true,side:THREE.DoubleSide,depthTest:false}));this.surface.renderOrder=1;this.scene.add(this.surface);
    const e=new THREE.BufferGeometry();e.setAttribute('position',new THREE.BufferAttribute(new Float32Array(edges.length*3),3));
    this.edges=new THREE.LineSegments(e,new THREE.LineBasicMaterial({color:'#24333b',transparent:true,opacity:.66,depthTest:false}));this.edges.renderOrder=2;this.scene.add(this.edges);
    this.metals=new THREE.Group();this.scene.add(this.metals);this.highlight=new THREE.Group();this.scene.add(this.highlight);
    this.section.querySelector('.fit').addEventListener('click',()=>this.fit(true));this.section.querySelector('.worst').addEventListener('click',()=>this.worst());
    this.section.querySelector('.transition')?.addEventListener('click',()=>{byId('colour').value='regions';colourLegend();panes.forEach(p=>p.recolor());this.transition();});
    canvas.addEventListener('wheel',e=>{e.preventDefault();const p=this.worldAt(e.clientX,e.clientY);if(!p)return;const old=this.view.width,width=Math.max(this.homeWidth*1e-7,Math.min(this.homeWidth*30,old*Math.exp(Math.max(-.7,Math.min(.7,e.deltaY*.0015)))));this.view={cx:p.x+(this.view.cx-p.x)*width/old,cy:p.y+(this.view.cy-p.y)*width/old,width};this.changed();},{passive:false});
    canvas.addEventListener('pointerdown',e=>{if(!this.worldAt(e.clientX,e.clientY))return;canvas.setPointerCapture(e.pointerId);this.drag={x:e.clientX,y:e.clientY,cx:this.view.cx,cy:this.view.cy,moved:0};});
    canvas.addEventListener('pointermove',e=>{if(!this.drag)return;const dx=e.clientX-this.drag.x,dy=e.clientY-this.drag.y;this.drag.moved=Math.max(this.drag.moved,Math.hypot(dx,dy));this.view.cx=this.drag.cx-dx*this.view.width/this.innerW;this.view.cy=this.drag.cy+dy*this.view.width/this.innerW;this.changed();});
    canvas.addEventListener('pointerup',e=>{if(!this.drag)return;if(this.drag.moved<4)this.pick(e.clientX,e.clientY);this.drag=null;});
    canvas.addEventListener('keydown',e=>{if(e.key==='Home'||e.key==='0'){this.fit(true);e.preventDefault();}if(['+','=','-'].includes(e.key)){this.view.width*=e.key==='-'?1/.7:.7;this.changed();e.preventDefault();}});
    new ResizeObserver(()=>this.resize()).observe(this.host);this.resize();this.updateStation();this.fit(false);
  }
  xy(node){const p=(localStation(this.method)*this.method.nnode+node)*2;return[this.method.xy[p],this.method.xy[p+1]];}
  scalar(i){const key=byId('colour').value,values=key==='chart'?this.method.chart:(key==='physical'||key==='regions')?this.method.physical:this.method.fields[key];return key==='plain'||!values?null:values[localStation(this.method)*this.method.ncell+i];}
  buffer(){const ratio=Math.min(Number(devicePixelRatio)||1,this.maxSize[0]/this.w,this.maxSize[1]/this.h);if(this.oldW!==this.w||this.oldH!==this.h||this.oldRatio!==ratio){this.renderer.setDrawingBufferSize(this.w,this.h,ratio);this.oldW=this.w;this.oldH=this.h;this.oldRatio=ratio;}}
  resize(){this.w=Math.max(1,this.host.clientWidth);this.h=Math.max(1,this.host.clientHeight);this.innerW=Math.max(1,this.w-this.pad.l-this.pad.r);this.innerH=Math.max(1,this.h-this.pad.t-this.pad.b);this.svg.setAttribute('viewBox',`0 0 ${this.w} ${this.h}`);this.buffer();this.render();}
  disposeGroup(group){for(const item of[...group.children]){group.remove(item);item.geometry.dispose();item.material.dispose();}}
  updateStation(){
    for(const [object,nodes]of[[this.surface,this.triangleNodes],[this.edges,this.edgeNodes]]){const a=object.geometry.attributes.position.array;let out=0;for(const n of nodes){const p=this.xy(n);a[out++]=p[0]-this.origin[0];a[out++]=p[1]-this.origin[1];a[out++]=0;}object.geometry.attributes.position.needsUpdate=true;object.geometry.computeBoundingSphere();}
    this.disposeGroup(this.metals);for(const[name,nodes]of Object.entries(this.method.wall_loops)){const shape=new THREE.Shape();nodes.forEach((n,i)=>{const p=this.xy(n);i?shape.lineTo(p[0]-this.origin[0],p[1]-this.origin[1]):shape.moveTo(p[0]-this.origin[0],p[1]-this.origin[1]);});const metal=new THREE.Mesh(new THREE.ShapeGeometry(shape),new THREE.MeshBasicMaterial({color:name==='splitter'?'#b3aaa2':'#a4afb7',side:THREE.DoubleSide,depthTest:false}));metal.renderOrder=3;this.metals.add(metal);}
    this.selected=null;this.disposeGroup(this.highlight);this.info.textContent='Click a cell to inspect its identity and quality.';
    const row=this.method.section_rows[localStation(this.method)];this.section.querySelector('.meta').textContent=`${this.method.fixed_station?'Fixed midspan reference | ':''}${this.method.family||'mesh'} | ${this.method.ncell.toLocaleString()} cells | This section: physical 2D max ${number(row.physical_max)} · p95 ${number(row.physical_p95)} · ${row.physical_above_09} cells above 0.9 · chart max ${number(row.chart_max)}`;this.recolor();
  }
  fit(propagate=false){const b=stationBounds[station];this.homeWidth=Math.max(b[2]-b[0],(b[3]-b[1])*this.innerW/this.innerH)*1.08;this.view={cx:(b[0]+b[2])/2,cy:(b[1]+b[3])/2,width:this.homeWidth};propagate?this.changed():this.render();}
  changed(){this.render();if(byId('sync').checked)for(const p of panes)if(p!==this){p.view={...this.view};p.render();}}
  render(){if(!this.view)return;this.buffer();const height=this.view.width*this.innerH/this.innerW;Object.assign(this.camera,{left:-this.view.width/2,right:this.view.width/2,top:height/2,bottom:-height/2});this.camera.position.set(this.view.cx-this.origin[0],this.view.cy-this.origin[1],10);this.camera.updateProjectionMatrix();this.renderer.setScissorTest(false);this.renderer.setViewport(0,0,this.w,this.h);this.renderer.clear();this.renderer.setScissorTest(true);this.renderer.setScissor(this.pad.l,this.pad.b,this.innerW,this.innerH);this.renderer.setViewport(this.pad.l,this.pad.b,this.innerW,this.innerH);this.renderer.render(this.scene,this.camera);this.renderer.setScissorTest(false);this.axes(height);}
  axes(height){this.svg.replaceChildren();const p=this.pad,x0=this.view.cx-this.view.width/2,x1=this.view.cx+this.view.width/2,y0=this.view.cy-height/2,y1=this.view.cy+height/2;const line=(a,b,c,d)=>this.svg.append(svg('line',{x1:a,y1:b,x2:c,y2:d,stroke:'#111','stroke-width':1})),text=(x,y,value,a={})=>this.svg.append(svg('text',{x,y,fill:'#111','font-family':'Segoe UI,Arial,sans-serif','font-size':11,...a},value));this.svg.append(svg('rect',{x:p.l,y:p.t,width:this.innerW,height:this.innerH,fill:'none',stroke:'#111','stroke-width':1.1}));for(const t of ticks(x0,x1)){const x=p.l+(t-x0)/this.view.width*this.innerW;line(x,p.t,x,p.t+6);line(x,p.t+this.innerH,x,p.t+this.innerH-6);text(x,p.t+this.innerH+18,tickText(t,this.view.width),{'text-anchor':'middle'});}for(const t of ticks(y0,y1)){const y=p.t+(y1-t)/height*this.innerH;line(p.l,y,p.l+6,y);line(p.l+this.innerW,y,p.l+this.innerW-6,y);text(p.l-8,y+4,tickText(t,height),{'text-anchor':'end'});}text(p.l+this.innerW/2,this.h-6,'m′ [dimensionless]',{'font-size':13,'text-anchor':'middle'});text(16,p.t+this.innerH/2,'θ [rad]',{'font-size':13,'text-anchor':'middle',transform:`rotate(-90 16 ${p.t+this.innerH/2})`});}
  recolor(){let out=0;const c=new THREE.Color(),a=this.surface.geometry.attributes.color.array,spec=fieldSpec();for(const i of this.faceCells){if(byId('colour').value==='regions')c.set(this.method.inflation[i]?'#c4e3f3':'#ffebcb');else if(byId('colour').value==='plain')c.set('#ffebcb');else if(this.scalar(i)===null)c.set('#e2eaf0');else c.setHSL(.61*(1-colourLevel(this.scalar(i),spec)),.78,.58);for(let j=0;j<3;j++){a[out++]=c.r;a[out++]=c.g;a[out++]=c.b;}}this.surface.geometry.attributes.color.needsUpdate=true;this.edges.visible=byId('edges').checked;this.render();}
  worldAt(x,y){if(!this.view)return null;const r=this.renderer.domElement.getBoundingClientRect(),px=(x-r.left)*this.w/r.width-this.pad.l,py=(y-r.top)*this.h/r.height-this.pad.t;if(px<0||px>this.innerW||py<0||py>this.innerH)return null;return{x:this.view.cx+(px/this.innerW-.5)*this.view.width,y:this.view.cy+(.5-py/this.innerH)*this.view.width*this.innerH/this.innerW,px,py};}
  inspect(i){this.selected=i;this.disposeGroup(this.highlight);const positions=[],nodes=cellNodes(this.method,i);for(let j=1;j<nodes.length-1;j++)for(const n of[nodes[0],nodes[j],nodes[j+1]]){const p=this.xy(n);positions.push(p[0]-this.origin[0],p[1]-this.origin[1],0);}const g=new THREE.BufferGeometry();g.setAttribute('position',new THREE.Float32BufferAttribute(positions,3));const o=new THREE.Mesh(g,new THREE.MeshBasicMaterial({color:'#f7862b',side:THREE.DoubleSide,depthTest:false}));o.renderOrder=6;this.highlight.add(o);const extra=Object.entries(this.method.fields).map(([key,values])=>`<span>${escape(DATA.field_specs[key]?.label||key)}: ${number(values[localStation(this.method)*this.method.ncell+i])}</span>`).join(' · ');this.info.innerHTML=`<b>This mesh cell ${i}</b> · physical section-face skewness ${number(this.method.physical[localStation(this.method)*this.method.ncell+i])} · chart skewness ${number(this.method.chart[localStation(this.method)*this.method.ncell+i])}${extra?' · '+extra:''}`;this.render();}
  pick(x,y){const p=this.worldAt(x,y);if(!p)return;const ray=new THREE.Raycaster();ray.setFromCamera(new THREE.Vector2(p.px/this.innerW*2-1,1-p.py/this.innerH*2),this.camera);const hit=ray.intersectObject(this.surface)[0];if(hit)this.inspect(this.faceCells[hit.faceIndex]);}
  closestCell(point){let best=Infinity,index=0;for(let i=0;i<this.method.ncell;i++){const ns=cellNodes(this.method,i);let x=0,y=0;for(const n of ns){const q=this.xy(n);x+=q[0]/ns.length;y+=q[1]/ns.length;}const d=(x-point[0])**2+(y-point[1])**2;if(d<best){best=d;index=i;}}return index;}
  focus(i,propagate=true){const points=[...cellNodes(this.method,i)].map(n=>this.xy(n)),xs=points.map(p=>p[0]),ys=points.map(p=>p[1]),lo=[Math.min(...xs),Math.min(...ys)],hi=[Math.max(...xs),Math.max(...ys)];this.view={cx:(lo[0]+hi[0])/2,cy:(lo[1]+hi[1])/2,width:Math.max(hi[0]-lo[0],(hi[1]-lo[1])*this.innerW/this.innerH)*7};this.inspect(i);propagate?this.changed():this.render();}
  transition(){let best=-Infinity,pair=null;for(const ids of this.method.interface_pairs||[]){const offset=localStation(this.method)*this.method.ncell,a=this.method.areas[offset+ids[0]],b=this.method.areas[offset+ids[1]],ratio=Math.max(a/b,b/a);if(ratio>best){best=ratio;pair=ids;}}if(!pair){this.info.textContent='No saved layer/core interface is available.';return;}this.lastInterface={pair,ratio:best,station:localStation(this.method)};this.focusCells(pair,this.method.inflation[pair[0]]?pair[1]:pair[0]);}
  focusCells(indices,selected){if(!Array.isArray(indices)||indices.length!==2||indices.some(i=>!Number.isInteger(i)||i<0||i>=this.method.ncell))throw new Error('Missing layer/core interface metadata');const points=indices.flatMap(i=>[...cellNodes(this.method,i)].map(n=>this.xy(n))),xs=points.map(p=>p[0]),ys=points.map(p=>p[1]),lo=[Math.min(...xs),Math.min(...ys)],hi=[Math.max(...xs),Math.max(...ys)];this.view={cx:(lo[0]+hi[0])/2,cy:(lo[1]+hi[1])/2,width:Math.max(hi[0]-lo[0],(hi[1]-lo[1])*this.innerW/this.innerH)*7};this.inspect(selected);this.changed();}
  worst(){let index=0,best=-Infinity;const spec=fieldSpec();for(let i=0;i<this.method.ncell;i++){const raw=this.scalar(i);if(raw===null)continue;const value=raw*(spec.bad_high===false?-1:1);if(value>best){best=value;index=i;}}if(best===-Infinity){this.selected=null;this.info.textContent='This field is unavailable on the fixed 2D reference.';return;}this.focus(index);}
}

function updateStation(i){station=Math.max(0,Math.min(DATA.stations.length-1,Number(i)));byId('station').value=station;byId('station-label').textContent=`${station+1} / ${DATA.stations.length} · span fraction ${number(DATA.stations[station])}${station===0?' · hub':station===DATA.stations.length-1?' · shroud':''}`;for(const p of panes)p.updateStation();}
function presetStation(i){updateStation(i);for(const p of panes)p.fit(false);}

const pending=new Map();
async function initializePane(index){
 if(pending.has(index))return pending.get(index);
 const promise=(async()=>{
   const m=methods[index],host=byId('pane-'+index),status=host?.querySelector('.mesh-loading');
   if(!m.has_mesh)return null;
   if(status)status.textContent='Loading exact embedded mesh...';
   try{await loadMethod(m);const p=new Pane(m,index);if(byId('sync').checked&&panes.length){p.view={...panes[0].view};p.render();}panes.push(p);panes.sort((a,b)=>a.index-b.index);performance.mark('mesh-pane-ready-'+m.name);
     byId('viewer-status').textContent=`${panes.length} / ${methods.filter(x=>x.has_mesh).length} mesh views initialized. Other views initialize as you scroll.`;
     byId('viewer-status').hidden=panes.length===methods.filter(x=>x.has_mesh).length;return p;
   }catch(error){if(status)status.textContent='Could not initialize this mesh: '+error.message;console.error(error);throw error;}
 })();pending.set(index,promise);return promise;
}
async function initializeAll(){for(let i=0;i<methods.length;i++)if(methods[i].has_mesh)await initializePane(i);return panes.length;}
try{
  if(!methods.some(m=>m.has_mesh))throw new Error('No saved mesh is available for plotting.');updateStation(0);
  const observer=new IntersectionObserver(entries=>{for(const entry of entries)if(entry.isIntersecting){observer.unobserve(entry.target);initializePane(Number(entry.target.dataset.meshIndex)).catch(()=>{});}},{rootMargin:'150px'});
  methods.forEach((m,i)=>{if(m.has_mesh){const host=byId('pane-'+i);host.dataset.meshIndex=i;observer.observe(host);}});
  initializePane(0).catch(()=>{});
  byId('station').addEventListener('input',e=>updateStation(e.target.value));byId('hub').addEventListener('click',()=>presetStation(0));byId('shroud').addEventListener('click',()=>presetStation(DATA.stations.length-1));byId('midspan').addEventListener('click',()=>presetStation(DATA.stations.reduce((a,x,i)=>Math.abs(x-.5)<Math.abs(DATA.stations[a]-.5)?i:a,0)));
  byId('colour').addEventListener('change',()=>{colourLegend();panes.forEach(p=>p.recolor());});byId('edges').addEventListener('change',()=>panes.forEach(p=>p.recolor()));byId('fit-all').addEventListener('click',()=>panes.forEach(p=>p.fit(false)));byId('baseline-worst').addEventListener('click',()=>{const p=panes[0];if(!p)return;p.worst();if(p.selected!==null){const ns=cellNodes(p.method,p.selected),point=[0,0];for(const n of ns){const q=p.xy(n);point[0]+=q[0]/ns.length;point[1]+=q[1]/ns.length;}for(const other of panes)if(other!==p)other.inspect(other.method.topology_id===p.method.topology_id?p.selected:other.closestCell(point));}});byId('sync').addEventListener('change',()=>{if(byId('sync').checked&&panes.length)panes[0].changed();});
  colourLegend();
  let previous=devicePixelRatio;function scaleCheck(){if(previous!==devicePixelRatio){previous=devicePixelRatio;panes.forEach(p=>p.resize());}requestAnimationFrame(scaleCheck);}requestAnimationFrame(scaleCheck);
  window.deformationStudy={panes,methods,data:DATA,updateStation,initializeAll,getState:()=>({station,panes:panes.map(p=>({...p.view,selected:p.selected,method:p.method.name}))})};performance.mark('mesh-ui-ready');window.deformationStudyReady=true;
}catch(error){byId('viewer-status').textContent='Numerical views could not start: '+error.message;console.error(error);}
