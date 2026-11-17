import * as THREE from 'mesh/three';

const DATA=JSON.parse(document.getElementById('volume-data').textContent);
const byId=id=>document.getElementById(id);
const unpack=(value,Type)=>new Type(Uint8Array.from(atob(value),x=>x.charCodeAt(0)).buffer);
const xyz=unpack(DATA.xyz,Float64Array),offsets=unpack(DATA.offsets,Uint32Array),indices=unpack(DATA.indices,Uint32Array);
const quality=Object.fromEntries(Object.entries(DATA.quality).map(([name,value])=>[name,unpack(value,Float32Array)]));
const boundaries=Object.fromEntries(Object.entries(DATA.boundaries).map(([name,value])=>[name,{edges:unpack(value.edges,Uint32Array),owners:unpack(value.owners,Uint32Array)}]));
const label=name=>name.replaceAll('_',' ').replace(/\b\w/g,c=>c.toUpperCase());
const number=value=>Number(value).toLocaleString(undefined,{maximumSignificantDigits:6});
const patchColour={main_blade:'#3d799d',blade:'#3d799d',splitter:'#c58050',hub:'#aebbc3',shroud:'#c7d2d9',inlet:'#81b9ba',outlet:'#ad9cc4',periodic_left:'#c8a9a6',periodic_right:'#b1c8a5'};
const nodes=cell=>indices.subarray(offsets[cell],offsets[cell+1]);

class VolumeView{
 constructor(){
  this.host=byId('volume-view');this.svg=this.host.querySelector('svg');
  this.renderer=new THREE.WebGLRenderer({antialias:true,preserveDrawingBuffer:true});
  this.renderer.setClearColor('white');this.renderer.outputColorSpace=THREE.SRGBColorSpace;
  this.host.prepend(this.renderer.domElement);this.renderer.domElement.setAttribute('aria-label',this.host.getAttribute('aria-label'));
  this.scene=new THREE.Scene();this.camera=new THREE.OrthographicCamera(-1,1,1,-1,.01,1e6);
  const gl=this.renderer.getContext(),viewport=gl.getParameter(gl.MAX_VIEWPORT_DIMS),buffer=gl.getParameter(gl.MAX_RENDERBUFFER_SIZE);
  this.limits=[Math.min(viewport[0],buffer),Math.min(viewport[1],buffer)];
  const lower=[Infinity,Infinity,Infinity],upper=[-Infinity,-Infinity,-Infinity];
  for(let i=0;i<xyz.length;i++) {const axis=i%3;lower[axis]=Math.min(lower[axis],xyz[i]);upper[axis]=Math.max(upper[axis],xyz[i]);}
  this.origin=lower.map((v,j)=>(v+upper[j])/2);this.extent=Math.max(...upper.map((v,j)=>v-lower[j]),1);
  this.lower=lower.map((v,j)=>v-this.origin[j]);this.upper=upper.map((v,j)=>v-this.origin[j]);
  this.target=new THREE.Vector3();this.patches={};this.objects=[];this.station=Number(byId('span-station').value);this.selection=null;
  this.makePatches();this.makeSection();this.makeAxes();
  const canvas=this.renderer.domElement;canvas.addEventListener('contextmenu',e=>e.preventDefault());
  canvas.addEventListener('wheel',e=>{e.preventDefault();this.scale=Math.min(this.extent*50,Math.max(this.extent*.001,this.scale*Math.exp(Math.max(-.7,Math.min(.7,e.deltaY*.001)))));this.render();},{passive:false});
  canvas.addEventListener('pointerdown',e=>{canvas.setPointerCapture(e.pointerId);this.drag={x:e.clientX,y:e.clientY,a:this.azimuth,e:this.elevation,target:this.target.clone(),pan:e.button===2||e.shiftKey,moved:0};});
  canvas.addEventListener('pointermove',e=>{if(!this.drag)return;const dx=e.clientX-this.drag.x,dy=e.clientY-this.drag.y;this.drag.moved=Math.max(this.drag.moved,Math.hypot(dx,dy));if(this.drag.pan){const right=new THREE.Vector3().setFromMatrixColumn(this.camera.matrixWorld,0),up=new THREE.Vector3().setFromMatrixColumn(this.camera.matrixWorld,1);this.target.copy(this.drag.target).addScaledVector(right,-dx*this.scale/this.w).addScaledVector(up,dy*this.scale/this.w);}else{this.azimuth=this.drag.a-dx*.007;this.elevation=Math.max(-1.5,Math.min(1.5,this.drag.e+dy*.007));}this.render();});
  canvas.addEventListener('pointerup',e=>{if(!this.drag)return;const click=this.drag.moved<4&&!this.drag.pan;this.drag=null;if(click)this.pick(e.clientX,e.clientY);});
  this.host.addEventListener('keydown',e=>{if(e.key==='Home'||e.key==='0'){this.fit();e.preventDefault();}});
  byId('fit-view').addEventListener('click',()=>this.fit());
  byId('worst-skewness')?.addEventListener('click',()=>this.worstSkewness());
  byId('span-station').addEventListener('input',()=>{this.station=Number(byId('span-station').value);this.sectionSlab=null;this.clearHighlight();this.updateSection();this.recolour();});
  byId('colour-mode').addEventListener('change',()=>this.recolour());
  byId('show-edges').addEventListener('change',()=>this.visibility());
  byId('show-section').addEventListener('change',()=>this.visibility());
  document.querySelectorAll('[data-patch]').forEach(input=>input.addEventListener('change',()=>this.visibility()));
  new ResizeObserver(()=>this.resize()).observe(this.host);window.addEventListener('resize',()=>this.resize());
  this.resize();this.updateSection();this.recolour();this.fit();
 }
 position(node,station){const at=(station*DATA.nnode+node)*3;return[xyz[at]-this.origin[0],xyz[at+1]-this.origin[1],xyz[at+2]-this.origin[2]];}
 object(name,faces){
  const positions=[],edgePositions=[],faceCells=[],faceSlabs=[],facePolygons=[];
  for(let polygon=0;polygon<faces.length;polygon++){const face=faces[polygon];
   for(let j=1;j<face.nodes.length-1;j++){
    for(const[k,s]of[face.nodes[0],face.nodes[j],face.nodes[j+1]])positions.push(...this.position(k,s));
    faceCells.push(face.cell);faceSlabs.push(face.slab);facePolygons.push(polygon);
   }
   for(let j=0;j<face.nodes.length;j++)for(const[k,s]of[face.nodes[j],face.nodes[(j+1)%face.nodes.length]])edgePositions.push(...this.position(k,s));
  }
  const geometry=new THREE.BufferGeometry();geometry.setAttribute('position',new THREE.Float32BufferAttribute(positions,3));geometry.setAttribute('color',new THREE.BufferAttribute(new Float32Array(positions.length),3));
  const outer=!DATA.wall_names.includes(name)&&name!=='section';
  const mesh=new THREE.Mesh(geometry,new THREE.MeshBasicMaterial({vertexColors:true,side:THREE.DoubleSide,transparent:outer||name==='section',opacity:outer?0.28:name==='section'?0.94:1,depthWrite:!outer,polygonOffset:true,polygonOffsetFactor:1,polygonOffsetUnits:1}));
  mesh.name=name;mesh.userData={faceCells:new Uint32Array(faceCells),faceSlabs:new Uint32Array(faceSlabs),facePolygons:new Uint32Array(facePolygons),faces};
  const edgeGeometry=new THREE.BufferGeometry();edgeGeometry.setAttribute('position',new THREE.Float32BufferAttribute(edgePositions,3));
  const edges=new THREE.LineSegments(edgeGeometry,new THREE.LineBasicMaterial({color:name==='section'?'#333333':'#263b47',transparent:true,opacity:outer?0.3:0.56}));
  const group=new THREE.Group();group.add(mesh,edges);this.scene.add(group);this.objects.push(mesh);
  return{group,mesh,edges,faces};
 }
 makePatches(){
  for(const[name,b]of Object.entries(boundaries)){
   const faces=[];
   for(let slab=0;slab<DATA.nspan-1;slab++)for(let edge=0;edge<b.owners.length;edge++){
    const a=b.edges[edge*2],c=b.edges[edge*2+1];faces.push({nodes:[[a,slab],[c,slab],[c,slab+1],[a,slab+1]],cell:b.owners[edge],slab});
   }
   this.patches[name]=this.object(name,faces);
  }
  for(const[name,station,slab]of[['hub',0,0],['shroud',DATA.nspan-1,DATA.nspan-2]]){
   const faces=[];for(let cell=0;cell<DATA.ncell;cell++)faces.push({nodes:[...nodes(cell)].map(n=>[n,station]),cell,slab});
   this.patches[name]=this.object(name,faces);
  }
 }
 makeSection(){
  const faces=[];for(let cell=0;cell<DATA.ncell;cell++)faces.push({nodes:[...nodes(cell)].map(n=>[n,this.station]),cell,slab:Math.min(this.station,DATA.nspan-2)});
  this.section=this.object('section',faces);this.section.group.renderOrder=2;
 }
 updateSection(){
  const positions=this.section.mesh.geometry.attributes.position.array,edges=this.section.edges.geometry.attributes.position.array;let p=0,e=0;
  const slab=this.sectionSlab??Math.min(this.station,DATA.nspan-2);
  for(const face of this.section.faces){
   face.nodes=face.nodes.map(([node])=>[node,this.station]);face.slab=slab;
   for(let j=1;j<face.nodes.length-1;j++)for(const[node,station]of[face.nodes[0],face.nodes[j],face.nodes[j+1]])for(const value of this.position(node,station))positions[p++]=value;
   for(let j=0;j<face.nodes.length;j++)for(const[node,station]of[face.nodes[j],face.nodes[(j+1)%face.nodes.length]])for(const value of this.position(node,station))edges[e++]=value;
  }
  this.section.mesh.userData.faceSlabs.fill(slab);
  this.section.mesh.geometry.attributes.position.needsUpdate=true;this.section.mesh.geometry.computeBoundingSphere();this.section.edges.geometry.attributes.position.needsUpdate=true;this.section.edges.geometry.computeBoundingSphere();
  byId('span-value').textContent=`${this.station+1} / ${DATA.nspan} · span fraction ${number(DATA.span_fractions[this.station])}`;
 }
 makeAxes(){
  this.axisDirections=[new THREE.Vector3(1,0,0),new THREE.Vector3(0,1,0),new THREE.Vector3(0,0,1)];
 }
 recolour(){
  const mode=byId('colour-mode').value,color=new THREE.Color();
  for(const o of[...Object.values(this.patches),this.section]){
   const attr=o.mesh.geometry.attributes.color,cells=o.mesh.userData.faceCells,slabs=o.mesh.userData.faceSlabs;let at=0;
   for(let t=0;t<cells.length;t++){
    if(mode==='patch')color.set(o===this.section?'#ffe3b8':patchColour[o.mesh.name]||'#b8c7ce');
    else{
     const value=quality[mode][slabs[t]*DATA.ncell+cells[t]],range=DATA.quality_ranges[mode];let bad;
     if(mode==='skewness')bad=value;
     else if(mode==='signed_inverse_condition'||mode==='scaled_jacobian'||mode==='orthogonality')bad=1-value;
     else if(mode==='aspect_ratio')bad=Math.log(Math.max(1,value))/Math.log(Math.max(1.01,range[1]));
     else bad=(value-range[0])/Math.max(1e-12,range[1]-range[0]);
     if(Number.isFinite(bad))color.setHSL(.61*(1-Math.max(0,Math.min(1,bad))),.76,.53);else color.set('#aab4bb');
    }
    for(let j=0;j<3;j++){attr.array[at++]=color.r;attr.array[at++]=color.g;attr.array[at++]=color.b;}
   }attr.needsUpdate=true;
  }
  byId('colour-legend').textContent=mode==='patch'?'Blue: main blade · copper: splitter · pale orange: fluid span cut · translucent colours: outer passage patches':`${label(mode)} · blue indicates better quality, red worse · native range ${DATA.quality_ranges[mode].map(number).join(' to ')}${mode==='signed_inverse_condition'?' · Gmsh minSICN':''}`;
  this.visibility();
 }
 visibility(){
  const edges=byId('show-edges').checked;
  document.querySelectorAll('[data-patch]').forEach(input=>{const p=this.patches[input.dataset.patch];p.group.visible=input.checked;p.edges.visible=edges;});
  this.section.group.visible=byId('show-section').checked;this.section.edges.visible=edges;this.render();
 }
 clearHighlight(){if(this.highlight){this.scene.remove(this.highlight);this.highlight.geometry.dispose();this.highlight.material.dispose();this.highlight=null;}this.selection=null;}
 worstSkewness(){
  const values=quality.skewness;if(!values?.length)return;
  let index=-1,maximum=-Infinity;for(let i=0;i<values.length;i++)if(Number.isFinite(values[i])&&values[i]>maximum){index=i;maximum=values[i];}
  if(index<0)return;
  const slab=Math.floor(index/DATA.ncell),cell=index%DATA.ncell;
  // The upper saved face belongs to the measured layer, rather than the
  // following layer normally used when browsing an interior saved station.
  this.station=slab+1;this.sectionSlab=slab;byId('span-station').value=this.station;
  byId('show-section').checked=true;byId('colour-mode').value='skewness';
  this.clearHighlight();this.updateSection();this.recolour();
  const triangle=this.section.mesh.userData.faceCells.findIndex(value=>value===cell);
  this.inspect(this.section.mesh,triangle);
  byId('cell-info').insertAdjacentHTML('afterbegin','<p><b>Worst native volume skewness</b> · highlighted original section polygon on the upper face of the measured span interval.</p>');
  const points=[];for(const station of[slab,slab+1])for(const node of nodes(cell))points.push(new THREE.Vector3(...this.position(node,station)));
  this.target.set(0,0,0);for(const point of points)this.target.addScaledVector(point,1/points.length);
  // Inspect the real upper polygon face-on: retaining the global orientation
  // can make a curved impeller section almost edge-on at this local station.
  const upper=points.slice(points.length/2),normal=new THREE.Vector3();
  for(let j=1;j<upper.length-1;j++)normal.add(new THREE.Vector3().subVectors(upper[j],upper[0]).cross(new THREE.Vector3().subVectors(upper[j+1],upper[0])));
  if(normal.lengthSq()>1e-20){normal.normalize();if(normal.z<0)normal.negate();this.azimuth=Math.atan2(normal.y,normal.x);this.elevation=Math.max(-1.5,Math.min(1.5,Math.asin(normal.z)));}
  const distance=this.extent*6;
  this.camera.position.set(this.target.x+distance*Math.cos(this.elevation)*Math.cos(this.azimuth),this.target.y+distance*Math.cos(this.elevation)*Math.sin(this.azimuth),this.target.z+distance*Math.sin(this.elevation));this.camera.up.set(0,0,1);this.camera.lookAt(this.target);this.camera.updateMatrixWorld(true);
  const right=new THREE.Vector3().setFromMatrixColumn(this.camera.matrixWorld,0),up=new THREE.Vector3().setFromMatrixColumn(this.camera.matrixWorld,1);
  let xmin=Infinity,xmax=-Infinity,ymin=Infinity,ymax=-Infinity;
  for(const point of points){const x=point.dot(right),y=point.dot(up);xmin=Math.min(xmin,x);xmax=Math.max(xmax,x);ymin=Math.min(ymin,y);ymax=Math.max(ymax,y);}
  this.target.addScaledVector(right,(xmin+xmax)/2-this.target.dot(right)).addScaledVector(up,(ymin+ymax)/2-this.target.dot(up));
  this.scale=Math.max(xmax-xmin,(ymax-ymin)*this.w/this.h,this.extent*.0001)*5;this.render();
 }
 inspect(object,triangle){
  this.clearHighlight();const cell=object.userData.faceCells[triangle],slab=object.userData.faceSlabs[triangle],mode=byId('colour-mode').value;
  this.selection={patch:object.name,referenceCell:Number(cell),spanLayer:Number(slab),station:object.name==='section'?this.station:null};
  const values=Object.entries(quality).map(([name,array])=>`<dt>${label(name)}</dt><dd>${number(array[slab*DATA.ncell+cell])}</dd>`).join('');
  byId('cell-info').innerHTML=`<b>${label(object.name)} · reference cell ${cell}</b><dl><dt>Swept span interval</dt><dd>${slab+1} / ${DATA.nspan-1} · ${number(DATA.span_fractions[slab])} to ${number(DATA.span_fractions[slab+1])}</dd><dt>Original section polygon</dt><dd>${nodes(cell).length===4?'Quadrilateral → hexahedron':'Triangle → prism'} · nodes ${[...nodes(cell)].join(', ')}</dd>${values}</dl>`;
  const face=object.userData.faces[object.userData.facePolygons[triangle]],positions=[];
  for(let j=1;j<face.nodes.length-1;j++)for(const[node,station]of[face.nodes[0],face.nodes[j],face.nodes[j+1]])positions.push(...this.position(node,station));
  const g=new THREE.BufferGeometry();g.setAttribute('position',new THREE.Float32BufferAttribute(positions,3));
  this.highlight=new THREE.Mesh(g,new THREE.MeshBasicMaterial({color:'#f4cf37',side:THREE.DoubleSide,depthTest:false,transparent:true,opacity:.85}));this.highlight.renderOrder=10;this.scene.add(this.highlight);this.render();
 }
 pick(x,y){
  const r=this.renderer.domElement.getBoundingClientRect(),ray=new THREE.Raycaster();ray.setFromCamera(new THREE.Vector2((x-r.left)/r.width*2-1,1-(y-r.top)/r.height*2),this.camera);
  const visible=this.objects.filter(mesh=>mesh.parent.visible),hit=ray.intersectObjects(visible,false)[0];if(hit)this.inspect(hit.object,hit.faceIndex);
 }
 resize(){
  this.w=Math.max(1,this.host.clientWidth);this.h=Math.max(1,this.host.clientHeight);this.buffer();this.svg.setAttribute('viewBox',`0 0 ${this.w} ${this.h}`);this.render();
 }
 buffer(){
  const ratio=Math.min(Number(devicePixelRatio)||1,this.limits[0]/this.w,this.limits[1]/this.h);
  if(this.bw===this.w&&this.bh===this.h&&this.br===ratio)return;
  this.renderer.setDrawingBufferSize(this.w,this.h,ratio);this.bw=this.w;this.bh=this.h;this.br=ratio;
 }
 fit(){
  this.target.set(0,0,0);this.azimuth=.85;this.elevation=.6;
  const direction=new THREE.Vector3(Math.cos(this.elevation)*Math.cos(this.azimuth),Math.cos(this.elevation)*Math.sin(this.azimuth),Math.sin(this.elevation));
  this.camera.position.copy(direction);this.camera.up.set(0,0,1);this.camera.lookAt(this.target);this.camera.updateMatrixWorld(true);
  const right=new THREE.Vector3().setFromMatrixColumn(this.camera.matrixWorld,0),up=new THREE.Vector3().setFromMatrixColumn(this.camera.matrixWorld,1);
  let xmin=Infinity,xmax=-Infinity,ymin=Infinity,ymax=-Infinity;
  for(let i=0;i<xyz.length;i+=3){const x=xyz[i]-this.origin[0],y=xyz[i+1]-this.origin[1],z=xyz[i+2]-this.origin[2],sx=x*right.x+y*right.y+z*right.z,sy=x*up.x+y*up.y+z*up.z;xmin=Math.min(xmin,sx);xmax=Math.max(xmax,sx);ymin=Math.min(ymin,sy);ymax=Math.max(ymax,sy);}
  this.target.addScaledVector(right,(xmin+xmax)/2).addScaledVector(up,(ymin+ymax)/2);
  this.scale=Math.max(xmax-xmin,(ymax-ymin)*this.w/this.h,1)*1.15;this.render();
 }
 render(){
  if(!this.scale||!this.w)return;this.buffer();const height=this.scale*this.h/this.w;
  Object.assign(this.camera,{left:-this.scale/2,right:this.scale/2,top:height/2,bottom:-height/2,near:.01,far:this.extent*30});
  const distance=this.extent*6;this.camera.position.set(this.target.x+distance*Math.cos(this.elevation)*Math.cos(this.azimuth),this.target.y+distance*Math.cos(this.elevation)*Math.sin(this.azimuth),this.target.z+distance*Math.sin(this.elevation));this.camera.up.set(0,0,1);this.camera.lookAt(this.target);this.camera.updateProjectionMatrix();
  this.renderer.setViewport(0,0,this.w,this.h);this.renderer.render(this.scene,this.camera);this.svg.replaceChildren();
  const right=new THREE.Vector3().setFromMatrixColumn(this.camera.matrixWorld,0),up=new THREE.Vector3().setFromMatrixColumn(this.camera.matrixWorld,1),ox=62,oy=this.h-58;
  this.axisDirections.forEach((direction,j)=>{const x=ox+direction.dot(right)*40,y=oy-direction.dot(up)*40,line=document.createElementNS('http://www.w3.org/2000/svg','line'),t=document.createElementNS('http://www.w3.org/2000/svg','text');for(const[k,v]of Object.entries({x1:ox,y1:oy,x2:x,y2:y,stroke:'#111','stroke-width':1.2}))line.setAttribute(k,v);for(const[k,v]of Object.entries({x:x+4,y:y+4,fill:'#111','font-family':'Segoe UI, Arial, sans-serif','font-size':12}))t.setAttribute(k,v);t.textContent=['X','Y','Z'][j];this.svg.append(line,t);});
 }
}

try{
 const view=new VolumeView();let ratio=devicePixelRatio;function trackDpr(){if(ratio!==devicePixelRatio){ratio=devicePixelRatio;view.resize();}requestAnimationFrame(trackDpr);}requestAnimationFrame(trackDpr);
 byId('viewer-status').hidden=true;window.splitterVolumeReport={view,xyz,offsets,indices,quality,boundaries,data:DATA,getState:()=>({station:view.station,selection:view.selection,visiblePatches:Object.entries(view.patches).filter(([,p])=>p.group.visible).map(([n])=>n),colourMode:byId('colour-mode').value,spanFraction:DATA.span_fractions[view.station]})};window.splitterVolumeReportReady=true;
}catch(error){byId('viewer-status').textContent=`Rendering could not start: ${error.message}. Open this standalone file in a browser with WebGL enabled.`;console.error(error);}
