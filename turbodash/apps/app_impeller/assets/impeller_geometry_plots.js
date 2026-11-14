/* Persistent Three.js geometry plots. Python owns every curve and parameter law. */
(function () {
'use strict';
const packets={},plots={},options={section:'hub',profileSpan:0,profileView:'conformal',bladeCount:3,coordinates:{angles:'m_prime_normalized',thickness:'m_prime_normalized'}};
const colors={hub:'#0072bd',shroud:'#d95319',nose:'#edb120'},clone=value=>JSON.parse(JSON.stringify(value));
let THREE,Line2,LineGeometry,LineMaterial,LineSegments2,LineSegmentsGeometry,ready=false,gesture=null,queued=null,fetching=false,generation=0;
const editing={angles:{preview:null,history:[],position:0,previews:0,commits:0,cancels:0},thickness:{preview:null,history:[],position:0,previews:0,commits:0,cancels:0}};
window.__impellerMetalAngleEditing=editing.angles;window.__impellerThicknessEditing=editing.thickness;
const api=window.__impellerGeometryPlots={plots,options,packets,
update(kind,packet){packets[kind]=packet;if(kind==='profiles'){acceptProfileBase(packet);return;}if(ready)update(kind);},
setOptions(next={}){const previous={...options,coordinates:{...options.coordinates}};Object.assign(options,{...next,coordinates:{...options.coordinates,...next.coordinates}});if(!ready)return;const changed=new Set();if(previous.section!==options.section)for(const kind of ['angles','thickness'])changed.add(kind);if(previous.profileView!==options.profileView||previous.bladeCount!==options.bladeCount)changed.add('profiles');for(const kind of ['angles','thickness'])if(previous.coordinates[kind]!==options.coordinates[kind])changed.add(kind);for(const kind of changed)if(packets[kind])update(kind);},
fit(kind){plots[kind]?.fit();}};
window.dash_clientside=window.dash_clientside||{};window.dash_clientside.impeller=window.dash_clientside.impeller||{};
const callbacks={
renderGeometryPlots(bundle){
if(!bundle)return window.dash_clientside.no_update;
const accepted=window.__impellerAccepted;
if(accepted && (bundle.revision!==accepted.revision||bundle.fingerprint!==accepted.fingerprint))return window.dash_clientside.no_update;
const scenes=bundle.plots||{},maps=scenes.maps;
for(const kind of ['angles','thickness','profiles'])if(scenes[kind])api.update(kind,maps&&kind!=='profiles'?{...scenes[kind],maps}:scenes[kind]);
const meridional=bundle.meridional;if(meridional){window.__impellerPendingMeridional=meridional;window.__impellerMeridionalUpdate?.(meridional);window.dispatchEvent(new CustomEvent('impeller-meridional-three-data',{detail:meridional}));}
return bundle.revision;
},
geometryViewOptions(view,count){api.setOptions({profileView:view||'conformal',bladeCount:Number(count)||1});return Date.now();},
profileSpanOptions(value){const span=Math.min(1,Math.max(0,Number(value)||0));options.profileSpan=span;window.dash_clientside.set_props('impeller-profile-span-value',{children:span.toFixed(2)});synchronizeProfile();return {span,sequence:profileState.sequence};}};
Object.assign(window.dash_clientside.impeller,callbacks);
/* View-only span sampling has its own latest-request queue. It never publishes
 * a draft, revision, or geometry edit. Python supplies every section outline. */
const profileState=window.__impellerProfileView={base:null,display:null,fingerprint:null,desired:null,queued:null,inflight:null,fetching:false,sequence:0,cache:new Map(),requests:0,applied:0,error:null};
function packetProfile(value){return value?.geometry_plot||value;}
function rememberProfile(packet){if(!packet)return;const key=Number(packet.span||0).toFixed(12);profileState.cache.delete(key);profileState.cache.set(key,packet);while(profileState.cache.size>32)profileState.cache.delete(profileState.cache.keys().next().value);}
function acceptProfileBase(value){
const packet=packetProfile(value);if(!packet)return;profileState.base=packet;
if(profileState.fingerprint!==packet.fingerprint){profileState.sequence++;profileState.fingerprint=packet.fingerprint;profileState.desired=null;profileState.queued=null;profileState.cache.clear();}
rememberProfile(packet);synchronizeProfile();
}
function synchronizeProfile(){
const base=profileState.base;if(!base)return;
const accepted=window.__impellerAccepted,span=options.profileSpan,fp=base.fingerprint||accepted?.fingerprint;
if(!fp)return;
const revision=accepted?.revision,desiredKey=fp+':'+span.toFixed(12)+':'+revision;
if(profileState.desired?.key!==desiredKey){profileState.sequence++;profileState.desired={key:desiredKey,fingerprint:fp,span,revision,sequence:profileState.sequence};}
const desired=profileState.desired,cached=profileState.cache.get(span.toFixed(12));
if(cached && (!cached.fingerprint||cached.fingerprint===fp)){
profileState.queued=null;profileState.display=cached;clearProfileError();if(ready)update('profiles');return;
}
if(!accepted?.config||accepted.fingerprint!==fp)return;
if(profileState.inflight?.key===desired.key){profileState.inflight.sequence=desired.sequence;profileState.queued=null;return;}
profileState.queued={...desired,config:accepted.config};pumpProfile();
}
function profileRequestCurrent(job){const accepted=window.__impellerAccepted;return profileState.desired?.sequence===job.sequence&&accepted?.fingerprint===job.fingerprint&&accepted?.revision===job.revision&&options.profileSpan===job.span;}
function clearProfileError(){if(!profileState.error)return;const node=document.getElementById('impeller-error');if(node?.textContent===profileState.error)window.dash_clientside.set_props('impeller-error',{children:''});profileState.error=null;}
function pumpProfile(){
if(profileState.fetching||!profileState.queued)return;
const job=profileState.queued;profileState.queued=null;profileState.inflight=job;profileState.fetching=true;profileState.requests++;
fetch('_impeller_profiles/section',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify({config:job.config,span:job.span,fingerprint:job.fingerprint})})
.then(async response=>{const result=await response.json();if(!response.ok)throw new Error(result.error||'Could not show the selected blade section.');return result;})
.then(result=>{
const packet=result.geometry_plot||result;
if((result.fingerprint||packet.fingerprint)!==job.fingerprint)throw new Error('The blade section does not match the current geometry.');
if(Number(packet.span)!==job.span)throw new Error('The blade section does not match the selected span.');
if(profileState.fingerprint===job.fingerprint)rememberProfile(packet);
if(!profileRequestCurrent(job))return;
profileState.display=packet;profileState.applied++;clearProfileError();if(ready)update('profiles');
})
.catch(error=>{if(!profileRequestCurrent(job))return;profileState.error=error.message;window.dash_clientside.set_props('impeller-error',{children:error.message});})
.finally(()=>{profileState.fetching=false;profileState.inflight=null;if(profileState.queued)requestAnimationFrame(pumpProfile);});
}
const make=(tag,attributes={},text='')=>{const node=document.createElement(tag);for(const[key,value]of Object.entries(attributes))node.setAttribute(key,value);node.textContent=text;return node;};
const dispose=(group,retired)=>{for(const object of [...group.children]){group.remove(object);object.geometry?.dispose();for(const material of Array.isArray(object.material)?object.material:[object.material])if(material)retired.add(material);}};
const labelCoordinate={m_prime:'Conformal distance [dimensionless]',m:'Meridional distance [mm]',m_prime_normalized:'Normalized conformal distance',m_normalized:'Normalized meridional distance'};
const projectionAxes={xy:[0,1],yz:[1,2],zx:[2,0]};
class GeometryPlot {
constructor(host,settings={}){
this.host=typeof host==='string'?document.getElementById(host):host;this.settings=settings;this.kind=settings.kind||'geometry';this.retiredMaterials=new Set();this.data={};this.bounds=null;this.autoFit=true;this.frame=null;
this.host.classList.add('impeller-three-plot');this.host.dataset.renderer='threejs';
this.renderer=new THREE.WebGLRenderer({antialias:true,alpha:true,preserveDrawingBuffer:true});this.renderer.setClearColor(0xffffff,1);const gl=this.renderer.getContext(),viewport=gl.getParameter(gl.MAX_VIEWPORT_DIMS),buffer=gl.getParameter(gl.MAX_RENDERBUFFER_SIZE);this.drawingLimits={width:Math.min(viewport[0],buffer),height:Math.min(viewport[1],buffer)};
this.canvas=this.renderer.domElement;this.canvas.className='impeller-three-canvas';this.canvas.setAttribute('aria-label',settings.label||'Interactive geometry plot');this.canvas.tabIndex=0;
this.scene=new THREE.Scene();this.camera=new THREE.OrthographicCamera(-1,1,1,-1,-1e7,1e7);this.grid=new THREE.Group();this.content=new THREE.Group();this.scene.add(this.grid,this.content);
this.overlay=make('div',{class:'impeller-three-overlay'});this.axes=make('div',{class:'impeller-three-axes','aria-hidden':'true'});this.handleLayer=make('div',{class:'impeller-three-handles'});this.tooltip=make('div',{class:'impeller-three-tooltip',role:'status'});this.overlay.append(this.axes,this.handleLayer,this.tooltip);this.host.append(this.canvas,this.overlay);
this.host.addEventListener('contextmenu',event=>event.preventDefault());this.host.addEventListener('pointerdown',event=>this.pointerDown(event));this.host.addEventListener('pointermove',event=>this.pointerMove(event));this.host.addEventListener('pointerup',event=>this.pointerUp(event));this.host.addEventListener('pointercancel',event=>this.pointerUp(event));this.host.addEventListener('wheel',event=>this.wheel(event),{passive:false});this.observer=new ResizeObserver(()=>this.schedule());this.observer.observe(this.host);this.onDisplayScaleChange=()=>{this.watchDisplayScale();this.schedule();};this.watchDisplayScale();
const fit=document.getElementById(`impeller-${this.kind==='profiles'?'profile':this.kind==='angles'?'angle':this.kind}-fit`);if(fit&&!fit.dataset.threeBound){fit.dataset.threeBound='true';fit.addEventListener('click',()=>this.fit());}
}
setData(data){this.contentDirty=true;this.data=data||{};this.projection=data.projection||'xy';const populated=(data.curves||[]).some(c=>c.points?.length)||(data.handles||[]).length||(data.meshes||[]).length;if(populated&&!this.initialized){this.bounds=null;this.initialized=true;}if(!this.bounds)this.fit(false);this.schedule();return this;}
points2(point){const axes=projectionAxes[this.projection]||[0,1];return point.length===2?point:[point[axes[0]],point[axes[1]]];}
dataBounds(){
if(this.data.bounds)return clone(this.data.bounds);let xmin=Infinity,xmax=-Infinity,ymin=Infinity,ymax=-Infinity;
for(const curve of this.data.curves||[])for(const raw of curve.points||[]){const point=this.points2(raw),dy=curve.offsetMode==='radius'?Number(raw[2]||0)*Number(curve.offset||0):Number(curve.offset||0),x=point[0],y=point[1]+dy;if(!Number.isFinite(x+y))continue;xmin=Math.min(xmin,x);xmax=Math.max(xmax,x);ymin=Math.min(ymin,y);ymax=Math.max(ymax,y);}
for(const patch of this.data.patches||[])for(const raw of patch.vertices||[]){const[x,y]=this.points2(raw);if(Number.isFinite(x+y)){xmin=Math.min(xmin,x);xmax=Math.max(xmax,x);ymin=Math.min(ymin,y);ymax=Math.max(ymax,y);}}
for(const handle of this.data.handles||[]){const[x,y]=handle.position;if(Number.isFinite(x+y)){xmin=Math.min(xmin,x);xmax=Math.max(xmax,x);ymin=Math.min(ymin,y);ymax=Math.max(ymax,y);}}
return Number.isFinite(xmin+xmax+ymin+ymax)?[[xmin,ymin],[xmax,ymax]]:[[0,0],[1,1]];
}
fit(schedule=true){this.autoFit=true;const b=this.dataBounds(),dx=Math.max(b[1][0]-b[0][0],Math.max(Math.abs(b[0][0]),1)*1e-5),dy=Math.max(b[1][1]-b[0][1],Math.max(Math.abs(b[0][1]),1)*1e-5),x=this.data.fitXBounds||[b[0][0]-.08*dx,b[1][0]+.08*dx];this.bounds=[[x[0],b[0][1]-.12*dy],[x[1],b[1][1]+.12*dy]];if(schedule)this.schedule();}
setViewBounds(bounds){this.autoFit=false;this.bounds=clone(bounds);this.schedule();}
schedule(){if(this.frame!==null)return;this.frame=requestAnimationFrame(()=>{this.frame=null;this.render();});}
dimensions(){return{width:Math.max(160,this.host.clientWidth),height:Math.max(160,this.host.clientHeight),left:84,right:24,top:(this.data.showLegend===false||this.kind==='profiles'||this.kind==='meridional'?18:36),bottom:74};}
watchDisplayScale(){if(!window.matchMedia)return;this.displayScaleQuery?.removeEventListener('change',this.onDisplayScaleChange);this.displayScaleQuery=window.matchMedia(`(resolution: ${window.devicePixelRatio||1}dppx)`);this.displayScaleQuery.addEventListener('change',this.onDisplayScaleChange);}
resizeRenderer(width,height){const ratio=Math.min(Number(window.devicePixelRatio)||1,2,(this.drawingLimits?.width||Infinity)/width,(this.drawingLimits?.height||Infinity)/height);if(this.renderWidth===width&&this.renderHeight===height&&this.renderPixelRatio===ratio)return;this.renderer.setDrawingBufferSize(width,height,ratio);this.renderWidth=width;this.renderHeight=height;this.renderPixelRatio=ratio;}
visibleBounds(d=this.dimensions()){const b=clone(this.bounds||[[0,0],[1,1]]);if(this.data.equalScale){const desired=(d.width-d.left-d.right)/(d.height-d.top-d.bottom),dx=b[1][0]-b[0][0],dy=b[1][1]-b[0][1];if(dx/dy<desired){const e=(dy*desired-dx)/2;b[0][0]-=e;b[1][0]+=e;}else{const e=(dx/desired-dy)/2;b[0][1]-=e;b[1][1]+=e;}}return b;}
pixel(point){const d=this.dimensions(),b=this.visibleBounds(d);return[d.left+(point[0]-b[0][0])/(b[1][0]-b[0][0])*(d.width-d.left-d.right),d.height-d.bottom-(point[1]-b[0][1])/(b[1][1]-b[0][1])*(d.height-d.top-d.bottom)];}
world(event){const r=this.host.getBoundingClientRect(),d=this.dimensions(),b=this.visibleBounds(d);return[b[0][0]+(event.clientX-r.left-d.left)/(d.width-d.left-d.right)*(b[1][0]-b[0][0]),b[0][1]+(d.height-d.bottom-(event.clientY-r.top))/(d.height-d.top-d.bottom)*(b[1][1]-b[0][1])];}
cameraFor(bounds){const axes=projectionAxes[this.projection]||[0,1],other=[0,1,2].find(i=>!axes.includes(i)),center=[0,0,0];center[axes[0]]=(bounds[0][0]+bounds[1][0])/2;center[axes[1]]=(bounds[0][1]+bounds[1][1])/2;const position=center.slice();position[other]=1e5;this.camera.position.fromArray(position);this.camera.up.set(0,0,0);this.camera.up.setComponent(axes[1],1);this.camera.lookAt(new THREE.Vector3(...center));const width=bounds[1][0]-bounds[0][0],height=bounds[1][1]-bounds[0][1];this.camera.left=-width/2;this.camera.right=width/2;this.camera.top=height/2;this.camera.bottom=-height/2;this.camera.updateProjectionMatrix();}
line(curve){
const points=curve.points||[];if(points.length<2)return;
const positions=new Float32Array(points.length*3);for(let i=0;i<points.length;i++){positions[3*i]=points[i][0];positions[3*i+1]=points[i][1];positions[3*i+2]=points[i][2]||0;}
if(curve.segments&&curve.hairline&&!curve.dash){const geometry=new THREE.BufferGeometry();geometry.setAttribute('position',new THREE.BufferAttribute(positions,3));const material=new THREE.LineBasicMaterial({color:curve.color||'#698a99',transparent:true,opacity:curve.opacity??1,depthTest:false,depthWrite:false});const line=new THREE.LineSegments(geometry,material);line.userData.plotCurveName=curve.name||'';if(curve.matrix)line.applyMatrix4(new THREE.Matrix4().fromArray(curve.matrix));line.renderOrder=2;this.content.add(line);return;}
const geometry=curve.segments?new LineSegmentsGeometry():new LineGeometry();geometry.setPositions(positions);
const material=new LineMaterial({color:colors[curve.section]||curve.color||'#0072bd',transparent:true,opacity:curve.opacity??1,linewidth:curve.width||(curve.dash?1.3:2.8),worldUnits:false,depthTest:false,depthWrite:false,dashed:!!curve.dash,dashSize:1,gapSize:4});
material.userData.plotDash=!!curve.dash;
if(curve.offsetMode){material.onBeforeCompile=shader=>{
shader.uniforms.plotOffset={value:curve.offset||0};shader.uniforms.plotRadiusMode={value:curve.offsetMode==='radius'?1:0};
shader.vertexShader='uniform float plotOffset;uniform float plotRadiusMode;\n'+shader.vertexShader
.replace('vec4 start = modelViewMatrix * vec4( instanceStart, 1.0 );','vec3 plotStart=vec3(instanceStart.x,instanceStart.y+plotOffset*mix(1.0,instanceStart.z,plotRadiusMode),0.0);vec4 start=modelViewMatrix*vec4(plotStart,1.0);')
.replace('vec4 end = modelViewMatrix * vec4( instanceEnd, 1.0 );','vec3 plotEnd=vec3(instanceEnd.x,instanceEnd.y+plotOffset*mix(1.0,instanceEnd.z,plotRadiusMode),0.0);vec4 end=modelViewMatrix*vec4(plotEnd,1.0);');
};material.customProgramCacheKey=()=> 'impeller-profile-offset';}
const line=curve.segments?new LineSegments2(geometry,material):new Line2(geometry,material);line.userData ||= {};line.userData.plotCurveName=curve.name||'';if(curve.matrix)line.applyMatrix4(new THREE.Matrix4().fromArray(curve.matrix));if(!curve.segments||curve.dash)line.computeLineDistances();line.renderOrder=2;this.content.add(line);
}
drawPatches(){for(const patch of this.data.patches||[]){if(!patch.vertices?.length||!patch.faces?.length)continue;const geometry=new THREE.BufferGeometry();geometry.setAttribute('position',new THREE.Float32BufferAttribute(patch.vertices.map(p=>[p[0],p[1],p[2]||0]).flat(),3));geometry.setIndex(patch.faces.flat());const mesh=new THREE.Mesh(geometry,new THREE.MeshBasicMaterial({color:patch.color||'#808080',transparent:true,opacity:patch.opacity??.2,side:THREE.DoubleSide,depthTest:false,depthWrite:false}));mesh.renderOrder=-1;this.content.add(mesh);}}

drawMeshes(){for(const data of this.data.meshes||[]){const geometry=new THREE.BufferGeometry();geometry.setAttribute('position',new THREE.Float32BufferAttribute(data.vertices.flat(),3));geometry.setIndex(data.faces.flat());const matrices=data.matrices||[null],mesh=new THREE.InstancedMesh(geometry,new THREE.MeshBasicMaterial({color:data.color||'#72a5b2',transparent:true,opacity:data.opacity??.3,side:THREE.DoubleSide,depthWrite:false}),matrices.length);matrices.forEach((value,i)=>mesh.setMatrixAt(i,value?new THREE.Matrix4().fromArray(value):new THREE.Matrix4()));mesh.instanceMatrix.needsUpdate=true;this.content.add(mesh);}}
niceTicks(low,high){const range=high-low,raw=range/5,power=10**Math.floor(Math.log10(raw)),step=([1,2,2.5,5,10].find(x=>x*power>=raw)||10)*power,result=[];for(let x=Math.ceil(low/step)*step;x<=high+step*1e-8&&result.length<12;x+=step)result.push(x);return result;}
format(value,range){if(Math.abs(value)<Math.abs(range)*1e-10)value=0;const m=Math.abs(value);return m!==0&&(m>=1e5||m<1e-3)?value.toExponential(1):Number(value.toPrecision(4)).toString();}
render(){const d=this.dimensions();if(this.host.clientWidth<1)return;const b=this.visibleBounds(d);this.resizeRenderer(d.width,d.height);this.cameraFor(b);
// Keep old material program references until their replacements have drawn.
// Releasing every reference first makes Three.js delete and recompile shaders.
const axes=[],ticks=[];try{dispose(this.grid,this.retiredMaterials);
for(const x of this.niceTicks(b[0][0],b[1][0])){axes.push(x,b[0][1],0,x,b[1][1],0);const xp=this.pixel([x,b[0][1]]),tick=make('span',{class:'impeller-three-tick impeller-three-x-tick'},this.format(x,b[1][0]-b[0][0]));tick.style.left=xp[0]+'px';tick.style.top=(d.height-d.bottom+8)+'px';ticks.push(tick);}
for(const y of this.niceTicks(b[0][1],b[1][1])){axes.push(b[0][0],y,0,b[1][0],y,0);const yp=this.pixel([b[0][0],y]),tick=make('span',{class:'impeller-three-tick impeller-three-y-tick'},this.format(y,b[1][1]-b[0][1]));tick.style.left=(d.left-9)+'px';tick.style.top=yp[1]+'px';ticks.push(tick);}
const indices=projectionAxes[this.projection]||[0,1],positions=[];for(let i=0;i<axes.length;i+=3){const p=[0,0,0];p[indices[0]]=axes[i];p[indices[1]]=axes[i+1];positions.push(...p);}const grid=new THREE.BufferGeometry();grid.setAttribute('position',new THREE.Float32BufferAttribute(positions,3));this.grid.add(new THREE.LineSegments(grid,new THREE.LineBasicMaterial({color:'#808080',transparent:true,opacity:.45,depthTest:false})));this.grid.renderOrder=0;
if(this.contentDirty){dispose(this.content,this.retiredMaterials);this.drawPatches();for(const curve of this.data.curves||[])this.line(curve);this.drawMeshes();this.contentDirty=false;}for(const object of this.content.children){const material=object.material;if(material?.isLineMaterial){material.resolution.set(d.width-d.left-d.right,d.height-d.top-d.bottom);if(material.userData.plotDash)material.dashScale=((d.width-d.left-d.right)+(d.height-d.top-d.bottom))/((b[1][0]-b[0][0])+(b[1][1]-b[0][1]));}}this.renderer.setScissorTest(false);this.renderer.clear();this.renderer.setViewport(d.left,d.bottom,d.width-d.left-d.right,d.height-d.top-d.bottom);this.renderer.setScissor(d.left,d.bottom,d.width-d.left-d.right,d.height-d.top-d.bottom);this.renderer.setScissorTest(true);this.renderer.render(this.scene,this.camera);
}finally{this.renderer.setScissorTest(false);for(const material of this.retiredMaterials)material.dispose();this.retiredMaterials.clear();}

const xl=make('span',{class:'impeller-three-axis-label impeller-three-x-label'},this.data.xLabel||'');xl.style.left=(d.left+(d.width-d.left-d.right)/2)+'px';const yl=make('span',{class:'impeller-three-axis-label impeller-three-y-label'},this.data.yLabel||'');yl.style.top=(d.top+(d.height-d.top-d.bottom)/2)+'px';const frame=make('div',{class:'impeller-three-frame'});Object.assign(frame.style,{left:d.left+'px',top:d.top+'px',width:(d.width-d.left-d.right)+'px',height:(d.height-d.top-d.bottom)+'px'});const marks=[];const mark=(left,top,width,height)=>{const node=make('span',{class:'impeller-three-tick-mark'});Object.assign(node.style,{left:left+'px',top:top+'px',width:width+'px',height:height+'px'});marks.push(node);};for(const x of this.niceTicks(b[0][0],b[1][0])){const px=this.pixel([x,b[0][1]])[0];mark(px,d.top,1.25,6);mark(px,d.height-d.bottom-6,1.25,6);}for(const y of this.niceTicks(b[0][1],b[1][1])){const py=this.pixel([b[0][0],y])[1];mark(d.left,py,6,1.25);mark(d.width-d.right-6,py,6,1.25);}this.axes.replaceChildren(...ticks,frame,...marks,xl,yl);let labelWidth=xl.getBoundingClientRect().width;if(labelWidth>d.width-12){xl.style.width=(d.width-12)+'px';xl.style.whiteSpace='normal';xl.style.textAlign='center';labelWidth=d.width-12;}xl.style.left=Math.max(labelWidth/2+6,Math.min(d.width-labelWidth/2-6,d.left+(d.width-d.left-d.right)/2))+'px';let labelHeight=yl.getBoundingClientRect().height;if(labelHeight>d.height-12){yl.style.width=(d.height-12)+'px';yl.style.whiteSpace='normal';yl.style.textAlign='center';labelHeight=d.height-12;}yl.style.top=Math.max(labelHeight/2+6,Math.min(d.height-labelHeight/2-6,d.top+(d.height-d.top-d.bottom)/2))+'px';this.drawHandles();this.drawLegend();this.host.dispatchEvent(new CustomEvent('impeller-three-render',{detail:{kind:this.kind}}));}
drawLegend(){this.legend?.remove();this.legend=null;if(this.data.showLegend===false||this.kind==='profiles'||this.kind==='meridional')return;const entries=new Map();for(const curve of this.data.curves||[])if(curve.section)entries.set(curve.section,colors[curve.section]||curve.color);this.legend=make('div',{class:'impeller-three-legend'});for(const[section,color]of entries){const button=make('button',{type:'button','data-section':section,class:section===options.section?'active':''},section[0].toUpperCase()+section.slice(1));button.style.setProperty('--section-color',color);button.addEventListener('click',()=>{select(section);this.settings.onSelect?.(section);});this.legend.append(button);}this.overlay.append(this.legend);}
handleGlyph(handle){
const ns='http://www.w3.org/2000/svg',svg=document.createElementNS(ns,'svg');svg.setAttribute('viewBox','0 0 100 100');svg.setAttribute('class','impeller-three-handle-glyph');svg.setAttribute('aria-hidden','true');
const add=(tag,attrs)=>{const node=document.createElementNS(ns,tag);for(const[k,v]of Object.entries(attrs))node.setAttribute(k,v);svg.append(node);return node;};

let gestures=handle.gestures;
if(!gestures){const primary={direction:handle.direction||[0,1],kind:'axis'};gestures={left:primary};if(handle.angle_path||handle.kind==='tangent')gestures.right={kind:'angle'};else if(handle.alternate_path||handle.kind==='turning'||handle.kind==='peak')gestures.right={direction:Math.abs(primary.direction[0])>Math.abs(primary.direction[1])?[0,1]:[1,0],kind:'axis'};}
for(const side of ['left','right']){const g=gestures[side];if(!g)continue;const className='gesture-arrow '+side;
if(g.kind==='angle'){
add('path',{d:'M 27 71 A 31 31 0 1 1 74 68',class:className});add('path',{d:'M 74 68 L 72 58 L 83 64 Z',class:'gesture-head '+side});
}else{
const direction=g.direction||[0,1],here=this.pixel(handle.position),there=this.pixel([handle.position[0]+direction[0],handle.position[1]+direction[1]]);let dx=there[0]-here[0],dy=there[1]-here[1],norm=Math.hypot(dx,dy);if(norm<1e-12){dx=1;dy=0;norm=1;}dx/=norm;dy/=norm;
const span=37.5,inner=17.5,x1=50-dx*span,y1=50-dy*span,x2=50+dx*span,y2=50+dy*span;
add('path',{d:`M ${x1} ${y1} L ${50-dx*inner} ${50-dy*inner} M ${50+dx*inner} ${50+dy*inner} L ${x2} ${y2}`,class:className});
for(const sign of [-1,1]){const x=50+sign*dx*span,y=50+sign*dy*span,bx=x-sign*dx*9,by=y-sign*dy*9;add('path',{d:`M ${x} ${y} L ${bx-dy*4.5} ${by+dx*4.5} L ${bx+dy*4.5} ${by-dx*4.5} Z`,class:'gesture-head '+side});}

}}
return svg;
}
drawHandles(){const focused=this.handleLayer.querySelector(':focus')?.dataset;this.handleLayer.replaceChildren();for(const h of [...(this.data.handles||[])].sort((a,b)=>(a.section===options.section?1:0)-(b.section===options.section?1:0))){const p=this.pixel(h.position),derived=h.derived||h.editable===false||h.kind==='derived',button=make('button',{type:'button',class:'impeller-three-handle',role:'slider','aria-label':h.description||h.label||'Geometry parameter','aria-valuenow':h.value??h.position[1],'data-section':h.section||'','data-index':h.index??'','data-parameter-path':[h.path,h.alternate_path,h.angle_path].filter(Boolean).join(' ')});button.style.left=p[0]+'px';button.style.top=p[1]+'px';button.style.setProperty('--handle-color',colors[h.section]||h.color||'#edb120');if(h.selected||(window.__impellerInspectorPath&&[h.path,h.alternate_path,h.angle_path].includes(window.__impellerInspectorPath)))button.classList.add('impeller-linked-point');button.title=h.description||h.label||'';button.dataset.kind=h.kind||'point';button.setAttribute('aria-valuetext',h.label||'');if(derived){button.classList.add('derived');button.tabIndex=-1;}else{button.append(this.handleGlyph(h));button.addEventListener('pointerdown',event=>{event.preventDefault();event.stopPropagation();this.settings.onHandleDown?.(event,h,this);});button.addEventListener('keydown',event=>this.settings.onHandleKey?.(event,h,this));}this.handleLayer.append(button);}if(focused&&!gesture)this.handleLayer.querySelector(`[data-section="${focused.section}"][data-index="${focused.index}"]`)?.focus({preventScroll:true});}

pointerDown(event){if(event.target.closest('.impeller-three-handle')||event.button!==0||gesture)return;event.preventDefault();this.pan={id:event.pointerId,start:[event.clientX,event.clientY],bounds:clone(this.visibleBounds())};this.host.setPointerCapture(event.pointerId);}
pointerMove(event){if(!this.pan||this.pan.id!==event.pointerId)return;this.autoFit=false;const d=this.dimensions(),b=this.pan.bounds,dx=(event.clientX-this.pan.start[0])/(d.width-d.left-d.right)*(b[1][0]-b[0][0]),dy=(event.clientY-this.pan.start[1])/(d.height-d.top-d.bottom)*(b[1][1]-b[0][1]);this.bounds=[[b[0][0]-dx,b[0][1]+dy],[b[1][0]-dx,b[1][1]+dy]];this.schedule();}
pointerUp(event){if(this.pan?.id===event.pointerId){this.pan=null;if(this.host.hasPointerCapture(event.pointerId))this.host.releasePointerCapture(event.pointerId);}}
wheel(event){if(gesture)return;event.preventDefault();this.autoFit=false;const point=this.world(event),b=this.visibleBounds(),factor=Math.exp(Math.max(-1,Math.min(1,event.deltaY*.001)));this.bounds=b.map(p=>p.map((v,i)=>point[i]+(v-point[i])*factor));this.schedule();}
}
function interpolate(x,xs,ys){let low=0,high=xs.length-1;if(x>=xs.at(-1))low=high-1;else if(x<=xs[0])high=1;else while(high-low>1){const m=(low+high)>>1;if(xs[m]<=x)low=m;else high=m;}return ys[low]+(ys[high]-ys[low])*(x-xs[low])/(xs[high]-xs[low]);}
function mapX(packet,section,u,inverse=false){const kind=options.coordinates[packet.kind]||'m_prime_normalized',map=packet.maps?.[section];if(!map)return u;return inverse?interpolate(u,map[kind],map.u):interpolate(u,map.u,map[kind]);}
function select(section){api.setOptions({section});window.__impellerSelectSection?.(section);window.__impellerSection=section;window.dispatchEvent(new CustomEvent('impeller-active-section',{detail:{section}}));}
function metadata(kind){const value=kind==='profiles'?(profileState.display||profileState.base||packets[kind]):packets[kind];return value?.geometry_plot||value;}
function ensure(kind){const id=`impeller-${kind==='profiles'?'profile':kind==='angles'?'angle':kind}-plot`,host=document.getElementById(id);if(!host)return null;if(!plots[kind]||plots[kind].host!==host)plots[kind]=new GeometryPlot(host,{kind,onHandleDown:(event,h,p)=>begin(kind,event,h,p),onHandleKey:(event,h,p)=>key(kind,event,h,p)});return plots[kind];}
function update(kind){if(!ready||!packets[kind])return;const packet=metadata(kind),plot=ensure(kind);if(!packet||!plot)return;
if(kind==='profiles'){
const view=options.profileView,count=Math.min(packet.blade_count,Math.max(1,Math.round(options.bladeCount))),curves=[],cartesian=!!projectionAxes[view];
const instances=packet.instances||packet.matrices.map((matrix,index)=>({family:'section',matrix,offset:packet.offsets[index]}));
for(const [index,instance]of instances.slice(0,count).entries()){
const r=packet.curves[instance.family];if(!r)continue;
curves.push({points:r[cartesian?'cartesian':view],color:r.color||'#0072bd',opacity:index?.65:1,bladeFamily:instance.family,...(cartesian?{matrix:instance.matrix}:{offsetMode:view==='local_circumference'?'radius':'constant',offset:instance.offset})});
}
const[xLabel,yLabel]=packet.labels[view]||packet.labels.conformal;
if(plot.previousView!==view||plot.previousCount!==count||plot.previousTotal!==packet.blade_count||plot.previousSpan!==packet.span||(plot.previousFingerprint!==packet.fingerprint&&plot.autoFit!==false)){plot.bounds=null;plot.previousView=view;plot.previousCount=count;plot.previousTotal=packet.blade_count;plot.previousSpan=packet.span;}
plot.previousFingerprint=packet.fingerprint;
plot.setData({curves,xLabel,yLabel,equalScale:cartesian,showLegend:false,span:packet.span,projection:cartesian?view:'xy',...(cartesian?{bounds:packet.bounds_by_count[view][count-1]}:{fitXBounds:packet.x_bounds?.[view]})});return;
}
const edit=editing[kind],preview=edit.preview,scene=preview?.sections||packet.sections||{},curves=[],xkind=options.coordinates[kind]||'m_prime_normalized';
for(const curve of packet.curves||[]){const points=preview?.curves?.[curve.section]?.map(p=>[mapX(packet,curve.section,p[0]),p[1]])||curve.y.map((y,i)=>[curve.coordinates[xkind][i],y]);curves.push({points,color:curve.color,section:curve.section,width:2.8,opacity:curve.section===options.section?1:.65});}
const handles=[];for(const[section,record]of Object.entries(scene)){if(record.control_points?.length)curves.push({points:record.control_points.map(p=>[mapX(packet,section,p[0]),p[1]]),color:colors[section],width:1.3,opacity:.65,dash:true,section});for(const original of record.handles||[]){const gestures=original.gestures?clone(original.gestures):undefined;if(gestures){const x=original.position[0],lo=Math.max(0,x-1e-5),hi=Math.min(1,x+1e-5),scale=hi>lo?(mapX(packet,section,hi)-mapX(packet,section,lo))/(hi-lo):1;for(const g of Object.values(gestures))if(g.direction)g.direction=[g.direction[0]*scale,g.direction[1]];}handles.push({...original,gestures,section,color:colors[section],sourcePosition:original.position,position:[mapX(packet,section,original.position[0]),original.position[1]],description:describe(kind,original,section)});}}
if(plot.previousCoordinate!==xkind){plot.bounds=null;plot.previousCoordinate=xkind;}plot.setData({curves,handles,xLabel:labelCoordinate[xkind],yLabel:packet.y_label,equalScale:false});acceptedHistory(kind);buttons(kind);}
const active=()=>window.__impellerDraftState?.config||window.__impellerAccepted?.config;
const revision=()=>window.__impellerDraftRevision??window.__impellerDraftState?.revision??window.__impellerAccepted?.revision??0;
const stable=value=>Array.isArray(value)?value.map(stable):value&&typeof value==='object'?Object.fromEntries(Object.keys(value).sort().map(key=>[key,stable(value[key])])):value;const json=value=>JSON.stringify(stable(value));const groupFor=kind=>kind==='angles'?'camberline':'thickness';const signature=(kind,config)=>json(config?.sections?.map(s=>s[groupFor(kind)]));const sameSource=value=>revision()===value.revision&&signature(value.kind,active())===signature(value.kind,value.source);
function acceptedHistory(kind){
const r=editing[kind],config=window.__impellerAccepted?.config;if(!config)return;
const values=config.sections.map(s=>clone(s[groupFor(kind)])),s=json(values),spans=json(config.sections.map(section=>section.v));
// Curve histories store only one parameter group, tied to its span controls.
// A loaded file with a different control layout needs a fresh curve history.
if(r.spans!==undefined&&r.spans!==spans){r.history=[values];r.position=0;r.pending=null;r.preview=null;r.accepted=s;r.spans=spans;window.__impellerPreviewFields?.(null,{accepted:true});return;}
r.spans=spans;
if(r.pending&&s===signature(kind,r.pending.config)){if(r.pending.target!=null)r.position=r.pending.target;else if(s!==json(r.history[r.position])){r.history.splice(r.position+1);r.history.push(values);r.position++;}r.pending=null;r.preview=null;window.__impellerPreviewFields?.(null,{accepted:true});}else if(!gesture&&!r.pending&&s!==r.accepted){if(!r.history.length){r.history=[values];r.position=0;}else if(s!==json(r.history[r.position])){r.history.splice(r.position+1);r.history.push(values);r.position++;}}r.accepted=s;
}
function buttons(kind){const r=editing[kind],prefix=kind==='angles'?'angle':'thickness';for(const[id,disabled]of [[`impeller-${prefix}-undo`,r.position<=0],[`impeller-${prefix}-redo`,r.position>=r.history.length-1]]){const b=document.getElementById(id);if(b){b.disabled=!!gesture||!!r.pending||disabled;if(!b.dataset.threeHistory){b.dataset.threeHistory='true';b.addEventListener('click',()=>travel(kind,id.endsWith('redo')));}}}}
function describe(kind,h,section){if(h.gestures){const phrases=Object.entries(h.gestures).map(([button,g])=>{const d=g.direction||[0,1],movement=g.kind==='angle'?'rotate':Math.abs(d[0])>0&&Math.abs(d[1])>0?'drag along the tangent':Math.abs(d[0])>Math.abs(d[1])?'drag horizontally':'drag vertically';return `${button==='left'?'Left-click':'Right-click or Alt+left-click'} and ${movement} to change ${g.label.toLowerCase()}.`;});return phrases.join(' ');}return h.label||'Geometry parameter';}
function modeFor(kind,h,alternate){if(h.gestures)return h.gestures[alternate?'right':'left']?.mode||null;if(kind==='thickness')return alternate?(h.alternate_mode||(h.kind==='peak'?'location':'angle')):'point';if(h.kind==='turning')return alternate?'concentration':'location';if(h.kind==='tangent')return alternate?'slope':'tangent';if(h.kind==='point')return alternate?'location':'ordinate';return h.kind==='endpoint'?'endpoint':'point';}
function pathFor(kind,h,mode){if(h.gestures){const control=Object.values(h.gestures).find(g=>g.mode===mode);if(control)return control.path;}if(kind==='thickness')return mode==='point'?h.path:h.alternate_path||h.path;if(mode==='concentration')return h.path.replace('turning_location','turning_concentration');if(mode==='slope')return h.path.replace('_tangent_fraction','_slope_deg');if(h.kind==='point'&&mode==='location')return h.alternate_path||h.path.replace('_angle_deg','_location');return h.path;}
function reveal(kind,h,section,mode,activeGesture=false){const path=pathFor(kind,h,mode);select(section);window.__impellerRevealParameter?.({panel:kind,path,section});window.__impellerInspectorDragging=activeGesture;window.dispatchEvent(new CustomEvent('impeller-parameter-gesture',{detail:{active:activeGesture,section,path,panel:kind}}));}
function begin(kind,event,h,plot){const source=active(),r=editing[kind];if(!source||gesture||r.pending||(window.__impellerAccepted&&revision()!==window.__impellerAccepted.revision))return;const alternate=event.button===2||(event.button===0&&event.altKey);if(event.button!==0&&!alternate)return;const mode=modeFor(kind,h,alternate);if(!mode)return;event.preventDefault();generation++;queued=null;const packet=metadata(kind),world=plot.world(event);world[0]=mapX(packet,h.section,world[0],true);gesture={kind,section:h.section,handle:clone(h),mode,plot,source:clone(source),revision:revision(),id:event.pointerId,button:event.button,start:[event.clientX,event.clientY],last:[event.clientX,event.clientY],pointer:world,position:h.sourcePosition.slice(),moved:false};reveal(kind,h,h.section,mode,true);plot.host.setPointerCapture(event.pointerId);r.gesture=gesture;}
function body(value){const b={config:value.source,section:value.section,index:value.handle.index,position:value.position,mode:value.mode,preview_only:true};if(value.mode==='concentration')b.vertical_delta=value.start[1]-value.last[1];return b;}
async function post(kind,request){const endpoint=kind==='angles'?'_impeller_angles/parameter':'_impeller_thickness/preview',response=await fetch(endpoint,{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify(request)}),packet=await response.json();if(!response.ok)throw new Error(packet.error||'Could not preview the parameter.');return packet;}
function status(kind,text){if(plots[kind])plots[kind].tooltip.textContent=text||'';}
function pump(){if(fetching||!queued)return;const request=queued;queued=null;fetching=true;post(request.gesture.kind,request.body).then(packet=>{if(gesture!==request.gesture||generation!==request.generation||!sameSource(request.gesture))return;const r=editing[gesture.kind];r.preview=packet;r.previews++;window.__impellerPreviewFields?.(packet);update(gesture.kind);}).catch(error=>{if(gesture===request.gesture)status(gesture.kind,error.message);}).finally(()=>{fetching=false;if(queued)requestAnimationFrame(pump);});}
function move(event){if(!gesture||gesture.id!==event.pointerId)return;event.preventDefault();if(!sameSource(gesture)){end(event,true);return;}gesture.last=[event.clientX,event.clientY];const point=gesture.plot.world(event),packet=metadata(gesture.kind);point[0]=mapX(packet,gesture.section,point[0],true);gesture.position=[gesture.handle.sourcePosition[0]+point[0]-gesture.pointer[0],gesture.handle.sourcePosition[1]+point[1]-gesture.pointer[1]];gesture.moved=Math.hypot(event.clientX-gesture.start[0],event.clientY-gesture.start[1])>1;queued={gesture,body:body(gesture),generation};pump();}
function restore(kind){editing[kind].preview=null;window.__impellerRestoreDraftFields?.();update(kind);}
function commit(kind,config,source,target=null){const r=editing[kind];if(signature(kind,config)===signature(kind,source)){r.pending=null;restore(kind);return;}r.pending={config:clone(config),source:clone(source),target};const accept=kind==='angles'?window.__impellerCommitAngleEdit:window.__impellerCommitThicknessEdit;if(!accept||accept(config,source)===false){r.pending=null;restore(kind);status(kind,'Inputs changed; repeat this edit.');return;}r.commits++;buttons(kind);}
function end(event,cancel=false){const value=gesture;if(!value||(event.pointerId!=null&&event.pointerId!==value.id))return;if(!cancel&&event.type==='pointerup'&&event.button!==value.button)return;event.preventDefault();gesture=null;generation++;queued=null;editing[value.kind].gesture=null;if(value.plot.host.hasPointerCapture(value.id))value.plot.host.releasePointerCapture(value.id);reveal(value.kind,value.handle,value.section,value.mode,false);if(cancel||!value.moved||!sameSource(value)){editing[value.kind].cancels+=cancel?1:0;restore(value.kind);buttons(value.kind);return;}const token=generation;editing[value.kind].pending={loading:true};buttons(value.kind);post(value.kind,body(value)).then(packet=>{if(token!==generation||!sameSource(value)){editing[value.kind].pending=null;restore(value.kind);return;}editing[value.kind].preview=packet;window.__impellerPreviewFields?.(packet);commit(value.kind,packet.config,value.source);}).catch(error=>{editing[value.kind].pending=null;restore(value.kind);status(value.kind,error.message);});}
function key(kind,event,h,plot){
if((event.ctrlKey||event.metaKey)&&['z','y'].includes(event.key.toLowerCase())){event.preventDefault();travel(kind,event.key.toLowerCase()==='y'||event.shiftKey);return;}
const sign={ArrowLeft:-1,ArrowRight:1,ArrowUp:1,ArrowDown:-1}[event.key];
if(!sign||gesture||editing[kind].pending||(window.__impellerAccepted&&revision()!==window.__impellerAccepted.revision))return;
const vertical=['ArrowUp','ArrowDown'].includes(event.key),alternate=event.altKey||(h.kind==='peak'&&!vertical)||(kind==='angles'&&h.kind==='point'&&!vertical)||(kind==='angles'&&['turning','tangent'].includes(h.kind)&&vertical),mode=modeFor(kind,h,alternate);
if(!mode)return;if(!h.gestures?.right&&h.direction&&((vertical&&h.direction[1]===0)||(!vertical&&h.direction[0]===0)))return;
event.preventDefault();
const source=clone(active()),origin={kind,source,revision:revision()},token=++generation,position=h.sourcePosition.slice(),fine=event.shiftKey?.1:1,axis=(mode==='ordinate'||mode==='slope'||mode==='angle')?1:mode==='location'?0:vertical?1:0;
position[axis]+=sign*(axis===1?(kind==='angles'?.25:.05):.01)*fine;
const request={config:source,section:h.section,index:h.index,position,mode,preview_only:true};
if(mode==='concentration')request.vertical_delta=sign*4*fine;if(kind==='thickness'&&mode==='angle')request.parameter_delta=sign*fine;
reveal(kind,h,h.section,mode);editing[kind].pending={loading:true,token};buttons(kind);
const stale=()=>token!==generation||!sameSource(origin);
const discard=()=>{if(editing[kind].pending?.token===token){editing[kind].pending=null;restore(kind);}};
post(kind,request).then(packet=>{if(stale()){discard();return;}editing[kind].preview=packet;commit(kind,packet.config,source);}).catch(error=>{if(stale()){discard();return;}editing[kind].pending=null;restore(kind);status(kind,error.message);});
}
function travel(kind,redo){const r=editing[kind],target=r.position+(redo?1:-1);if(gesture||r.pending||target<0||target>=r.history.length||(window.__impellerAccepted&&revision()!==window.__impellerAccepted.revision))return;const source=clone(active()),candidate=clone(source);for(let i=0;i<candidate.sections.length;i++)candidate.sections[i][groupFor(kind)]=clone(r.history[target][i]);commit(kind,candidate,source,target);}
function init(){Object.assign(window.dash_clientside.impeller,callbacks);window.addEventListener('pointermove',move,true);window.addEventListener('pointerup',event=>end(event),true);window.addEventListener('pointercancel',event=>end(event,true),true);window.addEventListener('keydown',event=>{if(event.key==='Escape'&&gesture)end(event,true);},true);window.addEventListener('impeller-section',event=>{const section=event.detail?.section||event.detail||window.__impellerSection;if(section==='hub'||section==='shroud')api.setOptions({section});});window.addEventListener('impeller-active-section',event=>{const section=event.detail?.section;if(section&&section!==options.section)api.setOptions({section});});for(const name of ['impeller-metal-angle-accepted','impeller-thickness-accepted'])window.addEventListener(name,()=>{for(const kind of ['angles','thickness']){acceptedHistory(kind);buttons(kind);}});window.addEventListener('impeller-metal-angle-rejected',()=>{for(const kind of ['angles','thickness']){editing[kind].pending=null;restore(kind);}});new MutationObserver(()=>{for(const kind of Object.keys(packets))if(!plots[kind]?.host?.isConnected)update(kind);}).observe(document.body,{childList:true,subtree:true});Promise.all(['three.module.js','Line2.js','LineGeometry.js','LineMaterial.js','LineSegments2.js','LineSegmentsGeometry.js'].map(name=>import(new URL('_impeller_plot_assets/'+name,document.baseURI).href))).then(([module,line,geometry,material,segments,segmentGeometry])=>{THREE=module;Line2=line.Line2;LineGeometry=geometry.LineGeometry;LineMaterial=material.LineMaterial;LineSegments2=segments.LineSegments2;LineSegmentsGeometry=segmentGeometry.LineSegmentsGeometry;window.ImpellerGeometryPlot=GeometryPlot;ready=true;synchronizeProfile();Object.keys(packets).forEach(update);window.dispatchEvent(new CustomEvent('impeller-geometry-ready'));}).catch(error=>{console.error('Geometry renderer failed',error);for(const kind of Object.keys(packets)){const host=document.getElementById(`impeller-${kind==='profiles'?'profile':kind==='angles'?'angle':kind}-plot`);if(host)host.textContent='Could not load the geometry renderer: '+error.message;}});}
if(document.readyState==='loading')document.addEventListener('DOMContentLoaded',init);else init();
})();
