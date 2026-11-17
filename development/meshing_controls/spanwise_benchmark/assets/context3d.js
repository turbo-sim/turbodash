import * as THREE from 'mesh/three';
const decode=(s,Type)=>{const b=Uint8Array.from(atob(s),x=>x.charCodeAt(0)),out=new Uint8Array(b.length),n=b.length/4;for(let k=0;k<4;k++)for(let i=0;i<n;i++)out[4*i+k]=b[k*n+i];return new Type(out.buffer);};
window.meshContexts={};
for(const name of ['steam_twist','impeller_splitter']){
 const b=Uint8Array.from(atob(document.getElementById('geometry-'+name).textContent),x=>x.charCodeAt(0));
 const d=JSON.parse(await new Response(new Blob([b]).stream().pipeThrough(new DecompressionStream('gzip'))).text());
 const xyz=decode(d.xyz,Float32Array),indices=decode(d.indices,Uint32Array),offsets=decode(d.offsets,Uint32Array);
 const host=document.getElementById('context-'+name),renderer=new THREE.WebGLRenderer({antialias:true});renderer.setPixelRatio(devicePixelRatio||1);renderer.setClearColor('#ffffff');host.appendChild(renderer.domElement);
 renderer.domElement.setAttribute('aria-label',name+' actual mapped mesh in 3D; drag to orbit and scroll to zoom');renderer.domElement.style.touchAction='none';renderer.domElement.style.width='100%';renderer.domElement.style.height='100%';renderer.domElement.style.display='block';
 const scene=new THREE.Scene(),camera=new THREE.PerspectiveCamera(38,1,.01,100000);camera.up.set(0,0,1);
 const bounds=new THREE.Box3();for(let i=0;i<xyz.length;i+=3)bounds.expandByPoint(new THREE.Vector3(xyz[i],xyz[i+1],xyz[i+2]));
 const center=bounds.getCenter(new THREE.Vector3()),size=bounds.getSize(new THREE.Vector3()).length();let yaw=.65,pitch=.4,distance=size*1.7;
 const position=(node)=>[xyz[3*node],xyz[3*node+1],xyz[3*node+2]];
 const mesh=(nodes,color,opacity=1)=>{const g=new THREE.BufferGeometry();g.setAttribute('position',new THREE.Float32BufferAttribute(nodes.flatMap(position),3));const m=new THREE.Mesh(g,new THREE.MeshBasicMaterial({color,side:THREE.DoubleSide,transparent:opacity<1,opacity,polygonOffset:true,polygonOffsetFactor:1,polygonOffsetUnits:1}));scene.add(m);return m;};
 const lines=(nodes,color)=>{const g=new THREE.BufferGeometry();g.setAttribute('position',new THREE.Float32BufferAttribute(nodes.flatMap(position),3));const m=new THREE.LineSegments(g,new THREE.LineBasicMaterial({color,transparent:true,opacity:.55}));scene.add(m);return m;};
 const walls=[],wallLines=[],outer=[];
 for(const [boundary,edges]of Object.entries(d.boundaries))for(let span=0;span<d.stations.length-1;span++)for(const[a,b]of edges){const i=span*d.nnode,j=(span+1)*d.nnode;if(d.wall_names.includes(boundary)){walls.push(i+a,i+b,j+b,i+a,j+b,j+a);wallLines.push(i+a,i+b,i+a,j+a);}else outer.push(i+a,i+b,i+a,j+a);}
 mesh(walls,'#a2afb5');lines(wallLines,'#526978');lines(outer,'#b6c8d2');
 let slice=null,sliceLines=null;
 const render=()=>{camera.position.set(center.x+distance*Math.cos(pitch)*Math.cos(yaw),center.y+distance*Math.cos(pitch)*Math.sin(yaw),center.z+distance*Math.sin(pitch));camera.lookAt(center);renderer.render(scene,camera);};
 const update=(span)=>{for(const item of [slice,sliceLines])if(item){scene.remove(item);item.geometry.dispose();item.material.dispose();}const triangles=[],edges=[];for(let c=0;c<offsets.length-1;c++){const ns=[...indices.subarray(offsets[c],offsets[c+1])].map(i=>i+span*d.nnode);for(let k=1;k<ns.length-1;k++)triangles.push(ns[0],ns[k],ns[k+1]);for(let k=0;k<ns.length;k++)edges.push(ns[k],ns[(k+1)%ns.length]);}slice=mesh(triangles,'#e9e0c9',.82);sliceLines=lines(edges,'#304f62');document.getElementById('context-label-'+name).textContent='Span '+Number(d.stations[span]).toFixed(4)+' · actual mapped section';render();};
 // Fit actual saved vertices in the projected camera frame, including the
 // aspect ratio of this wide viewer. A bounding-sphere distance wastes most
 // of the screen on these long, thin passages.
 const fit=()=>{distance=size*1.7;const point=new THREE.Vector3();for(let pass=0;pass<3;pass++){render();camera.updateMatrixWorld();let extent=0;for(let i=0;i<xyz.length;i+=3){point.set(xyz[i],xyz[i+1],xyz[i+2]).project(camera);extent=Math.max(extent,Math.abs(point.x),Math.abs(point.y));}distance*=extent*1.12;}render();};
 let fitted=false;const resize=()=>{const w=host.clientWidth,h=host.clientHeight;renderer.setPixelRatio(devicePixelRatio||1);renderer.setSize(w,h,false);camera.aspect=w/h;camera.updateProjectionMatrix();if(!fitted){fit();fitted=true;}else render();};new ResizeObserver(resize).observe(host);
 let drag=null;renderer.domElement.addEventListener('pointerdown',e=>{drag=[e.clientX,e.clientY];renderer.domElement.setPointerCapture(e.pointerId);});renderer.domElement.addEventListener('pointermove',e=>{if(!drag)return;yaw-=(e.clientX-drag[0])*.006;pitch=Math.max(-1.4,Math.min(1.4,pitch+(e.clientY-drag[1])*.006));drag=[e.clientX,e.clientY];render();});renderer.domElement.addEventListener('pointerup',()=>drag=null);renderer.domElement.addEventListener('wheel',e=>{e.preventDefault();distance=Math.max(size*.08,Math.min(size*12,distance*Math.exp(e.deltaY*.001)));render();},{passive:false});
 document.getElementById('context-span-'+name).addEventListener('input',e=>update(Number(e.target.value)));document.getElementById('context-reset-'+name).addEventListener('click',()=>{yaw=.65;pitch=.4;fit();});
 resize();update(Math.floor(d.stations.length/2));window.meshContexts[name]={renderer,xyz,indices,offsets,update,getState:()=>({yaw,pitch,distance,vertices:xyz.length/3})};
}
window.meshContextsReady=true;
