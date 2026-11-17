import * as THREE from 'mesh/three';

const DATA=JSON.parse(document.getElementById('mesh-data').textContent);
const decode=(text,Type)=>new Type(Uint8Array.from(atob(text),c=>c.charCodeAt(0)).buffer);
const metric=document.getElementById('metric'), section=document.getElementById('section');
const views=[];
const ranges={orthogonality:[0,1],skewness:[0,1],neighbor_volume_ratio:[1,10]};
const number=x=>Number(x).toLocaleString(undefined,{maximumSignificantDigits:4});

class MeshView{
  constructor(host,raw){
    this.host=host;this.raw=raw;
    this.index=decode(raw.indices,Uint32Array);this.offset=decode(raw.offsets,Uint32Array);
    this.slices=raw.slices.map(s=>({position:decode(s.position,Float32Array),view_direction:s.view_direction,view_up:s.view_up,
      orthogonality:decode(s.orthogonality,Float32Array),skewness:decode(s.skewness,Float32Array),
      neighbor_volume_ratio:decode(s.neighbor_volume_ratio,Float32Array)}));
    this.renderer=new THREE.WebGLRenderer({antialias:true,preserveDrawingBuffer:true});
    this.renderer.setPixelRatio(Math.min(devicePixelRatio,2));this.renderer.setClearColor(0xffffff,1);
    this.renderer.domElement.setAttribute('aria-label',raw.label+' actual mesh; drag to rotate, right-drag to pan, wheel to zoom');
    host.appendChild(this.renderer.domElement);this.scene=new THREE.Scene();this.camera=new THREE.OrthographicCamera(-1,1,1,-1,-10000,10000);
    this.camera.position.set(1700,1300,1200);this.camera.lookAt(0,0,0);this.camera.updateMatrixWorld();this.group=new THREE.Group();this.scene.add(this.group);
    this.center=new THREE.Vector2();this.scale=1;this.build();new ResizeObserver(()=>this.resize()).observe(host);
    host.addEventListener('wheel',e=>{e.preventDefault();this.scale*=Math.exp(e.deltaY*.001);this.render();},{passive:false});
    host.addEventListener('contextmenu',e=>e.preventDefault());
    host.addEventListener('pointerdown',e=>{this.drag={x:e.clientX,y:e.clientY,pan:e.button===2||e.shiftKey};host.setPointerCapture(e.pointerId);});
    host.addEventListener('pointermove',e=>{if(!this.drag)return;const k=2*this.scale/host.clientHeight;
      if(this.drag.pan){this.center.x-=(e.clientX-this.drag.x)*k;this.center.y+=(e.clientY-this.drag.y)*k;}
      else{this.group.rotation.y+=(e.clientX-this.drag.x)*.008;this.group.rotation.x+=(e.clientY-this.drag.y)*.008;}
      this.drag={x:e.clientX,y:e.clientY,pan:this.drag.pan};this.render();});
    host.addEventListener('pointerup',()=>{this.drag=null;});
    host.addEventListener('dblclick',()=>this.fit());
    host.parentElement.querySelector('button.fit').addEventListener('click',()=>this.fit());
    host.parentElement.querySelector('button.worst').addEventListener('click',()=>this.worst());
  }
  build(){
    while(this.group.children.length){const o=this.group.children[0];this.group.remove(o);o.geometry.dispose();o.material.dispose();}
    const slice=this.slices[Number(section.value)], xyz=slice.position;
    this.camera.position.fromArray(slice.view_direction).multiplyScalar(2000);this.camera.up.fromArray(slice.view_up);this.camera.lookAt(0,0,0);this.camera.updateMatrixWorld();
    // These are actual saved physical XYZ section vertices and connectivity.
    // Only original polygon perimeter edges are drawn.
    const positions=[],colors=[],edges=[],edgeSet=new Set(),values=slice[metric.value], color=new THREE.Color();
    this.xyz=xyz;const box=new THREE.Box3();for(let n=0;n<xyz.length;n+=3)box.expandByPoint(new THREE.Vector3(xyz[n],xyz[n+1],xyz[n+2]));
    this.modelCenter=box.getCenter(new THREE.Vector3());
    const vertex=(node,target)=>target.push(xyz[3*node]-this.modelCenter.x,xyz[3*node+1]-this.modelCenter.y,xyz[3*node+2]-this.modelCenter.z);
    for(let c=0;c<this.offset.length-1;c++){
      const nodes=this.index.subarray(this.offset[c],this.offset[c+1]);
      let t=metric.value==='neighbor_volume_ratio'?Math.log10(values[c]):values[c];
      if(metric.value==='orthogonality')t=1-t;
      t=Math.max(0,Math.min(1,t));color.setHSL(.57*(1-t),.66,.82-.26*t);
      for(let j=1;j<nodes.length-1;j++){
        for(const n of [nodes[0],nodes[j],nodes[j+1]]){vertex(n,positions);colors.push(color.r,color.g,color.b);}
      }
      for(let j=0;j<nodes.length;j++){const a=nodes[j],b=nodes[(j+1)%nodes.length],key=Math.min(a,b)+','+Math.max(a,b);
        if(!edgeSet.has(key)){edgeSet.add(key);vertex(a,edges);vertex(b,edges);}}
    }
    const geom=new THREE.BufferGeometry();geom.setAttribute('position',new THREE.Float32BufferAttribute(positions,3));
    geom.setAttribute('color',new THREE.Float32BufferAttribute(colors,3));
    this.group.add(new THREE.Mesh(geom,new THREE.MeshBasicMaterial({vertexColors:true,side:THREE.DoubleSide,polygonOffset:true,polygonOffsetFactor:1,polygonOffsetUnits:1})));
    const eg=new THREE.BufferGeometry();eg.setAttribute('position',new THREE.Float32BufferAttribute(edges,3));
    this.group.add(new THREE.LineSegments(eg,new THREE.LineBasicMaterial({color:0x243b46,transparent:true,opacity:.48})));
    this.host.parentElement.querySelector('.slice-summary').textContent=this.raw.slice_labels[Number(section.value)]+' · 3D '+metric.options[metric.selectedIndex].text.toLowerCase()+': '+number(Math.min(...values))+' to '+number(Math.max(...values));
    this.fit();
  }
  fit(){
    let loX=Infinity,loY=Infinity,hiX=-Infinity,hiY=-Infinity;
    const v=new THREE.Vector3();for(let i=0;i<this.xyz.length;i+=3){
      v.set(this.xyz[i],this.xyz[i+1],this.xyz[i+2]).sub(this.modelCenter).applyEuler(this.group.rotation).applyMatrix4(this.camera.matrixWorldInverse);
      loX=Math.min(loX,v.x);hiX=Math.max(hiX,v.x);loY=Math.min(loY,v.y);hiY=Math.max(hiY,v.y);}
    this.center.set((loX+hiX)/2,(loY+hiY)/2);const aspect=(this.host.clientWidth||500)/(this.host.clientHeight||380);
    this.scale=Math.max((hiY-loY)/2,(hiX-loX)/2/aspect)*1.08;this.render();
  }
  resize(){this.renderer.setSize(this.host.clientWidth,this.host.clientHeight);this.render();}
  worst(){
    const a=this.slices[Number(section.value)][metric.value];let cell=0;
    for(let c=1;c<a.length;c++)if(metric.value==='orthogonality'?a[c]<a[cell]:a[c]>a[cell])cell=c;
    const nodes=this.index.subarray(this.offset[cell],this.offset[cell+1]),v=new THREE.Vector3(),center=new THREE.Vector3();
    const box=new THREE.Box3();for(const n of nodes){v.set(this.xyz[3*n],this.xyz[3*n+1],this.xyz[3*n+2]);box.expandByPoint(v);center.add(v);}
    center.multiplyScalar(1/nodes.length).sub(this.modelCenter).applyEuler(this.group.rotation).applyMatrix4(this.camera.matrixWorldInverse);
    this.center.set(center.x,center.y);this.scale=Math.max(.05,box.getSize(new THREE.Vector3()).length()*3);this.render();
  }
  render(){
    const a=(this.host.clientWidth||500)/(this.host.clientHeight||380);this.camera.left=this.center.x-this.scale*a;
    this.camera.right=this.center.x+this.scale*a;this.camera.bottom=this.center.y-this.scale;this.camera.top=this.center.y+this.scale;
    this.camera.updateProjectionMatrix();this.renderer.render(this.scene,this.camera);
    this.host.dataset.rendered='true';
  }
}

for(const raw of DATA){const host=document.getElementById(raw.id);views.push(new MeshView(host,raw));}
function update(){for(const view of views)view.build();document.getElementById('legend').textContent=metric.value==='orthogonality'?'Blue: 1 (orthogonal) → red: 0':metric.value==='skewness'?'Blue: 0 (ideal) → red: 1':'Blue: ratio 1 → red: ratio 10 or higher (logarithmic)';}
metric.addEventListener('change',update);section.addEventListener('change',update);
document.getElementById('fit-all').addEventListener('click',()=>views.forEach(v=>v.fit()));
window.meshValidationViews=views;update();
