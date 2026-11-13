/* Three.js scene for sampled impeller reports. Navigation reuses the original
 * TurboMoC orientation overlay through its existing camera interface. */
import * as THREE from 'impeller/three';
import {TrackballControls} from 'impeller/trackball';

const host = document.getElementById('impeller-viewer');
const status = document.getElementById('viewer-status');
let data = window.impellerReport || null;

function start() {
  if (!host) throw new Error('Missing impeller viewer container.');
  host.classList.add('td-vtk-host');
  const scene = new THREE.Scene();
  let camera = new THREE.PerspectiveCamera(36, 1, .00001, 100);
  let viewMode = '3d', spatialView = null, orthoHalf = .5;
  const projectionPlanes = {
    '+xy':{direction:[0,0,1],up:[0,1,0]},
    '-xy':{direction:[0,0,-1],up:[0,1,0]},
    '+yz':{direction:[1,0,0],up:[0,0,1]},
    '-yz':{direction:[-1,0,0],up:[0,0,1]},
    '+zx':{direction:[0,1,0],up:[1,0,0]},
    '-zx':{direction:[0,-1,0],up:[1,0,0]},
  };
  camera.up.set(0, 0, 1);
  const renderer = new THREE.WebGLRenderer({antialias:true, alpha:true, preserveDrawingBuffer:true});
  renderer.setPixelRatio(Math.min(window.devicePixelRatio || 1, 2));
  renderer.setClearColor(0xffffff, 0);
  renderer.outputColorSpace = THREE.SRGBColorSpace;
  renderer.toneMapping = THREE.ACESFilmicToneMapping;
  renderer.toneMappingExposure = 1.35;
  host.appendChild(renderer.domElement);
  renderer.domElement.tabIndex = 0;
  renderer.domElement.setAttribute('aria-label', 'Impeller model. Drag to rotate, right-drag to pan, scroll to zoom.');

  function navigation(nextCamera) {
    const next = new TrackballControls(nextCamera, renderer.domElement);
    next.staticMoving=true;next.rotateSpeed=3;next.zoomSpeed=1.1;next.panSpeed=.5;
    next.noRotate=viewMode!=='3d';
    if(next.noRotate) next.mouseButtons.LEFT=THREE.MOUSE.PAN;
    return next;
  }
  let controls = navigation(camera);
  let model = new THREE.Group();
  scene.add(model);
  scene.add(new THREE.HemisphereLight(0xffffff, 0x6c8590, 2.1));
  const lightGroup = new THREE.Group();
  camera.add(lightGroup); scene.add(camera);
  for (const [position, intensity] of [[[2,3,4],3.5],[[-3,-1,2],1.7],[[0,-3,-3],1.3]]) {
    const light = new THREE.DirectionalLight(0xffffff, intensity);
    light.position.set(...position); lightGroup.add(light);
  }
  function geometry(mesh) {
    let vertices = mesh.vertices, faces = mesh.faces;
    const angularSamples = mesh.angular_samples, hubSamples = mesh.hub_profile_samples;
    if(Array.isArray(mesh.face_regions) && mesh.face_regions.length === faces.length) {
      // Split display normals at region boundaries, including blade tip/hub
      // caps. The original welded mesh and export topology remain unchanged.
      const displayVertices=[], displayFaces=[], indices=new Map();
      faces.forEach((face, faceIndex)=>{
        const region=mesh.face_regions[faceIndex];
        displayFaces.push(face.map(index=>{
          const key=`${region}:${index}`;
          if(!indices.has(key)) {indices.set(key,displayVertices.length);displayVertices.push(vertices[index]);}
          return indices.get(key);
        }));
      });
      vertices=displayVertices;faces=displayFaces;
    } else if(Number.isInteger(angularSamples) && Number.isInteger(hubSamples)
      && angularSamples >= 3 && hubSamples >= 2
      && vertices.length === angularSamples*(hubSamples+3)) {
      // The disk export is a welded surface of revolution. Keep that topology
      // in the export, but separate its five display regions so normal averaging
      // does not round the front/back annuli or the bore/rim corners.
      const displayVertices=[], displayFaces=[], indices=new Map();
      for(const face of faces) {
        const rings=face.map(index=>Math.floor(index/angularSamples));
        const lower=Math.min(...rings), upper=Math.max(...rings);
        const strip=lower===0 && upper===hubSamples+2 ? upper : lower;
        const region=strip<hubSamples-1 ? 0 : strip-hubSamples+2;
        displayFaces.push(face.map(index=>{
          const key=`${region}:${index}`;
          if(!indices.has(key)) {indices.set(key,displayVertices.length);displayVertices.push(vertices[index]);}
          return indices.get(key);
        }));
      }
      vertices=displayVertices;faces=displayFaces;
    }
    const geometry = new THREE.BufferGeometry();
    geometry.setAttribute('position', new THREE.Float32BufferAttribute(vertices.flat(), 3));
    geometry.setIndex(faces.flat());
    geometry.computeVertexNormals();
    geometry.computeBoundingSphere();
    return geometry;
  }
  let bladeGroup = new THREE.Group(), edgeGroup = new THREE.Group();
  let sampleGridGroup = new THREE.Group(), samplePointGroup = new THREE.Group();
  let disk = null, shroud = null, count = 0, radius = .3, hasGeometry = false;
  const center = new THREE.Vector3();
  const homeDirection = new THREE.Vector3(1,-1,-1.25).normalize();
  camera.position.copy(homeDirection).multiplyScalar(1.4);
  camera.lookAt(center);

  function disposeModel(group) {
    const geometries = new Set(), materials = new Set();
    group.traverse(object => {
      if(object.geometry) geometries.add(object.geometry);
      if(object.material) for(const material of [].concat(object.material)) materials.add(material);
    });
    geometries.forEach(item=>item.dispose());
    materials.forEach(item=>item.dispose());
  }

  function sampling(mesh) {
    const grid=mesh.sample_grid;
    if(!grid) return null; // Older offline reports do not carry a sample grid.
    const rows=grid.spanwise_samples, columns=grid.ring_size;
    if(!Number.isInteger(rows) || !Number.isInteger(columns) || rows<2 || columns<4
       || ![2*grid.streamwise_samples-2,2*grid.streamwise_samples-1].includes(columns) || rows*columns>mesh.vertices.length)
      throw new Error('The blade sampling grid is inconsistent.');
    const positions=mesh.vertices.slice(0,rows*columns).flat(),indices=[];
    for(let row=0;row<rows;row++) for(let column=0;column<columns;column++) {
      const current=row*columns+column;
      indices.push(current,row*columns+(column+1)%columns);
      if(row<rows-1) indices.push(current,current+columns);
    }
    const lines=new THREE.BufferGeometry();
    lines.setAttribute('position',new THREE.Float32BufferAttribute(positions,3));
    lines.setIndex(indices);
    const points=new THREE.BufferGeometry();
    points.setAttribute('position',new THREE.Float32BufferAttribute(positions,3));
    return {lines,points};
  }

  function buildModel(next) {
    if(!next?.blade || !Number.isInteger(next.blade_count) || next.blade_count < 1)
      throw new Error('The viewer needs one blade and a positive integer blade count.');
    const replacement = new THREE.Group();
    const blades = new THREE.Group(), edges = new THREE.Group();
    const grids = new THREE.Group(), points = new THREE.Group();
    replacement.add(blades,edges,grids,points);
    try {
      const bladeMaterial = new THREE.MeshStandardMaterial({color:0x438d9e,metalness:.42,roughness:.34,side:THREE.DoubleSide,
        polygonOffset:true,polygonOffsetFactor:1,polygonOffsetUnits:1});
      const families=[{name:'main',mesh:next.blade,edges:next.edges}];
      if(next.splitter) families.push({name:'splitter',mesh:next.splitter,edges:next.splitter.edges});
      const templates=families.map(family=>{
        const edgeTemplates=[];
        for(const [name,color] of [['leading',0xd3933a],['trailing',0x314f69],['hub',0x314f69],['tip',0x314f69]]) {
          const edgePoints=family.edges?.[name];
          if(edgePoints?.length>1) edgeTemplates.push({
            geometry:new THREE.BufferGeometry().setFromPoints(edgePoints.map(point=>new THREE.Vector3(...point))),
            material:new THREE.LineBasicMaterial({color,depthTest:true})
          });
        }
        return {...family,geometry:geometry(family.mesh),sample:sampling(family.mesh),edgeTemplates};
      });
      const hasSamples=templates.some(template=>template.sample);
      const gridMaterial=hasSamples&&new THREE.LineBasicMaterial({color:0x344e5e,transparent:true,opacity:.7,depthWrite:false});
      const pointMaterial=hasSamples&&new THREE.PointsMaterial({color:0xba6f1d,size:3,sizeAttenuation:false,depthTest:false,depthWrite:false});
      for(let index=0;index<next.blade_count;index++) {
        const angle = 2*Math.PI*index/next.blade_count;
        for(const template of templates) {
          const identify=object=>{object.userData.bladeIndex=index;object.userData.bladeFamily=template.name;object.rotation.z=angle;return object;};
          blades.add(identify(new THREE.Mesh(template.geometry,bladeMaterial)));
          const edge=identify(new THREE.Group());edges.add(edge);
          for(const item of template.edgeTemplates) edge.add(new THREE.Line(item.geometry,item.material));
          if(template.sample) {
            grids.add(identify(new THREE.LineSegments(template.sample.lines,gridMaterial)));
            const cloud=identify(new THREE.Points(template.sample.points,pointMaterial));cloud.renderOrder=4;points.add(cloud);
          }
        }
      }
      let nextDisk=null,nextShroud=null;
      if(next.disk) {
        nextDisk=new THREE.Mesh(geometry(next.disk),new THREE.MeshStandardMaterial({color:0xa7b4be,metalness:.55,roughness:.4,side:THREE.DoubleSide}));
        replacement.add(nextDisk);
      }
      if(next.shroud) {
        nextShroud=new THREE.Mesh(geometry(next.shroud),new THREE.MeshStandardMaterial({color:0x7da2b2,metalness:.05,roughness:.7,side:THREE.DoubleSide,transparent:true,opacity:.16,depthWrite:false}));
        replacement.add(nextShroud);
      }
      // A tight rotational sphere encloses all repeated blades without a row payload.
      const meshes=[next.blade,next.splitter,next.disk,next.shroud].filter(Boolean);
      let minimumZ=Infinity,maximumZ=-Infinity;
      for(const mesh of meshes) for(const point of mesh.vertices) {
        minimumZ=Math.min(minimumZ,point[2]);maximumZ=Math.max(maximumZ,point[2]);
      }
      const nextCenter=new THREE.Vector3(0,0,(minimumZ+maximumZ)/2);
      let radiusSquared=0;
      for(const mesh of meshes) for(const [x,y,z] of mesh.vertices)
        radiusSquared=Math.max(radiusSquared,x*x+y*y+(z-nextCenter.z)**2);
      if(!Number.isFinite(radiusSquared) || radiusSquared<=0) throw new Error('Geometry bounds are invalid.');
      return {model:replacement,blades,edges,grids,points,disk:nextDisk,shroud:nextShroud,center:nextCenter,radius:Math.sqrt(radiusSquared)};
    } catch(error) {disposeModel(replacement);throw error;}
  }

  function updateGeometry(next, options={}) {
    // Construct first: malformed replacement data must not clear the accepted view.
    const replacement=buildModel(next);
    const old=model;
    model=replacement.model;bladeGroup=replacement.blades;edgeGroup=replacement.edges;
    sampleGridGroup=replacement.grids;samplePointGroup=replacement.points;
    disk=replacement.disk;shroud=replacement.shroud;
    center.copy(replacement.center);radius=replacement.radius;count=next.blade_count;
    scene.add(model);scene.remove(old);disposeModel(old);
    data=next;window.impellerReport=next;
    const singleOption=document.querySelector('#blade-mode option[value="single"]');
    if(singleOption){singleOption.textContent=next.splitter?'Blade pair':'Single blade';singleOption.title=next.splitter?'One main blade and its splitter':'One main blade';}
    controls.minDistance=radius*.15;controls.maxDistance=radius*30;
    camera.near=radius/2000;camera.far=radius*100;camera.updateProjectionMatrix();
    // User orbit, pan, zoom and display controls survive ordinary geometry edits.
    if(!hasGeometry || options.resetCamera) fit(true);
    hasGeometry=true;
    updateVisibility();
    host.dataset.fingerprint=String(next.fingerprint || '');
    host.dataset.splitterCount=String(next.splitter?count:0);
    host.dataset.totalBladeCount=String(next.splitter?2*count:count);
    host.dataset.ready='true';
    if(status) status.textContent='';
    return {fingerprint:next.fingerprint,blade_count:count};
  }

  let cube, frame = null;
  const cameraListeners = new Set();
  const notify = () => cameraListeners.forEach(callback=>callback());
  function draw() { renderer.render(scene,camera); }
  function requestDraw() {
    if (frame !== null) return;
    frame = requestAnimationFrame(()=>{frame=null;controls.update();draw();});
  }
  function cameraChanged() {notify();requestDraw();}
  controls.addEventListener('change',cameraChanged);
  // TrackballControls applies its accumulated pointer/wheel deltas on update;
  // event-driven frames keep the model idle when nobody is interacting.
  for (const event of ['pointerdown','pointermove','pointerup','wheel','touchmove'])
    renderer.domElement.addEventListener(event, requestDraw, {passive:true});
  document.addEventListener('pointermove', event=>{if(event.buttons)requestDraw();}, {passive:true});
  document.addEventListener('pointerup', requestDraw, {passive:true});
  function fit(resetOrientation=true) {
    controls.target.copy(center);
    if(camera.isOrthographicCamera) {
      const aspect=Math.max(1,host.clientWidth)/Math.max(1,host.clientHeight);
      orthoHalf=radius*1.10/Math.min(1,aspect);
      camera.left=-orthoHalf*aspect;camera.right=orthoHalf*aspect;
      camera.top=orthoHalf;camera.bottom=-orthoHalf;camera.zoom=1;
      const plane=projectionPlanes[viewMode];
      camera.position.copy(center).addScaledVector(new THREE.Vector3(...plane.direction),radius*3);
      camera.up.fromArray(plane.up);camera.updateProjectionMatrix();
    } else {
      const vertical = THREE.MathUtils.degToRad(camera.fov)/2;
      const horizontal = Math.atan(Math.tan(vertical)*camera.aspect);
      const distance = radius/Math.sin(Math.min(vertical,horizontal))*1.10;
      const direction = resetOrientation ? homeDirection : camera.position.clone().sub(controls.target).normalize();
      camera.position.copy(center).addScaledVector(direction,distance);
      if(resetOrientation) camera.up.set(0,0,1);
    }
    camera.lookAt(controls.target); controls.update();notify();requestDraw();
  }
  function setViewMode(mode) {
    // Retain the original unsigned names for existing report integrations.
    mode=({xy:'+xy',yz:'+yz',zx:'+zx'})[mode] || mode;
    if(mode!=='3d' && !projectionPlanes[mode]) throw new Error('Unknown camera projection.');
    if(mode===viewMode) return;
    if(viewMode==='3d') spatialView={position:camera.position.clone(),up:camera.up.clone(),target:controls.target.clone(),zoom:camera.zoom};
    controls.dispose();scene.remove(camera);viewMode=mode;
    camera=mode==='3d' ? new THREE.PerspectiveCamera(36,1,radius/2000,radius*100)
      : new THREE.OrthographicCamera(-1,1,1,-1,radius/2000,radius*100);
    camera.add(lightGroup);scene.add(camera);
    controls=navigation(camera);controls.minDistance=radius*.15;controls.maxDistance=radius*30;
    controls.addEventListener('change',cameraChanged);
    if(mode==='3d' && spatialView) {
      camera.position.copy(spatialView.position);camera.up.copy(spatialView.up);camera.zoom=spatialView.zoom;
      controls.target.copy(spatialView.target);camera.lookAt(controls.target);
    } else fit(true);
    if(cube) cube.setEnabled(mode==='3d');
    const selector=document.getElementById('camera-view');if(selector) selector.value=mode;
    host.dataset.viewMode=mode;
    resize();notify();requestDraw();
  }
  const adapter = {
    camera: {
      getPosition:()=>camera.position.toArray(),getFocalPoint:()=>controls.target.toArray(),getViewUp:()=>camera.up.toArray(),
      setPosition:(...values)=>{camera.position.set(...values);notify();},
      setViewUp:(...values)=>{camera.up.set(...values);notify();},
      onModified:callback=>{cameraListeners.add(callback);return {unsubscribe:()=>cameraListeners.delete(callback)};},
    },
    style:{setCenterOfRotation:()=>{}},
    renderer:{resetCameraClippingRange:()=>{}},
    renderWindow:{render:()=>{camera.lookAt(controls.target);controls.update();draw();}},
    containerRef:{current:renderer.domElement},
  };
  cube = window.turbomocOrientation.create(host,'impeller');
  cube.attach(adapter);cube.setHome(homeDirection.toArray(),[0,0,1]);cube.setEnabled(true);

  function updateVisibility() {
    const single = document.getElementById('blade-mode')?.value === 'single';
    for(const group of [bladeGroup,edgeGroup,sampleGridGroup,samplePointGroup])
      group.children.forEach(object=>object.visible=!single || object.userData.bladeIndex===0);
    bladeGroup.visible=document.getElementById('show-blades')?.checked ?? true;
    edgeGroup.visible = document.getElementById('show-edges')?.checked ?? true;
    sampleGridGroup.visible=document.getElementById('show-sample-grid')?.checked ?? false;
    samplePointGroup.visible=document.getElementById('show-sample-points')?.checked ?? false;
    if(disk) disk.visible = document.getElementById('show-disk')?.checked ?? true;
    if(shroud) shroud.visible = document.getElementById('show-shroud')?.checked ?? false;
    function style(material,colorId,opacityId,fallback) {
      const color=document.getElementById(colorId)?.value;
      if(color) material.color.set(color);
      let value=Number(document.getElementById(opacityId)?.value ?? fallback);
      if(value>1) value/=100;
      const opacity=Number.isFinite(value) ? Math.min(1,Math.max(0,value)):fallback;
      const transparent=opacity<1;
      if(material.transparent!==transparent) material.needsUpdate=true;
      material.opacity=opacity;material.transparent=transparent;material.depthWrite=!transparent;
    }
    const blade=bladeGroup.children[0];if(blade) style(blade.material,'blade-color','blade-opacity',1);
    if(disk) style(disk.material,'disk-color','disk-opacity',1);
    if(shroud) style(shroud.material,'shroud-color','shroud-opacity',.16);
    const gridColor=document.getElementById('sample-grid-color')?.value;
    const pointColor=document.getElementById('sample-point-color')?.value;
    const pointSize=Number(document.getElementById('sample-point-size')?.value || 3);
    if(sampleGridGroup.children[0] && gridColor) sampleGridGroup.children[0].material.color.set(gridColor);
    if(samplePointGroup.children[0]) {
      const material=samplePointGroup.children[0].material;
      if(pointColor) material.color.set(pointColor);material.size=pointSize;
    }
    const background=document.getElementById('background-color')?.value;
    if(background) renderer.setClearColor(background,1);
    requestDraw();
  }
  for(const id of ['blade-mode','show-blades','show-disk','show-shroud','show-edges','blade-opacity','disk-opacity','shroud-opacity',
    'blade-color','disk-color','shroud-color','background-color','show-sample-grid','show-sample-points',
    'sample-grid-color','sample-point-color','sample-point-size'])
    document.getElementById(id)?.addEventListener('input',updateVisibility);
  document.getElementById('camera-view')?.addEventListener('change',event=>setViewMode(event.target.value));
  document.getElementById('reset-view')?.addEventListener('click',()=>fit(true));
  const tools = document.createElement('div');tools.className='viewer-tools';
  const existingFitButton=document.getElementById('fit-view');
  const fitButton=existingFitButton || document.createElement('button');
  if(!existingFitButton){fitButton.textContent='Fit';fitButton.title='Fit the complete impeller in the viewport';}
  fitButton.addEventListener('click',()=>fit(false));
  const existingFullButton=document.getElementById('fullscreen-view');
  const fullButton=existingFullButton || document.createElement('button');
  if(!existingFullButton)fullButton.textContent='Full screen';
  fullButton.addEventListener('click',async()=>{try{if(document.fullscreenElement)await document.exitFullscreen();else await (host.closest('.viewport-wrap') || host).requestFullscreen();}catch(error){if(status)status.textContent=error.message;}});
  if(!existingFitButton)tools.append(fitButton);
  if(!existingFullButton)tools.append(fullButton);
  if(tools.children.length)host.append(tools);
  let firstSize=true;
  function resize() {
    const width=Math.max(1,host.clientWidth),height=Math.max(1,host.clientHeight);
    if(camera.isOrthographicCamera) {
      camera.left=-orthoHalf*width/height;camera.right=orthoHalf*width/height;
      camera.top=orthoHalf;camera.bottom=-orthoHalf;
    } else camera.aspect=width/height;
    camera.updateProjectionMatrix();renderer.setSize(width,height,false);controls.handleResize();
    if(firstSize){firstSize=false;if(hasGeometry)fit(true);else requestDraw();}else requestDraw();
  }
  new ResizeObserver(resize).observe(host);resize();updateVisibility();
  renderer.domElement.addEventListener('webglcontextlost',event=>{event.preventDefault();if(status)status.textContent='The graphics context was lost. Reload the report to restore the model.';});
  host.dataset.viewMode=viewMode;
  window.impellerViewer = {scene,renderer,cube,fit,setViewMode,draw:requestDraw,updateGeometry,
    get camera(){return camera;},get controls(){return controls;},get viewMode(){return viewMode;},
    get bladeGroup(){return bladeGroup;},get disk(){return disk;},get shroud(){return shroud;},get edgeGroup(){return edgeGroup;},
    get sampleGridGroup(){return sampleGridGroup;},get samplePointGroup(){return samplePointGroup;}};
  if(data) updateGeometry(data);
  else {host.dataset.ready='waiting';if(status)status.textContent='';}
  window.dispatchEvent(new CustomEvent('impeller-viewer-ready'));
}

try {start();} catch(error) {
  console.error(error);
  if(status) status.textContent='3D viewer could not start: '+error.message;
  if(host){const message=document.createElement('p');message.className='viewer-failure';message.textContent='The 3D view requires a modern browser with WebGL 2 enabled. '+error.message;host.append(message);host.dataset.ready='error';}
}
