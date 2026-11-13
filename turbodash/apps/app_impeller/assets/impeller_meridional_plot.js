/* Meridional Three.js adapter. All wall and nose evaluation stays in Python. */
(function () {
  'use strict';
  const colors={hub:'#0072bd',shroud:'#d95319',nose:'#edb120',backface:'#70577e'};
  const copy=value=>JSON.parse(JSON.stringify(value));
  const state={plot:null,scene:null,preview:null,gesture:null,queued:null,fetching:false,epoch:0,finalizing:false,pending:false,undo:[],redo:[]};
  const current=()=>window.__impellerDraftState?.config || window.__impellerAccepted?.config;
  const revision=()=>window.__impellerDraftRevision ?? window.__impellerDraftState?.revision ?? window.__impellerAccepted?.revision ?? 0;
  const sameSource=gesture=>revision()===gesture.sourceRevision && JSON.stringify(current())===JSON.stringify(gesture.source);
  const restore=()=>window.__impellerRestoreDraftFields ? window.__impellerRestoreDraftFields():window.__impellerPreviewFields?.(null);
  function status(message='',important=false) {if(important)window.dash_clientside?.set_props('impeller-error',{children:message});}
  function reveal(handle,angular=false,held=false) {
    const path=angular ? handle.angle_path:handle.path;
    window.__impellerRevealParameter?.({panel:handle.section==='backface'?'row':'channel',section:handle.section,path,held,dragging:held});
  }
  function buttons() {
    for(const [name,stack] of [['undo',state.undo],['redo',state.redo]]) {
      const node=document.getElementById('impeller-wall-'+name);
      if(node) node.disabled=!stack.length || !!state.gesture || state.finalizing || state.pending;
    }
  }
  function data() {
    const scene=state.scene || {},preview=state.preview || {};
    const curves=[];
    for(const section of ['hub','shroud']) {const points=preview.curves?.[section] || scene.wall_curves?.[section];if(points)curves.push({points,section,color:colors[section],width:2.4});}
    for(const line of scene.lines || []) {
      const key=line.name==='Hub nose' ? 'nose':line.name==='Hub continuation' ? 'hub_continuation':line.name==='Disk backface' ? 'backface':null;
      const points=key && preview.curves?.[key] || line.points;
      curves.push({points,color:line.color,width:key?2:1.2,opacity:key?1:0.65,name:line.name});
    }
    const points=preview.wall_control_points || scene.wall_control_points || {};
    const descriptors=preview.parameter_handles || scene.parameter_handles || {};
    const handles=[];
    for(const section of ['hub','shroud']) {
      const coefficients=points[section] || [];
      if(coefficients.length>2) curves.push({points:coefficients,color:colors[section],width:1,dash:true,opacity:0.6});
      const engineering=descriptors[section] || [];
      coefficients.forEach((position,index)=>{
        const editable=engineering.find(item=>item.index===index && item.kind!=='bow');
        if(!editable) handles.push({position,index,section,kind:'derived',editable:false,label:section+' derived control point '+index,color:colors[section]});
      });
      for(const handle of engineering) handles.push({...handle,section,color:colors[section],editable:true});
    }
    const nosePoints=preview.nose_control_points || scene.nose_control_points || [];
    if(nosePoints.length>1) curves.push({points:nosePoints,color:colors.nose,width:1,dash:true,opacity:0.65});
    const noseHandles=preview.nose_handles || scene.nose_handles || [];
    nosePoints.forEach((position,index)=>{if(!noseHandles.some(h=>h.index===index)) handles.push({position,index,section:'nose',kind:'derived',editable:false,label:'Derived nose control point '+index,color:colors.nose});});
    for(const handle of noseHandles) handles.push({...handle,section:'nose',name:'nose',color:colors.nose,editable:true});
    for(const handle of preview.backface_handles || scene.backface_handles || []) handles.push({...handle,section:'backface',name:'backface',color:colors.backface,editable:true});
    if(state.gesture) for(const handle of handles) if(handle.section===state.gesture.handle.section && handle.index===state.gesture.handle.index) handle.selected=true;
    return {curves,handles,showLegend:false,patches:preview.patches||scene.patches||[],xLabel:'Axial position [mm]',yLabel:'Radius [mm]',equalScale:true};
  }
  function draw() {if(ensure()) state.plot.setData(data());buttons();}
  function ensure() {
    if(state.plot) return true;
    const host=document.getElementById('impeller-meridional-plot');
    if(!host || !window.ImpellerGeometryPlot) return false;
    state.plot=new window.ImpellerGeometryPlot(host,{kind:'meridional',onHandleDown:begin,onHandleKey:key});
    // The overlay may own picking; window events retain the gesture if the
    // pointer leaves a marker, viewport, or the browser's bounds.
    window.addEventListener('pointermove',move);
    window.addEventListener('pointerup',end);
    window.addEventListener('pointercancel',cancel);
    host.addEventListener('contextmenu',event=>{if(state.gesture || event.target.closest('[data-parameter-path]')) event.preventDefault();});
    document.getElementById('impeller-wall-fit')?.addEventListener('click',()=>state.plot.fit());
    document.getElementById('impeller-wall-undo')?.addEventListener('click',()=>history(false));
    document.getElementById('impeller-wall-redo')?.addEventListener('click',()=>history(true));
    return true;
  }
  function body(gesture) {
    return {config:gesture.source,identity:gesture.identity,name:gesture.handle.section,index:gesture.handle.index,
      position:gesture.position,mode:gesture.angular?'angle':'reach',preview_only:true,
      ...(gesture.handle.section==='nose'?{nose_handle:gesture.handle}:{}),
      ...(gesture.handle.section==='backface'?{backface_context:gesture.backface_context}:{}),
      ...(gesture.parameter_delta!==undefined?{parameter_delta:gesture.parameter_delta}:{})};
  }
  async function request(payload) {
    const response=await fetch('_impeller_walls/parameter',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify(payload)});
    const packet=await response.json();if(!response.ok) throw new Error(packet.error || 'Could not preview the channel.');return packet;
  }
  function pump() {
    if(state.fetching || !state.queued) return;
    const job=state.queued;state.queued=null;state.fetching=true;
    request(job.body).then(packet=>{
      if(state.gesture!==job.gesture || state.epoch!==job.epoch) return;
      if(!sameSource(job.gesture)) {cancel({});return;}
      state.preview=packet;window.__impellerPreviewFields?.(packet);draw();
    }).catch(error=>{if(state.gesture===job.gesture) status(error.message,true);})
      .finally(()=>{state.fetching=false;if(state.queued) requestAnimationFrame(pump);});
  }
  function begin(event,handle) {
    if(handle?.editable===false || handle?.kind==='derived' || state.gesture || state.finalizing || state.pending || !current()) return;
    const angular=handle.kind==='tangent' && (event.button===2 || (event.button===0 && event.altKey));
    if(event.button!==0 && !angular) return;
    event.preventDefault();event.stopPropagation();
    const source=copy(current());state.epoch++;
    state.gesture={handle:copy(handle),source,sourceRevision:revision(),identity:state.scene.wall_identity,
      id:event.pointerId,button:event.button,angular,pointer:state.plot.world(event),position:handle.position.slice(),moved:false,
      backface_context:handle.section==='backface'?copy(state.scene.backface_context):undefined};
    window.__impellerHandleDragging=true;
    state.plot.canvas.setPointerCapture?.(event.pointerId);
    reveal(handle,angular,true);status(handle.label+' - release to apply');buttons();
  }
  function move(event) {
    const gesture=state.gesture;if(!gesture || event.pointerId!==gesture.id) return;
    event.preventDefault();
    if(!sameSource(gesture)) {cancel({});return;}
    const pointer=state.plot.world(event);
    gesture.position=gesture.handle.position.map((value,index)=>value+pointer[index]-gesture.pointer[index]);
    gesture.moved=true;
    reveal(gesture.handle,gesture.angular,true);
    state.queued={body:body(gesture),gesture,epoch:state.epoch};pump();
  }
  function diff(before,after,path=[],result=[]) {
    if(JSON.stringify(before)===JSON.stringify(after)) return result;
    if(before && after && typeof before==='object' && typeof after==='object') {
      for(const key of new Set([...Object.keys(before),...Object.keys(after)])) diff(before[key],after[key],[...path,key],result);
    } else result.push({path,before,after});
    return result;
  }
  function patch(config,changes,redo) {
    const result=copy(config);
    for(const change of changes) {
      let target=result;
      for(const part of change.path.slice(0,-1)) target=target[part];
      const key=change.path.at(-1),value=redo?change.after:change.before;
      if(value===undefined) delete target[key];else target[key]=copy(value);
    }
    return result;
  }
  function commit(config,base,source,record=true) {
    if(revision()!==base) {status('The design changed during this gesture.');state.preview=null;restore();draw();return false;}
    if(record) {const changes=diff(source,config);if(changes.length) {state.undo.push(changes);state.redo=[];}}
    state.pending=true;state.pendingRevision=base+1;
    window.dash_clientside.set_props('impeller-config-replacement',{data:{config,base_revision:base,force_wall_refresh:true,notice:'Channel updated.',nonce:Date.now()}});
    buttons();return true;
  }
  async function end(event) {
    const gesture=state.gesture;if(!gesture || event.pointerId!==gesture.id || (event.type==='pointerup' && event.button!==gesture.button)) return;
    event.preventDefault();event.stopPropagation();state.gesture=null;state.queued=null;state.epoch++;
    window.__impellerHandleDragging=false;
    try {state.plot.canvas.releasePointerCapture?.(gesture.id);} catch (_) {}
    window.__impellerReleaseParameter?.();
    if(!gesture.moved) {state.preview=null;restore();status();draw();return;}
    if(!sameSource(gesture)) {state.preview=null;restore();status();draw();return;}
    const token=state.epoch;state.finalizing=true;buttons();
    status('Applying channel edit...');
    try {
      const packet=await request(body(gesture));
      if(state.epoch!==token || !sameSource(gesture)) {state.preview=null;restore();draw();return;}
      state.preview=packet;window.__impellerPreviewFields?.(packet);draw();
      commit(packet.config,gesture.sourceRevision,gesture.source);
    } catch(error) {state.preview=null;restore();status(error.message,true);draw();}
    finally {if(state.epoch===token) state.finalizing=false;buttons();}
  }
  function cancel(event) {
    if(!state.gesture && !state.finalizing) return;
    if(state.gesture && event.pointerId!=null && event.pointerId!==state.gesture.id) return;
    state.gesture=null;state.queued=null;state.preview=null;state.finalizing=false;state.epoch++;window.__impellerHandleDragging=false;
    restore();window.__impellerReleaseParameter?.();status();draw();
  }
  async function key(event,handle) {
    if(!['ArrowUp','ArrowDown','ArrowLeft','ArrowRight'].includes(event.key) || handle.editable===false || state.gesture || state.finalizing || state.pending) return;
    const axis=event.key==='ArrowLeft'||event.key==='ArrowRight'?0:1;
    if(handle.section==='backface' && handle.direction?.[axis]===0) return;
    event.preventDefault();
    const source=copy(current()),base=revision(),step=(event.shiftKey?5:event.ctrlKey?0.1:1);
    const position=handle.position.slice();position[event.key==='ArrowLeft'||event.key==='ArrowRight'?0:1]+=(event.key==='ArrowLeft'||event.key==='ArrowDown'?-1:1)*step;
    const gesture={source,identity:state.scene.wall_identity,handle,position,angular:handle.kind==='tangent'&&event.altKey,
      backface_context:handle.section==='backface'?copy(state.scene.backface_context):undefined};
    if(handle.kind==='nose_radius') gesture.parameter_delta=(event.key==='ArrowDown'||event.key==='ArrowLeft'?-1:1)*step;
    reveal(handle,gesture.angular);
    try {const packet=await request(body(gesture));commit(packet.config,base,source);} catch(error) {status(error.message,true);}
  }
  function history(redo) {
    if(state.gesture || state.finalizing || state.pending || !current()) return;
    const from=redo?state.redo:state.undo,to=redo?state.undo:state.redo;if(!from.length) return;
    const changes=from.pop();to.push(changes);commit(patch(current(),changes,redo),revision(),current(),false);
  }
  window.__impellerMeridionalUpdate=function(scene) {if(!scene) return;state.scene=scene;if(state.pending && scene.revision>=state.pendingRevision) {state.pending=false;window.__impellerPreviewFields?.(null,{accepted:true});}if(!state.gesture && !state.finalizing) state.preview=null;draw();};
  window.__impellerMeridionalState=state;
  window.addEventListener('impeller-geometry-ready',()=>{if(window.__impellerPendingMeridional) window.__impellerMeridionalUpdate(window.__impellerPendingMeridional);else draw();});
  const observer=new MutationObserver(()=>{if(!state.plot && ensure()) draw();});
  observer.observe(document.documentElement,{childList:true,subtree:true});
  window.addEventListener('blur',()=>cancel({}));
  window.addEventListener('impeller-metal-angle-rejected',()=>{state.pending=false;state.preview=null;restore();draw();});
  window.addEventListener('keydown',event=>{if(event.key==='Escape' && state.gesture){event.preventDefault();cancel({});}});
})();
