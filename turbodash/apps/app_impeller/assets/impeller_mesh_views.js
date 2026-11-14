(function () {
  "use strict";
  const note = "Generate a mesh for the current geometry and mesh settings.";
  function emptyScene() {
    return {kind:"mesh",empty:true,curves:[],patches:[],showLegend:false,xLabel:"",yLabel:""};
  }
  const native=window.__impellerMeshPlots={plots:{},scenes:{},versions:{profile:0,meridional:0},keys:{},observed:new WeakSet()};
  function draw(kind) {
    const scene=native.scenes[kind],host=document.getElementById('impeller-mesh-'+kind);
    if(!scene || !host)return;
    let plot=native.plots[kind];
    host.classList.toggle('impeller-mesh-empty',!!scene.empty);
    host.setAttribute('aria-label',scene.empty?note:(kind==='profile'?'Reference mesh in blade coordinates':'Meridional mesh projection'));
    host.dataset.meshFingerprint=scene.empty?'':scene.fingerprint||'';
    // An unused mesh tab needs no extra WebGL contexts. Existing canvases keep
    // their camera and receive pending data, uploading when they become visible.
    if(!plot && (scene.empty || host.clientWidth<1))return;
    if(!window.ImpellerGeometryPlot)return;
    if(!plot || plot.host!==host)plot=native.plots[kind]=new window.ImpellerGeometryPlot(host,{
      kind:'mesh-'+kind,label:kind==='profile'?'Reference mesh in blade coordinates':'Meridional mesh projection'
    });
    // Coordinate changes need a new fit. New/current packets in the same chart
    // retain the user's zoom and pan, including after a stale view is cleared.
    if(!scene.empty && plot.meshCoordinate!==scene.coordinate){plot.bounds=null;plot.meshCoordinate=scene.coordinate;}
    const dataKey=scene.empty?null:(scene._mesh_key||scene);
    if(plot.meshDataKey===dataKey)return;
    plot.meshDataKey=dataKey;
    plot.setData({...scene,showLegend:false});
  }
  function mount() {
    for(const kind of ['profile','meridional']){
      const host=document.getElementById('impeller-mesh-'+kind);
      if(host && native.resizeObserver && !native.observed.has(host)){native.observed.add(host);native.resizeObserver.observe(host);}
      if(!native.plots[kind]?.host?.isConnected)draw(kind);
    }
  }
  function init() {
    native.resizeObserver=new ResizeObserver(()=>mount());
    window.addEventListener('impeller-geometry-ready',()=>{for(const kind of ['profile','meridional'])draw(kind);});
    new MutationObserver(mount).observe(document.body,{childList:true,subtree:true});
    mount();
  }
  function current(packet, handle, ready, accepted, revision, values) {
    const latest = window.__impellerAccepted || accepted;
    return packet && handle && ready && latest && latest.revision === revision
      && !window.__impellerWallPending && !window.__impellerWallRejected
      && (window.__impellerDraftRevision === undefined || window.__impellerDraftRevision === revision)
      && packet.revision === revision
      && packet.geometry_fingerprint === latest.fingerprint
      && handle.geometry_fingerprint === latest.fingerprint
      && (packet.job_id ?? null) === (handle.id ?? null)
      && packet.job_fingerprint === handle.fingerprint
      && JSON.stringify(packet.option_values) === JSON.stringify(values);
  }
  window.dash_clientside = Object.assign({}, window.dash_clientside, {
    impellerMeshViews: {
      plots: function (packet, handle, ready, accepted, revision, coordinate, ...values) {
        const [profile, meridional, message, summary] = values.splice(-4);
        const valid=current(packet, handle, ready, accepted, revision, values)
          && packet.coordinate===coordinate && packet.profile,skip=window.dash_clientside.no_update;
        const latest=window.__impellerAccepted||accepted,signature=JSON.stringify(values);
        const coherent=handle&&ready&&latest?.revision===revision&&handle.geometry_fingerprint===latest.fingerprint
          && !window.__impellerWallPending&&!window.__impellerWallRejected
          && (window.__impellerDraftRevision===undefined||window.__impellerDraftRevision===revision);
        const stillCurrent=(scene,kind)=>coherent&&!scene?.empty&&scene?.view_revision===revision
          && scene.fingerprint===latest.fingerprint&&scene._mesh_option_signature===signature
          && (kind!=='profile'||scene.coordinate===coordinate)
          && scene._mesh_key===JSON.stringify([handle.id??null,handle.fingerprint,revision,scene.coordinate,scene.data_revision??null]);
        const scenes=['profile','meridional'].map((kind,index)=>{
          const previous=index===0?profile:meridional,scene=valid?packet[kind]:null;
          if(valid&&stillCurrent(previous,kind)&&Number(previous.data_revision||0)>Number(scene?.data_revision||0))return skip;
          // A delayed earlier job may arrive after the new job is displayed.
          // Retain a view already proven current rather than clearing it.
          if(!valid&&stillCurrent(previous,kind))return skip;
          const key=scene&&!scene.empty?JSON.stringify([packet.job_id??null,packet.job_fingerprint,revision,scene.coordinate,scene.data_revision??null]):null;
          if(native.keys[kind]!==key){native.keys[kind]=key;native.versions[kind]++;}
          if(key===null)return previous?.empty?skip:{...emptyScene(),_mesh_generation:native.versions[kind]};
          // Reference artifacts are immutable for a job. Progress polls only
          // update status/summary, without copying or uploading their cells again.
          if(previous?._mesh_key===key && previous._mesh_generation===native.versions[kind])return skip;
          return {...scene,view_revision:revision,_mesh_key:key,_mesh_generation:native.versions[kind],_mesh_option_signature:signature};
        });
        if (!valid) {
          if(scenes.every(value=>value===skip))return [...scenes,skip,skip];
          return [...scenes,message === "" ? skip : "",summary === "" ? skip : ""];
        }
        if(stillCurrent(meridional,'meridional')&&Number(meridional.data_revision||0)>Number(packet.meridional?.data_revision||0))return [...scenes,skip,skip];
        return [...scenes,packet.message===message?skip:packet.message||"",packet.summary===summary?skip:packet.summary||""];
      },
      renderMeshPlots: function(profile,meridional) {
        for(const [kind,data]of [['profile',profile],['meridional',meridional]]){
          if(data?._mesh_generation!==undefined && data._mesh_generation!==native.versions[kind])continue;
          const accepted=window.__impellerAccepted;
          const stale=!data?.empty && data?.view_revision!==undefined && accepted && (
            data.view_revision!==accepted.revision || data.fingerprint!==accepted.fingerprint
            || (window.__impellerDraftRevision!==undefined&&window.__impellerDraftRevision!==accepted.revision)
            || window.__impellerWallPending || window.__impellerWallRejected);
          native.scenes[kind]=stale?emptyScene():data;draw(kind);
        }
        return {fingerprint:profile?.fingerprint||null,coordinate:profile?.coordinate||null,empty:!!profile?.empty};
      },
      inspection: function (packet, handle, ready, accepted, revision,
                            mode, metric, axis, fraction, layer, count, threshold, ...values) {
        const [previous, message] = values.splice(-2);
        if (!current(packet, handle, ready, accepted, revision, values)
            || JSON.stringify(packet.inspection_options) !== JSON.stringify([mode, metric, axis, fraction, layer, count, threshold])
            || !packet.viewer) {
          const skip = window.dash_clientside.no_update;
          const empty = previous?.key === "impeller-mesh-unavailable"
            && !previous.rows?.length && !previous.inspection && !previous.quality;
          return [empty ? skip : {key: "impeller-mesh-unavailable", rows: [], inspection: null, quality: null, note: note, copy_limit: 1},
            message === "" ? skip : ""];
        }
        return [packet.viewer, packet.message || ""];
      }
    }
  });
  if(typeof document!=='undefined'){
    if(document.readyState==='loading')document.addEventListener('DOMContentLoaded',init);else init();
  }
})();
