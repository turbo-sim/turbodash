/* Client draft transactions are synchronous. Plots follow the latest draft;
 * the independent 3D preview follows the latest accepted plots. */
(function () {
  'use strict';
  const clone = value => JSON.parse(JSON.stringify(value));
  function coordinateFigure(figure, kind) {
    if(!figure) return window.dash_clientside.no_update;
    const kinds={
      m_prime:{label:'m′',title:'Conformal distance m′ = ∫ dm/r [−]'},
      m:{label:'m [mm]',title:'Meridional distance m from LE [mm]'},
      m_prime_normalized:{label:'m′/m′tot',title:'Normalized conformal distance m′/m′tot [−]'},
      m_normalized:{label:'m/mtot',title:'Normalized meridional distance m/mtot [−]'}
    };
    kind=Object.hasOwn(kinds,kind) ? kind:'m_prime_normalized';
    const result=clone(figure), selected=window.__impellerProfileSection || 'hub';
    for(const trace of result.data || []) {
      if(!trace.meta?.coordinates?.[kind]) continue;
      trace.x=trace.meta.coordinates[kind];trace.meta.x_kind=kind;
      if(trace.meta.kind==='profile' && trace.meta.section)
        trace.visible=trace.meta.section.toLowerCase()===selected;
      const label=kinds[kind].label;
      const quantity=trace.meta.kind==='angle' ? 'β=%{y:.3f}°'
        : trace.meta.kind==='thickness' ? 't=%{y:.4f} mm':'θ=%{y:.4f} rad';
      trace.hovertemplate=(trace.name || '')+'<br>'+label+'=%{x:.4f}<br>'+quantity+'<extra></extra>';
    }
    result.layout ||= {};
    result.layout.xaxis ||= {};
    result.layout.xaxis.title={text:kinds[kind].title};
    result.layout.meta={...(result.layout.meta || {}),coordinate_kind:kind};
    result.layout.uirevision=(figure.layout?.uirevision || 'impeller')+'-'+kind;
    if(result.layout.meta.coordinate_equal_scale) {
      result.layout.yaxis ||= {};
      result.layout.uirevision+='-'+selected;
      result.layout.yaxis.scaleanchor=kind==='m_prime' ? 'x':null;
      result.layout.yaxis.scaleratio=1;
    }
    return result;
  }
  function get(config, path) {
    if(path==='dimensions.hub_outlet_axial_position') {
      if(config.dimensions.axial_length===null) return null;
      return config.dimensions.axial_length+0.5*dimension(config,'outlet_width')
        *Math.sin(dimension(config,'outlet_flow_angle_deg')*Math.PI/180);
    }
    return path.split('.').reduce((value, key) => Array.isArray(value)
      ? value[Number(key)<0 ? value.length+Number(key) : Number(key)] : value[key], config);
  }
  function dimension(config,name) {
    const value=config.dimensions[name];
    return Number.isFinite(value) ? value : window.__impellerAccepted?.config.dimensions[name];
  }
  function put(config, path, value) {
    const d=config.dimensions;
    if(path==='dimensions.hub_outlet_axial_position') {
      d.axial_length=value===null ? null : value-0.5*dimension(config,'outlet_width')
        *Math.sin(dimension(config,'outlet_flow_angle_deg')*Math.PI/180);
      return;
    }
    if(path==='dimensions.outlet_width' && value!==null) {
      const change=value-dimension(config,'outlet_width');
      const angle=dimension(config,'outlet_flow_angle_deg')*Math.PI/180;
      if(d.axial_length!==null) d.axial_length-=0.5*change*Math.sin(angle);
      if(d.outlet_radius!==null) d.outlet_radius+=0.5*change*Math.cos(angle);
    }
    if(path==='dimensions.outlet_flow_angle_deg' && value!==null) {
      const oldAngle=dimension(config,'outlet_flow_angle_deg')*Math.PI/180;
      const newAngle=value*Math.PI/180,width=dimension(config,'outlet_width');
      if(d.axial_length!==null) d.axial_length+=0.5*width*(Math.sin(oldAngle)-Math.sin(newAngle));
      if(d.outlet_radius!==null) d.outlet_radius+=0.5*width*(Math.cos(newAngle)-Math.cos(oldAngle));
    }
    const keys=path.split('.'),key=keys.pop();
    const parent=keys.length ? get(config, keys.join('.')) : config;
    parent[Array.isArray(parent) && Number(key)<0 ? parent.length+Number(key) : key]=value;
  }
  function display(config,path,spec) {
    let value=get(config,path);
    if(value===null && /^(hub|shroud)\.(inlet|outlet)_angle_deg$/.test(path))
      value=config.dimensions[path.includes('.inlet_') ? 'inlet_flow_angle_deg':'outlet_flow_angle_deg'];
    return value===null ? null : value*spec.scale;
  }
  const help = {
    trailing_edge:'Zero rake aligns the trailing edges. The original turning laws are retained; leading-edge lean is an outcome.',
    free:'Leading-edge stacking and turning laws are prescribed. Exit rake is an outcome.'
  };
  const familyOf = config => config.meridional_family || 'smooth_bezier';
  const wallKey = config => JSON.stringify({meridional_family:familyOf(config),dimensions:config.dimensions,
    hub:config.hub,shroud:config.shroud,
    control_point_displacements:config.control_point_displacements || {},disk:config.disk || {}});
  const disabled = (config,path) => (path==='rake.angle_deg' && config.rake.mode==='free')
    || (path==='sections.-1.stacking_offset_deg' && config.rake.mode==='trailing_edge')
    || (path==='disk.bore_radius_m' && config.disk?.nose_length_m>0)
    || (path==='disk.nose_length_m' && config.disk?.bore_radius_m>0);
  const fieldKey = id => id.type+'|'+id.path;
  function fieldTriggers(dc,fallback) {
    const ids=[];
    for(const event of dc.callback_context.triggered || []) {
      const property=event.prop_id || '',end=property.lastIndexOf('.');
      if(end<0 || property.slice(end+1)!=='value') continue;
      try {
        const id=JSON.parse(property.slice(0,end));
        if(id && ['impeller-number','impeller-slider'].includes(id.type)) ids.push(id);
      } catch (_) { /* Fixed controls are handled by their own transaction branch. */ }
    }
    return ids.length ? ids:[fallback];
  }
  function sliderMaximum(config,path,spec,value) {
    if(!/^(hub|shroud)\.(inlet|outlet)_tangent_length_m$/.test(path))
      return Math.max(spec.max,value ?? spec.max);
    // This is an absolute handle distance in display millimetres. Its travel
    // bound depends only on diameter and never on the tangent angle.
    return Math.max(value ?? spec.max,4000*Math.abs(config.dimensions.outlet_radius));
  }
  // A controlled slider may round a supplied value to its step when its range
  // changes. Such notifications must not change a precise independent input.
  // The next actual interaction explicitly releases this synchronization guard.
  window.__impellerSliderIntent = function(id) {
    if(id?.type==='impeller-slider') delete (window.__impellerSynchronizedSliders ||= {})[fieldKey(id)];
  };
  if(typeof document!=='undefined') {
    const intent=event=>{
      for(let node=event.target;node;node=node.parentElement) {
        if(!node.id || node.id[0]!=='{') continue;
        try {window.__impellerSliderIntent(JSON.parse(node.id));} catch (_) {}
      }
    };
    document.addEventListener('pointerdown',intent,true);
    document.addEventListener('keydown',intent,true);
  }
  function syncControls(previous,next,specs,numberIds,sliderIds,numbers,sliders,triggered,bulk,forcedValues) {
    const dc=window.dash_clientside, views=window.__impellerControlViews ||= {};
    const pending=window.__impellerSynchronizedInputs ||= {};
    const sliderIndex=Object.fromEntries(sliderIds.map((id,index)=>[id.path,index]));
    for(let index=0;index<numberIds.length;index++) {
      const id=numberIds[index],path=id.path,spec=specs[path],si=sliderIndex[path];
      const before=display(previous,path,spec),value=display(next,path,spec);
      const view=views[path] ||= {min:Math.min(spec.min,before ?? spec.min),
        max:sliderMaximum(previous,path,spec,before),disabled:disabled(previous,path)};
      const numberProps={},sliderProps={};
      if(bulk || before!==value || forcedValues.has(path)) {
        if(bulk || (numbers[index]!==value && !triggered.has(fieldKey(id))))
          numberProps.value=value;
        // A cleared numerical input is an invalid draft; retain the previous
        // slider position until another finite value is committed.
        if(value!==null && (bulk || (sliders[si]!==value && !triggered.has(fieldKey(sliderIds[si])))))
          sliderProps.value=value;
      }
      if(value!==null) {
        const minimum=Math.min(spec.min,value),maximum=sliderMaximum(next,path,spec,value);
        if(view.min!==minimum) sliderProps.min=minimum;
        if(view.max!==maximum) sliderProps.max=maximum;
        if((view.min!==minimum || view.max!==maximum)
          && /^(hub|shroud)\.(inlet|outlet)_tangent_length_m$/.test(path)) sliderProps.value=value;
        view.min=minimum;view.max=maximum;
      }
      const blocked=disabled(next,path);
      if(view.disabled!==blocked) {numberProps.disabled=blocked;sliderProps.disabled=blocked;}
      view.disabled=blocked;
      if(Object.keys(numberProps).length) {
        if('value' in numberProps) pending[fieldKey(id)]=numberProps.value;
        dc.set_props(id,numberProps);
      }
      if(Object.keys(sliderProps).length) {
        if(/^(hub|shroud)\.(inlet|outlet)_tangent_length_m$/.test(path)
          && ('value' in sliderProps || 'min' in sliderProps || 'max' in sliderProps))
          (window.__impellerSynchronizedSliders ||= {})[fieldKey(sliderIds[si])]=value;
        if('value' in sliderProps) pending[fieldKey(sliderIds[si])]=sliderProps.value;
        dc.set_props(sliderIds[si],sliderProps);
      }
    }
  }
  function syncFamilyControls(config, reset=false) {
    const family=familyOf(config), dc=window.dash_clientside;
    if(reset) window.__impellerFamilySequence=(window.__impellerFamilySequence || 0)+1;
    for(const wall of ['hub','shroud']) {
      dc.set_props('impeller-'+wall+'-wall-controls',{style:{display:family==='ellipse' ? 'none':'block'}});
      dc.set_props('impeller-'+wall+'-bow-controls',{style:{display:family==='smooth_bezier' ? 'block':'none'}});
    }
    if(window.__impellerFamilyView!==family) dc.set_props('impeller-meridional-family',{value:family});
    window.__impellerFamilyView=family;
  }
  // Preview values are painted without publishing Dash input properties. This
  // keeps the authoritative draft and all downstream callbacks unchanged until
  // the gesture commits. Python supplies both values and slider limits.
  let wallFieldPreview = null;
  window.__impellerPreviewFields = function(packet, options = {}) {
    if(typeof document==='undefined') return;
    if(!packet) {
      if(wallFieldPreview && options.disposed && options.restore?.control_values) {
        // A new scene supplies authoritative Python values. Old preview paint
        // must not survive a session replacement or overwrite the new draft.
        window.__impellerPreviewFields(options.restore);
        wallFieldPreview=null;
        return;
      }
      if(wallFieldPreview && !options.accepted) {
        for(const [node, snapshot] of wallFieldPreview.nodes) {
          if(!node.isConnected) continue;
          if(snapshot.value!==undefined) node.value=snapshot.value;
          if(snapshot.left!==undefined) node.style.left=snapshot.left;
          if(snapshot.width!==undefined) node.style.width=snapshot.width;
          for(const [name,value] of Object.entries(snapshot.attributes || {})) {
            if(value===null) node.removeAttribute(name); else node.setAttribute(name,value);
          }
        }
      }
      wallFieldPreview=null;
      return;
    }
    wallFieldPreview ||= {nodes:new Map()};
    const remember=(node,snapshot)=>{
      if(node && !wallFieldPreview.nodes.has(node)) wallFieldPreview.nodes.set(node,snapshot);
    };
    for(const [path,value] of Object.entries(packet.control_values || {})) {
      const number=document.getElementById(JSON.stringify({path,type:'impeller-number'}));
      if(number) {
        remember(number,{value:number.value});
        number.value=value===null ? '':String(value);
      }
      const slider=document.getElementById(JSON.stringify({path,type:'impeller-slider'}));
      const handle=slider?.querySelector('[role="slider"]'),track=slider?.querySelector('.rc-slider-track');
      const limits=packet.control_limits?.[path];
      if(!handle || !limits || !Number.isFinite(value)) continue;
      remember(handle,{left:handle.style.left,attributes:Object.fromEntries(
        ['aria-valuenow','aria-valuemin','aria-valuemax'].map(name=>[name,handle.getAttribute(name)]))});
      const range=limits.max-limits.min;
      const percent=range>0 ? Math.max(0,Math.min(100,100*(value-limits.min)/range)):0;
      handle.style.left=percent+'%';
      handle.setAttribute('aria-valuenow',value);
      handle.setAttribute('aria-valuemin',limits.min);handle.setAttribute('aria-valuemax',limits.max);
      if(track) {remember(track,{width:track.style.width});track.style.width=percent+'%';}
    }
  };

  function previewStatus(message) {
    if(typeof document==='undefined') return;
    const frame=document.getElementById('impeller-3d-frame');
    const status=frame?.contentDocument?.getElementById('viewer-status');
    if(status) status.textContent=message;
  }
  window.dash_clientside = Object.assign({}, window.dash_clientside, {
    impeller: {
      coordinates: function(profiles,angles,thickness,section) {
        const next={profiles,angles,thickness}, previous=window.__impellerCoordinates || {};
        const previousSection=window.__impellerProfileSection || 'hub';
        window.__impellerProfileSection=section==='shroud' ? 'shroud':'hub';
        window.__impellerCoordinates=next;
        for(const key of ['profiles','angles','thickness']) {
          const figure=window.__impellerFigures?.[key];
          if(figure && (previous[key]!==next[key]
            || (key==='profiles' && previousSection!==window.__impellerProfileSection))) window.dash_clientside.set_props(
            key==='profiles' ? 'impeller-profile-plot':'impeller-'+key.replace('angles','angle')+'-plot',
            {figure:coordinateFigure(figure,next[key])});
        }
        return {...next,section:window.__impellerProfileSection};
      },
      selectFamily: function(family) {
        const dc=window.dash_clientside;
        if(!['ellipse','cubic_bezier','smooth_bezier'].includes(family)) return dc.no_update;
        const current=window.__impellerDraftState?.config || window.__impellerAccepted?.config;
        if(current && familyOf(current)===family) return dc.no_update;
        const sequence=(window.__impellerFamilySequence || 0)+1;
        window.__impellerFamilySequence=sequence;
        dc.set_props('impeller-config-replacement',{data:{family_change:family,family_sequence:sequence}});
        return {family,sequence};
      },
      selectSection: function(section) {
        const dc=window.dash_clientside;
        dc.set_props('impeller-hub-controls',{style:{display:section==='shroud' ? 'none':'block'}});
        dc.set_props('impeller-shroud-controls',{style:{display:section==='shroud' ? 'block':'none'}});
        return section;
      },
      edit: function(numbers,sliders,mode,interpolation,reset,replacement,
                     draft,revision,baseline,specs,numberIds,sliderIds,wallRevision) {
        const dc=window.dash_clientside, unchanged=Array(3).fill(dc.no_update);
        const triggered=dc.callback_context.triggered_id;
        if(!triggered) return unchanged;
        // set_props can queue counterpart notifications before Dash's State
        // catches up. Keep the newest synchronous transaction authoritative.
        const local=window.__impellerDraftState;
        if(local && local.revision>(revision || 0)) {
          draft=local.config;revision=local.revision;wallRevision=local.wallRevision;
        }
        let next=clone(draft), notice=dc.no_update,bulk=false,forceWall=false;
        const edited=new Set(),forcedValues=new Set();
        if(typeof triggered==='object' || triggered==='impeller-rake-mode'
          || triggered==='impeller-angle-interpolation') {
          const pending=window.__impellerSynchronizedInputs ||= {};
          for(const field of fieldTriggers(dc,triggered)) {
            const ids=field.type==='impeller-number' ? numberIds:sliderIds;
            const values=field.type==='impeller-number' ? numbers:sliders;
            const index=ids.findIndex(id=>id.path===field.path);
            if(index<0 || !specs[field.path]) continue;
            const value=values[index],key=fieldKey(field);
            const synchronizedSliders=window.__impellerSynchronizedSliders || {};
            if(field.type==='impeller-slider' && Object.hasOwn(synchronizedSliders,key)) {
              delete pending[key];
              continue;
            }
            if(Object.prototype.hasOwnProperty.call(pending,key)) {
              const synchronized=pending[key];delete pending[key];
              if(value===synchronized) continue;
            }
            if(/^(hub|shroud)\./.test(field.path)
              && (familyOf(next)==='ellipse' || (field.path.endsWith('.bow') && familyOf(next)!=='smooth_bezier'))) continue;
            edited.add(key);
            if(display(next,field.path,specs[field.path])!==value)
              put(next,field.path,value===null ? null : value/specs[field.path].scale);
          }
          const fixed=new Set((dc.callback_context.triggered || []).map(event=>
            event.prop_id.slice(0,event.prop_id.lastIndexOf('.'))));
          if((triggered==='impeller-rake-mode' || fixed.has('impeller-rake-mode'))
            && next.rake.mode!==mode) {
            next.rake.mode=mode;
            if(mode==='free') {
              next.rake.angle_deg=0;next.rake.reference_azimuth_deg=null;
              forcedValues.add('rake.angle_deg');
              edited.delete('impeller-number|rake.angle_deg');
              edited.delete('impeller-slider|rake.angle_deg');
            }
          }
          if(triggered==='impeller-angle-interpolation' || fixed.has('impeller-angle-interpolation'))
            for(const section of next.sections) section.camberline.interpolation=interpolation;
        } else if(triggered==='impeller-reset') {
          next=clone(baseline);bulk=true;forceWall=true;
          notice='Example restored, including the original wall control points.';
        } else if(triggered==='impeller-config-replacement') {
          if(!replacement) return unchanged;
          if(replacement.family_change) {
            if(!['ellipse','cubic_bezier','smooth_bezier'].includes(replacement.family_change)) return unchanged;
            if(Number.isInteger(replacement.family_sequence)
              && replacement.family_sequence<(window.__impellerFamilySequence || 0)) return unchanged;
            if(familyOf(next)===replacement.family_change) return unchanged;
            next.meridional_family=replacement.family_change;
            forceWall=true;
          } else {
            if(replacement.base_revision!==revision) {
              if(replacement.native_wall_commit) {
                if(wallKey(draft)===replacement.source_wall_key) dc.set_props('impeller-wall-retry',{data:{
                  native_session:replacement.native_session,identity:replacement.base_wall_identity,
                  config:draft,wall_revision:wallRevision || 0,nonce:Date.now()}});
                return unchanged;
              }
              dc.set_props('wall-notice',{children:'Inputs changed while this operation was being checked. Apply or load again.'});
              return unchanged;
            }
            if(replacement.error) {
              dc.set_props('impeller-error',{children:replacement.error});
              dc.set_props('wall-notice',{children:replacement.error});
              if(replacement.native_wall_commit) dc.set_props('impeller-wall-ack',{data:{
                native_session:replacement.native_session,serial:replacement.serial,error:replacement.error}});
              return unchanged;
            }
            next=clone(replacement.config);notice=replacement.notice;bulk=!replacement.native_wall_commit;
            forceWall=!!replacement.force_wall_refresh;
          }
        } else return unchanged;
        if(replacement?.native_wall_commit && triggered==='impeller-config-replacement') {
          const acknowledgement={native_session:replacement.native_session,
            serial:replacement.serial,identity:replacement.wall_identity,config:next,wall_revision:wallRevision || 0};
          // Finish the editor transaction before a parameter edit advances its
          // wall revision and mounts the regenerated engineering curves.
          window.__turbodashWallAcknowledge?.(acknowledgement);
          dc.set_props('impeller-wall-ack',{data:acknowledgement});
          if(JSON.stringify(next)===JSON.stringify(draft)) {
            if(notice!==dc.no_update) dc.set_props('wall-notice',{children:notice});
            return unchanged;
          }
        }
        if(JSON.stringify(next)===JSON.stringify(draft)
          && triggered!=='impeller-reset' && triggered!=='impeller-config-replacement') {
          if(notice!==dc.no_update) dc.set_props('wall-notice',{children:notice});
          return unchanged;
        }
        const currentRevision=(revision || 0)+1;
        const nativeCommit=triggered==='impeller-config-replacement' && replacement?.native_wall_commit;
        const changedWall=forceWall || (!nativeCommit && wallKey(next)!==wallKey(draft));
        const currentWallRevision=(wallRevision || 0)+(changedWall ? 1:0);
        window.__impellerDraftRevision=currentRevision;
        window.__impellerDraftState={config:next,revision:currentRevision,wallRevision:currentWallRevision};
        if(changedWall) window.__turbodashWallRevision=currentWallRevision;
        dc.set_props('impeller-status',{children:'Updating geometry…'});
        dc.set_props('impeller-error',{children:''});
        dc.set_props('impeller-yaml-download-button',{disabled:true});
        dc.set_props('impeller-stl-download-button',{disabled:true});
        dc.set_props('impeller-stl-status',{children:window.__impellerStlBusy
          ? 'Design changed. The in-progress STL will be discarded; export again when ready.'
          : 'Updating geometry before STL export…'});
        syncControls(draft,next,specs,numberIds,sliderIds,numbers,sliders,edited,bulk,forcedValues);
        syncFamilyControls(next,bulk);
        if(mode!==next.rake.mode) dc.set_props('impeller-rake-mode',{value:next.rake.mode});
        if(interpolation!==next.sections[0].camberline.interpolation)
          dc.set_props('impeller-angle-interpolation',{value:next.sections[0].camberline.interpolation});
        if(bulk || next.rake.mode!==draft.rake.mode)
          dc.set_props('impeller-stacking-help',{children:help[next.rake.mode]});
        if(notice!==dc.no_update) dc.set_props('wall-notice',{children:notice});
        return [next,currentRevision,changedWall ? currentWallRevision:dc.no_update];
      },
      accept: function(packet,revision) {
        const dc=window.dash_clientside,skip=Array(9).fill(dc.no_update);
        if(!packet || packet.revision!==revision
          || (window.__impellerDraftRevision!==undefined && packet.revision!==window.__impellerDraftRevision)) return skip;
        if(!packet.valid) {
          dc.set_props('impeller-stl-download-button',{disabled:true});
          if(!window.__impellerStlBusy) dc.set_props('impeller-stl-status',{
            children:'Fix the invalid inputs before exporting STL.'});
          return [dc.no_update,dc.no_update,dc.no_update,dc.no_update,dc.no_update,
            dc.no_update,'Invalid draft — showing last valid geometry',packet.error,true];
        }
        const accepted={config:packet.config,revision:packet.revision,fingerprint:packet.fingerprint};
        window.__impellerAccepted=accepted;
        if(packet.meridional) dc.set_props('impeller-wall-retry',{data:{accepted:true,
          config:packet.config,identity:packet.meridional.wall_identity,
          wall_revision:window.__turbodashWallRevision || 0,revision:packet.revision}});
        previewStatus('Updating 3D preview…');
        const blocked=!!window.__impellerWallPending || !!window.__impellerWallRejected;
        dc.set_props('impeller-stl-download-button',{disabled:!!window.__impellerStlBusy || blocked});
        if(!window.__impellerStlBusy) dc.set_props('impeller-stl-status',{
          children:'Full disk and blade row, fused into one solid. STL coordinates are millimetres.'});
        window.__impellerFigures=packet.figures;
        const coordinates=window.__impellerCoordinates || {};
        return [coordinateFigure(packet.figures.angles,coordinates.angles),
          coordinateFigure(packet.figures.thickness,coordinates.thickness),
          coordinateFigure(packet.figures.profiles,coordinates.profiles),packet.meridional,
          packet.metrics,accepted,window.__impellerWallPending ? 'Updating wall geometry…'
            : window.__impellerWallRejected ? 'Wall edit rejected — showing last valid geometry':'Geometry up to date',
          packet.warnings.join(' '),blocked];
      },
      requestPreview: function(accepted) {
        const dc=window.dash_clientside;
        if(!accepted) return dc.no_update;
        const latest=window.__impellerAccepted || accepted;
        if(accepted.revision!==latest.revision || accepted.fingerprint!==latest.fingerprint)
          return dc.no_update;
        const sequence=(window.__impellerPreviewSequence || 0)+1;
        window.__impellerPreviewSequence=sequence;
        // Let engineering graphs paint and coalesce brief editing bursts before
        // doing the independently bounded 3D preview work.
        return new Promise(resolve=>setTimeout(()=>{
          const current=window.__impellerAccepted || accepted;
          resolve(sequence===window.__impellerPreviewSequence
            && accepted.revision===current.revision && accepted.fingerprint===current.fingerprint
            ? accepted:dc.no_update);
        },100));
      },
      acceptPreview: function(packet,accepted) {
        const dc=window.dash_clientside,latest=window.__impellerAccepted || accepted;
        // Pending or invalid drafts retain the last accepted plots. Their
        // matching preview must be allowed to finish; newer accepted plots
        // alone supersede that preview generation.
        if(!packet || !latest || packet.revision!==latest.revision)
          return dc.no_update;
        if(!packet.valid) {
          previewStatus('Could not update the preview: '+packet.error);
          return dc.no_update;
        }
        if(packet.fingerprint!==latest.fingerprint || packet.viewer?.fingerprint!==latest.fingerprint)
          return dc.no_update;
        return packet.viewer;
      },
      requestStl: function(clicks,accepted,revision) {
        const dc=window.dash_clientside;
        if(!clicks || window.__impellerStlBusy) return dc.no_update;
        if(window.__impellerWallPending || window.__impellerWallRejected || !accepted || accepted.revision!==revision
          || (window.__impellerDraftRevision!==undefined && revision!==window.__impellerDraftRevision)) {
          dc.set_props('impeller-stl-status',{children:'Wait for a valid current geometry before exporting STL.'});
          return dc.no_update;
        }
        window.__impellerStlBusy=true;
        window.__impellerStlRequestId=clicks;
        dc.set_props('impeller-stl-download-button',{disabled:true,children:'Preparing STL…'});
        dc.set_props('impeller-stl-status',{children:'Fusing the disk and blades, then checking the saved solid…'});
        return {...clone(accepted),request_id:clicks};
      },
      completeStl: function(packet,accepted,revision) {
        const dc=window.dash_clientside;
        if(!packet || packet.request_id!==window.__impellerStlRequestId) return dc.no_update;
        window.__impellerStlBusy=false;
        const current=!window.__impellerWallPending && !window.__impellerWallRejected && accepted && accepted.revision===revision
          && (window.__impellerDraftRevision===undefined || revision===window.__impellerDraftRevision);
        dc.set_props('impeller-stl-download-button',{disabled:!current,children:'Download full STL'});
        if(!current || packet.revision!==revision || packet.fingerprint!==accepted.fingerprint) {
          dc.set_props('impeller-stl-status',{children:'Design changed during export. The old STL was discarded; download the current design again.'});
          return dc.no_update;
        }
        if(!packet.valid) {
          dc.set_props('impeller-stl-status',{children:'STL export failed: '+packet.error});
          return dc.no_update;
        }
        const size=packet.dimensions_mm.map(value=>Number(value).toFixed(2)).join(' × ');
        dc.set_props('impeller-stl-status',{children:'STL ready · '+size+' mm · one fused solid. Check printer fit and supports in your slicer.'});
        return packet.download;
      }
    }
  });
}());
