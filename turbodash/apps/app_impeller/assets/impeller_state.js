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
    return path.split('.').reduce((value, key) => Array.isArray(value)
      ? value[Number(key)<0 ? value.length+Number(key) : Number(key)] : value[key], config);
  }
  function put(config, path, value) {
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
  const wallKey = config => JSON.stringify({dimensions:config.dimensions,
    hub:config.hub,shroud:config.shroud,
    control_point_displacements:config.control_point_displacements || {}});
  const disabled = (config,path) => (path==='rake.angle_deg' && config.rake.mode==='free')
    || (path==='sections.-1.stacking_offset_deg' && config.rake.mode==='trailing_edge')
    || (path==='disk.bore_radius_m' && config.disk?.nose_length_m>0);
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
  function syncControls(previous,next,specs,numberIds,sliderIds,numbers,sliders,triggered,bulk,forcedValues) {
    const dc=window.dash_clientside, views=window.__impellerControlViews ||= {};
    const pending=window.__impellerSynchronizedInputs ||= {};
    const sliderIndex=Object.fromEntries(sliderIds.map((id,index)=>[id.path,index]));
    for(let index=0;index<numberIds.length;index++) {
      const id=numberIds[index],path=id.path,spec=specs[path],si=sliderIndex[path];
      const before=display(previous,path,spec),value=display(next,path,spec);
      const view=views[path] ||= {min:Math.min(spec.min,before ?? spec.min),
        max:Math.max(spec.max,before ?? spec.max),disabled:disabled(previous,path)};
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
        const minimum=Math.min(spec.min,value),maximum=Math.max(spec.max,value);
        if(view.min!==minimum) sliderProps.min=minimum;
        if(view.max!==maximum) sliderProps.max=maximum;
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
        if('value' in sliderProps) pending[fieldKey(sliderIds[si])]=sliderProps.value;
        dc.set_props(sliderIds[si],sliderProps);
      }
    }
  }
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
            if(Object.prototype.hasOwnProperty.call(pending,key)) {
              const synchronized=pending[key];delete pending[key];
              if(value===synchronized) continue;
            }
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
        } else return unchanged;
        if(replacement?.native_wall_commit && triggered==='impeller-config-replacement') {
          dc.set_props('impeller-wall-ack',{data:{native_session:replacement.native_session,
            serial:replacement.serial,identity:replacement.wall_identity,config:next,wall_revision:wallRevision || 0}});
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
