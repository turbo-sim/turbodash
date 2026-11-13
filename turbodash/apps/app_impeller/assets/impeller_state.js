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
    if(path==='disk.backface_center_depth_m') return Object.hasOwn(config.disk || {},'backface_center_depth_m')
      ? config.disk.backface_center_depth_m : config.disk?.back_thickness_m ?? Math.max(config.dimensions.outlet_width,.05*config.dimensions.outlet_radius);
    if(path==='disk.backface_transition_radius_m') return Object.hasOwn(config.disk || {},'backface_transition_radius_m')
      ? config.disk.backface_transition_radius_m : .5*config.dimensions.outlet_radius;
    if(path==='construction.splitter_length_fraction') return config.construction?.splitter_length_fraction ?? .7;
    if(path==='disk.nose_tip_radius_m' && config.disk?.nose_tip_radius_m==null)
      return window.__impellerNoseTipRadius ?? null;
    if(path==='dimensions.hub_outlet_axial_position') {
      if(config.dimensions.axial_length===null) return null;
      return config.dimensions.axial_length+0.5*dimension(config,'outlet_width')
        *Math.sin(dimension(config,'outlet_flow_angle_deg')*Math.PI/180);
    }
    if(path.startsWith('sections.') && path.includes('.thickness.') && path.endsWith('_m')) {
      const parts=path.split('.'),section=config.sections[Number(parts[1])<0 ? config.sections.length+Number(parts[1]):Number(parts[1])];
      if(section?.thickness?.specification==='normalized') return section.thickness[parts[3].slice(0,-2)+'_ratio'];
    }
    return path.split('.').reduce((value, key) => Array.isArray(value)
      ? value[Number(key)<0 ? value.length+Number(key) : Number(key)] : value[key], config);
  }
  function dimension(config,name) {
    const value=config.dimensions[name];
    return Number.isFinite(value) ? value : window.__impellerAccepted?.config.dimensions[name];
  }
  function put(config, path, value) {
    if(['disk.back_thickness_m','disk.backface_center_depth_m','disk.backface_transition_radius_m'].includes(path)) {
      const settings=config.disk ||= {};
      if(!Object.hasOwn(settings,'backface_center_depth_m')) settings.backface_center_depth_m=get(config,'disk.backface_center_depth_m');
      if(!Object.hasOwn(settings,'backface_transition_radius_m')) settings.backface_transition_radius_m=get(config,'disk.backface_transition_radius_m');
      settings[path.split('.')[1]]=value;
      return;
    }
    if(path==='construction.splitter_length_fraction') {
      (config.construction ||= {shrouded:true,splitters:false}).splitter_length_fraction=value;
      return;
    }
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
    if(path.startsWith('sections.') && path.includes('.thickness.') && path.endsWith('_m')) {
      const parts=path.split('.'),section=config.sections[Number(parts[1])<0 ? config.sections.length+Number(parts[1]):Number(parts[1])];
      if(section?.thickness?.specification==='normalized') {section.thickness[parts[3].slice(0,-2)+'_ratio']=value;return;}
    }
    const keys=path.split('.'),key=keys.pop();
    const parent=keys.length ? get(config, keys.join('.')) : config;
    parent[Array.isArray(parent) && Number(key)<0 ? parent.length+Number(key) : key]=value;
  }
  function display(config,path,spec) {
    let value=get(config,path);
    if(value===null && /^(hub|shroud)\.(inlet|outlet)_angle_deg$/.test(path))
      value=config.dimensions[path.includes('.inlet_') ? 'inlet_flow_angle_deg':'outlet_flow_angle_deg'];
    return value==null ? null : value*displayScale(config,path,spec);
  }
  const help = {
    trailing_edge:'Zero rake aligns the trailing edges. The original turning laws are retained; leading-edge lean is an outcome.',
    free:'Leading-edge stacking and turning laws are prescribed. Exit rake is an outcome.'
  };
  const familyOf = config => config.meridional_family || 'smooth_bezier';
  const activeSection = () => window.__impellerSection==='shroud' ? 'shroud':'hub';
  const sectionControl = (config,section=activeSection()) => config.sections?.[section==='shroud' ? config.sections.length-1:0];
  const sectionOfPath = path => path.startsWith('sections.-1.') ? 'shroud':'hub';
  const angleFamilyOf = (config,section) => sectionControl(config,section)?.camberline?.family || 'turning';
  const thicknessFamilyOf = (config,section) => sectionControl(config,section)?.thickness?.family || 'denton';
  function familyPolicy() {
    return window.__impellerFamilyPolicy ||= {independent:{},pendingShared:{},choices:{},generation:{},opened:{},views:{}};
  }
  function actualMixedFamilies(config,kind) {
    const group=kind==='angle' ? 'camberline':'thickness',fallback=kind==='angle' ? 'turning':'denton';
    const choices=(config.sections || []).map(section=>{
      const parameters=section[group] || {},family=parameters.family || fallback;
      return family+'|'+(kind==='angle' && family==='turning' ? parameters.interpolation || 'angle':'');
    });
    return new Set(choices).size>1;
  }
  function independentFamilies(config,kind) {
    const policy=familyPolicy(),mixed=actualMixedFamilies(config,kind);
    if(mixed && !policy.pendingShared[kind]) policy.independent[kind]=true;
    if(!Object.hasOwn(policy.independent,kind)) policy.independent[kind]=mixed;
    if(!mixed && policy.pendingShared[kind]) delete policy.pendingShared[kind];
    return policy.independent[kind];
  }
  function familySelectionNeeded(config,kind,value,section,shared) {
    if(kind==='specification') return (sectionControl(config,section)?.thickness?.specification || 'dimensional')!==value;
    if(kind==='edge') return thicknessFamilyOf(config,section)==='naca'
      && (sectionControl(config,section)?.thickness?.trailing_edge_shape || 'cut_off')!==value;
    const group=kind==='angle' ? 'camberline':'thickness',fallback=kind==='angle' ? 'turning':'denton';
    const controls=shared ? config.sections || []:[sectionControl(config,section)];
    const interpolation=sectionControl(config,section)?.camberline?.interpolation || 'angle';
    return controls.some(control=>{
      const parameters=control?.[group] || {};
      return (parameters.family || fallback)!==value ||
        (kind==='angle' && shared && value==='turning' && (parameters.interpolation || 'angle')!==interpolation);
    });
  }
  function selectedFamilyValue(config,kind) {
    const shared=!independentFamilies(config,kind),section=activeSection();
    const key=kind+':'+(shared ? 'all':section),policy=familyPolicy(),pending=policy.choices[key];
    if(pending && !familySelectionNeeded(config,kind,pending.value,pending.reference,shared)) delete policy.choices[key];
    return policy.choices[key]?.value || (kind==='angle' ? angleFamilyOf(config):thicknessFamilyOf(config));
  }
  function syncFamilyPolicy(config,kind) {
    const policy=familyPolicy(),independent=independentFamilies(config,kind),dc=window.dash_clientside;
    const title=independent ? (activeSection()==='shroud' ? 'Shroud':'Hub'):'Shared';
    const label=title+' '+(kind==='angle' ? 'angle':'thickness')+' parametrization';
    if(policy.views[kind]!==independent) {
      dc.set_props('impeller-'+kind+'-mixed-families',{value:independent ? ['independent']:[]});
      policy.views[kind]=independent;
    }
    const labelKey=kind+':label';
    if(policy.views[labelKey]!==label) {
      dc.set_props('impeller-'+kind+'-family-label',{children:label});policy.views[labelKey]=label;
    }
    if(kind==='angle') dc.set_props('impeller-angle-interpolation-label',{children:title+' turning interpolation'});
    if(independent && !policy.opened[kind]) {
      dc.set_props('impeller-'+kind+'-family-advanced',{open:true});policy.opened[kind]=true;
    }
  }
  function resetFamilyPolicy(config) {
    const previous=familyPolicy(),generation={};
    for(const kind of ['angle','thickness']) generation[kind]=(previous.generation[kind] || 0)+1;
    window.__impellerFamilyPolicy={independent:{},pendingShared:{},choices:{},generation,opened:{},views:{}};
    for(const key of Object.keys(window.__impellerSectionOptionSequences || {})) window.__impellerSectionOptionSequences[key]++;
    for(const kind of ['angle','thickness']) {
      const mixed=actualMixedFamilies(config,kind);
      window.dash_clientside.set_props('impeller-'+kind+'-family-advanced',{open:mixed});
    }
  }
  function displayScale(config,path,spec) {
    return path.includes('.thickness.') && path.endsWith('_m')
      && sectionControl(config,sectionOfPath(path))?.thickness?.specification==='normalized' ? 1:spec.scale;
  }
  const thicknessKey = config => JSON.stringify((config.sections || []).map(section=>section.thickness));
  const thicknessDescriptions = {
    denton:'Modified Denton with independent shoulder thicknesses, edge rounding and fullness. Both rounded tips close to zero thickness.',
    naca:'Modified NACA with leading edge radius, maximum thickness and its location, trailing edge thickness and a rounded or cut-off trailing edge. Wedge angle is available in advanced controls.'
  };
  function syncSectionPresentation() {
    if(typeof document==='undefined') return;
    const section=activeSection();
    document.querySelectorAll?.('[data-control-section]').forEach(node=>{
      node.style.display=node.dataset.controlSection===section ? '':'none';
    });
  }
  function syncThicknessFamilyControls(config,specs) {
    const family=thicknessFamilyOf(config),dc=window.dash_clientside;
    window.__impellerFieldSpecs=specs || window.__impellerFieldSpecs || {};
    for(const [path,spec] of Object.entries(window.__impellerFieldSpecs)) if(spec.thickness_families)
      dc.set_props('impeller-thickness-field-'+path.replaceAll('.','-'),{style:{display:spec.thickness_families.includes(thicknessFamilyOf(config,sectionOfPath(path))) ? 'block':'none'}});
    dc.set_props('impeller-thickness-description',{children:thicknessDescriptions[family]});
    syncFamilyPolicy(config,'thickness');
    const shownFamily=selectedFamilyValue(config,'thickness');
    if(window.__impellerThicknessFamilyView!==shownFamily) dc.set_props('impeller-thickness-family',{value:shownFamily});
    window.__impellerThicknessFamilyView=shownFamily;
    const specification=sectionControl(config)?.thickness?.specification || 'dimensional';
    if(window.__impellerThicknessSpecificationView!==specification) dc.set_props('impeller-thickness-specification',{value:specification});
    window.__impellerThicknessSpecificationView=specification;
    dc.set_props('impeller-naca-trailing-edge-controls',{style:{display:family==='naca' ? 'block':'none'}});
    const edgeKey='edge:'+activeSection(),edge=familyPolicy().choices[edgeKey]?.value
      || sectionControl(config)?.thickness?.trailing_edge_shape || 'cut_off';
    if(window.__impellerTrailingEdgeView!==edge) dc.set_props('impeller-naca-trailing-edge-shape',{value:edge});
    window.__impellerTrailingEdgeView=edge;
    if(typeof document!=='undefined') document.querySelectorAll?.('[data-parameter]').forEach(field=>{
      const path=field.dataset.parameter;
      if(!path.includes('.thickness.') || !path.endsWith('_m')) return;
      const label=field.querySelector('label[data-field-label]');
      if(!label) return;
      const normalized=sectionControl(config,sectionOfPath(path))?.thickness?.specification==='normalized';
      label.textContent=label.dataset.fieldLabel+' ['+(normalized ? 'ratio':label.dataset.fieldUnit)+']';
      if(path.endsWith('.trailing_edge_thickness_m') && thicknessFamilyOf(config,sectionOfPath(path))==='naca')
        label.dataset.tooltip=(sectionControl(config,sectionOfPath(path))?.thickness?.trailing_edge_shape==='rounded')
          ? 'Full normal thickness where the rounded trailing cap joins the body. The final rounded tip closes to zero thickness.'
          : 'Full normal body thickness at the nominal trailing station. The finished cut-face width also depends on the local metal angle.';
    });
    syncSectionPresentation();
  }
  window.__impellerCommitThicknessEdit = function(candidate,sourceConfig) {
    const current=window.__impellerDraftState?.config || window.__impellerAccepted?.config;
    const revision=window.__impellerDraftState?.revision ?? window.__impellerAccepted?.revision;
    if(!current || !candidate || !sourceConfig || thicknessKey(current)!==thicknessKey(sourceConfig)) return false;
    const merged=clone(current);
    if(merged.sections.length!==candidate.sections.length) return false;
    for(let i=0;i<merged.sections.length;i++) merged.sections[i].thickness=clone(candidate.sections[i].thickness);
    window.dash_clientside.set_props('impeller-config-replacement',{data:{
      config:merged,base_revision:revision,thickness_edit:true,notice:'',nonce:Date.now()}});
    return true;
  };

  const angleKey = config => JSON.stringify((config.sections || []).map(section=>section.camberline));
  function syncAngleFamilyControls(config,specs) {
    const family=angleFamilyOf(config),dc=window.dash_clientside;
    window.__impellerFieldSpecs=specs || window.__impellerFieldSpecs || {};
    for(const [path,spec] of Object.entries(window.__impellerFieldSpecs)) if(spec.angle_family)
      dc.set_props('impeller-angle-field-'+path.replaceAll('.','-'),{style:{display:spec.angle_family===angleFamilyOf(config,sectionOfPath(path)) ? 'block':'none'}});
    syncFamilyPolicy(config,'angle');
    const shownFamily=selectedFamilyValue(config,'angle');
    if(window.__impellerMetalAngleFamilyView!==shownFamily) dc.set_props('impeller-metal-angle-family',{value:shownFamily});
    dc.set_props('impeller-angle-interpolation',{disabled:family!=='turning'});
    dc.set_props('impeller-turning-interpolation-controls',{style:{display:family==='turning' ? 'block':'none'}});
    const interpolation=sectionControl(config)?.camberline?.interpolation || 'angle';
    if(window.__impellerInterpolationView!==interpolation) dc.set_props('impeller-angle-interpolation',{value:interpolation});
    window.__impellerInterpolationView=interpolation;
    window.__impellerMetalAngleFamilyView=shownFamily;
    syncSectionPresentation();
  }
  window.__impellerCommitAngleEdit = function(candidate,sourceConfig) {
    const current=window.__impellerDraftState?.config || window.__impellerAccepted?.config;
    const revision=window.__impellerDraftState?.revision ?? window.__impellerAccepted?.revision;
    if(!current || !candidate || !sourceConfig || angleKey(current)!==angleKey(sourceConfig)) return false;
    const merged=clone(current);
    if(merged.sections.length!==candidate.sections.length) return false;
    for(let i=0;i<merged.sections.length;i++) merged.sections[i].camberline=clone(candidate.sections[i].camberline);
    window.dash_clientside.set_props('impeller-config-replacement',{data:{
      config:merged,base_revision:revision,metal_angle_edit:true,notice:'',nonce:Date.now()}});
    return true;
  };
  window.__impellerCommitMetalAngle = (candidate,revision,source)=>window.__impellerCommitAngleEdit(candidate,source);

  const wallKey = config => JSON.stringify({meridional_family:familyOf(config),dimensions:config.dimensions,
    hub:config.hub,shroud:config.shroud,
    control_point_displacements:config.control_point_displacements || {},disk:config.disk || {}});
  const disabled = (config,path) => (path==='rake.angle_deg' && config.rake.mode==='free')
    || (path==='construction.splitter_length_fraction' && !config.construction?.splitters)
    || (path==='sections.-1.stacking_offset_deg' && config.rake.mode==='trailing_edge')
    || (path==='disk.bore_radius_m' && config.disk?.nose_length_m>0)
    || (path==='disk.nose_length_m' && config.disk?.bore_radius_m>0)
    || (path==='disk.nose_tip_radius_m' && (config.disk?.bore_radius_m>0 || !(config.disk?.nose_length_m>0)));
  function syncNoseRadius(packet) {
    // The backend supplies the exact current automatic radius, including the
    // real upstream hub attachment. Displaying it does not alter saved inputs.
    const radius=packet.meridional?.nose_tip_radius_m;
    if(!Number.isFinite(radius)) return;
    const previous=window.__impellerNoseTipRadius;
    window.__impellerNoseTipRadius=radius;
    if(previous===radius) return;
    const path='disk.nose_tip_radius_m',value=1000*radius,dc=window.dash_clientside;
    const number={path,type:'impeller-number'},slider={path,type:'impeller-slider'};
    const pending=window.__impellerSynchronizedInputs ||= {};
    pending[fieldKey(number)]=value;pending[fieldKey(slider)]=value;
    (window.__impellerSynchronizedSliders ||= {})[fieldKey(slider)]=value;
    const min=Math.min(0.1,value),max=Math.max(400,value),blocked=disabled(packet.config,path);
    (window.__impellerControlViews ||= {})[path]={min,max,disabled:blocked};
    dc.set_props(number,{value,disabled:blocked});
    dc.set_props(slider,{value,min,max,disabled:blocked});
  }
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
    dc.set_props('impeller-wall-paired-controls',{style:{display:family==='ellipse' ? 'none':'block'}});
    if(typeof document!=='undefined') document.querySelectorAll?.('.impeller-paired-row[data-wall-family]').forEach(row=>{row.style.display=row.dataset.wallFamily===family ? '':'none';});
    if(window.__impellerFamilyView!==family) dc.set_props('impeller-meridional-family',{value:family});
    window.__impellerFamilyView=family;
    syncSplitterControls(config);
  }
  function syncSplitterControls(config) {
    const enabled=!!config.construction?.splitters,dc=window.dash_clientside;
    if(window.__impellerSplittersView!==enabled)
      dc.set_props('impeller-include-splitters',{value:enabled ? ['enabled']:[]});
    dc.set_props('impeller-splitter-length-controls',{style:{display:enabled ? 'block':'none'}});
    window.__impellerSplittersView=enabled;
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

  window.__impellerRestoreDraftFields = function() {
    wallFieldPreview=null;
    const config=window.__impellerDraftState?.config || window.__impellerAccepted?.config;
    const specs=window.__impellerFieldSpecs || {};
    if(!config) return;
    const control_values={},control_limits={};
    for(const [path,spec] of Object.entries(specs)) {
      const value=display(config,path,spec);
      control_values[path]=value;
      control_limits[path]={min:Math.min(spec.min,value ?? spec.min),max:sliderMaximum(config,path,spec,value)};
    }
    window.__impellerPreviewFields({control_values,control_limits});
    wallFieldPreview=null;
  };

  window.__impellerSelectSection = function(section) {
    section=section==='shroud' ? 'shroud':'hub';
    const changed=window.__impellerSection!==section,dc=window.dash_clientside;
    window.__impellerSection=section;window.__impellerProfileSection=section;
    if(window.__impellerSelectedSectionView!==section) {
      window.__impellerSelectedSectionView=section;
      for(const id of ['impeller-angle-section','impeller-thickness-section','impeller-profile-section']) dc.set_props(id,{value:section});
    }
    const config=window.__impellerDraftState?.config || window.__impellerAccepted?.config;
    if(config) {syncAngleFamilyControls(config,window.__impellerFieldSpecs);syncThicknessFamilyControls(config,window.__impellerFieldSpecs);}
    syncSectionPresentation();
    window.__impellerGeometryPlots?.setOptions({section});
    if(changed) window.dispatchEvent?.(new CustomEvent('impeller-section',{detail:{section}}));
    return section;
  };

  async function selectSectionOption(kind,value,forceShared=false) {
    const dc=window.dash_clientside,section=activeSection(),policy=familyPolicy();
    const allowed=kind==='angle' ? ['turning','quartic_bezier']:
      kind==='thickness' ? ['naca','denton']:kind==='edge' ? ['cut_off','rounded']:['dimensional','normalized'];
    if(!allowed.includes(value)) return dc.no_update;
    let source=window.__impellerDraftState?.config || window.__impellerAccepted?.config;
    if(!source) return dc.no_update;
    const shared=['angle','thickness'].includes(kind) && (forceShared || !independentFamilies(source,kind));
    const scope=shared ? 'all':section,key=kind+':'+scope;
    const existing=policy.choices[key];
    // Presentation sync can repeat the pending value when the active section
    // changes. It is not another user request and must not cancel that choice.
    if(existing?.value===value && existing.generation===(policy.generation[kind] || 0)) return dc.no_update;
    const sequences=window.__impellerSectionOptionSequences ||= {};
    const sequence=(sequences[key] || 0)+1,generation=policy.generation[kind] || 0;
    sequences[key]=sequence;
    if(kind==='angle') window.__impellerMetalAngleFamilyView=value;
    if(kind==='thickness') window.__impellerThicknessFamilyView=value;
    if(kind==='edge') window.__impellerTrailingEdgeView=value;
    if(!familySelectionNeeded(source,kind,value,section,shared)) {delete policy.choices[key];return dc.no_update;}
    policy.choices[key]={value,reference:section,generation};
    const currentRequest=()=>sequences[key]===sequence && (familyPolicy().generation[kind] || 0)===generation;
    const endpoint=kind==='angle' ? '/_impeller_angles/family':kind==='thickness'
      ? '/_impeller_thickness/family':kind==='edge' ? '/_impeller_thickness/trailing_edge':'/_impeller_thickness/specification';
    try {
      for(let attempt=0;attempt<4;attempt++) {
        const body={config:source,section:scope,reference_section:section,[kind==='specification' ? 'specification':kind==='edge' ? 'trailing_edge_shape':'family']:value};
        const response=await fetch(endpoint,{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify(body)});
        const packet=await response.json();
        if(!currentRequest()) return dc.no_update;
        if(!response.ok) throw new Error(packet.error || 'Could not update the selected section.');
        const current=window.__impellerDraftState?.config || window.__impellerAccepted?.config;
        if(JSON.stringify(current)!==JSON.stringify(source)) {
          source=current;
          if(!source || !familySelectionNeeded(source,kind,value,section,shared)) {delete policy.choices[key];return dc.no_update;}
          continue;
        }
        const commit=kind==='angle' ? window.__impellerCommitAngleEdit:window.__impellerCommitThicknessEdit;
        if(commit(packet.config,source)) return {family:value,specification:value,section:scope,reference_section:section,sequence};
        source=window.__impellerDraftState?.config || window.__impellerAccepted?.config;
        if(!source || !familySelectionNeeded(source,kind,value,section,shared)) {delete policy.choices[key];return dc.no_update;}
      }
    } catch(error) {
      if(!currentRequest()) return dc.no_update;
      dc.set_props('impeller-error',{children:error.message});
    }
    if(currentRequest()) delete policy.choices[key];
    const config=window.__impellerDraftState?.config || source;
    if(config) {syncAngleFamilyControls(config,window.__impellerFieldSpecs);syncThicknessFamilyControls(config,window.__impellerFieldSpecs);}
    return dc.no_update;
  }

  async function selectMixedFamilies(kind,value) {
    const dc=window.dash_clientside,source=window.__impellerDraftState?.config || window.__impellerAccepted?.config;
    if(!source) return dc.no_update;
    const policy=familyPolicy(),enabled=(value || []).includes('independent');
    const previous=independentFamilies(source,kind);
    if(enabled===previous && !(policy.pendingShared[kind] && enabled)) return dc.no_update;
    const generation=(policy.generation[kind] || 0)+1;policy.generation[kind]=generation;
    for(const key of Object.keys(policy.choices)) if(key.startsWith(kind+':')) delete policy.choices[key];
    policy.independent[kind]=enabled;
    if(enabled) {
      delete policy.pendingShared[kind];
      syncFamilyPolicy(source,kind);
      if(kind==='angle') syncAngleFamilyControls(source,window.__impellerFieldSpecs);else syncThicknessFamilyControls(source,window.__impellerFieldSpecs);
      return {independent:true};
    }
    const family=kind==='angle' ? angleFamilyOf(source):thicknessFamilyOf(source);
    policy.pendingShared[kind]={family,reference:activeSection()};
    syncFamilyPolicy(source,kind);
    if(!familySelectionNeeded(source,kind,family,activeSection(),true)) {
      delete policy.pendingShared[kind];return {independent:false};
    }
    const result=await selectSectionOption(kind,family,true);
    if((familyPolicy().generation[kind] || 0)!==generation) return dc.no_update;
    if(result===dc.no_update) {
      delete policy.pendingShared[kind];
      const current=window.__impellerDraftState?.config || source;
      policy.independent[kind]=actualMixedFamilies(current,kind);
      syncFamilyPolicy(current,kind);
    }
    return result;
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
        const next={profiles,angles,thickness};
        window.__impellerProfileSection=section==='shroud' ? 'shroud':'hub';
        window.__impellerCoordinates=next;
        window.__impellerGeometryPlots?.setOptions({coordinates:{angles,thickness},section:activeSection()});
        return {...next,section:activeSection()};
      },
      selectFamily: function(family) {
        const dc=window.dash_clientside;
        if(!['ellipse','cubic_bezier','quintic_bezier','smooth_bezier'].includes(family)) return dc.no_update;
        const current=window.__impellerDraftState?.config || window.__impellerAccepted?.config;
        if(current && familyOf(current)===family) return dc.no_update;
        const sequence=(window.__impellerFamilySequence || 0)+1;
        window.__impellerFamilySequence=sequence;
        dc.set_props('impeller-config-replacement',{data:{family_change:family,family_sequence:sequence}});
        return {family,sequence};
      },
      selectMetalAngleFamily: async function(family) {
        return selectSectionOption('angle',family);
      },
      selectThicknessFamily: async function(family) {
        return selectSectionOption('thickness',family);
      },
      selectThicknessSpecification: async function(specification) {
        return selectSectionOption('specification',specification);
      },
      selectTrailingEdgeShape: async function(shape) {
        return selectSectionOption('edge',shape);
      },
      selectAngleMixedFamilies: async function(value) {
        return selectMixedFamilies('angle',value);
      },
      selectThicknessMixedFamilies: async function(value) {
        return selectMixedFamilies('thickness',value);
      },
      selectSplitters: function(value) {
        const dc=window.dash_clientside,enabled=(value || []).includes('enabled');
        const current=window.__impellerDraftState?.config || window.__impellerAccepted?.config;
        if(!current || window.__impellerSplitterChoice?.enabled===enabled) return dc.no_update;
        const sequence=(window.__impellerSplitterSequence || 0)+1;
        window.__impellerSplitterSequence=sequence;
        if(!!current.construction?.splitters===enabled) {window.__impellerSplitterChoice=null;return dc.no_update;}
        window.__impellerSplitterChoice={enabled,sequence};
        dc.set_props('impeller-config-replacement',{data:{splitter_change:enabled,splitter_sequence:sequence}});
        return {enabled,sequence};
      },
      selectSection: function(angle,thickness,profile) {
        const dc=window.dash_clientside,triggered=dc.callback_context?.triggered_id;
        const value=triggered==='impeller-thickness-section' ? thickness:triggered==='impeller-profile-section' ? profile:angle;
        const section=value==='shroud' ? 'shroud':'hub';
        return window.__impellerSelectSection(section);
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
            if(specs[field.path].angle_family && specs[field.path].angle_family!==angleFamilyOf(next,sectionOfPath(field.path))) continue;
            if(specs[field.path].thickness_families && !specs[field.path].thickness_families.includes(thicknessFamilyOf(next,sectionOfPath(field.path)))) continue;
            edited.add(key);
            if(display(next,field.path,specs[field.path])!==value) {
              if(field.path==='disk.nose_length_m' && next.disk?.nose_tip_radius_m==null
                && Number.isFinite(window.__impellerNoseTipRadius))
                next.disk.nose_tip_radius_m=window.__impellerNoseTipRadius;
              put(next,field.path,value===null ? null : value/displayScale(next,field.path,specs[field.path]));
            }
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
          if(angleFamilyOf(next)==='turning' && (triggered==='impeller-angle-interpolation' || fixed.has('impeller-angle-interpolation'))) {
            const targets=independentFamilies(next,'angle') ? [sectionControl(next)]:next.sections;
            for(const section of targets) section.camberline.interpolation=interpolation;
          }
        } else if(triggered==='impeller-reset') {
          next=clone(baseline);bulk=true;forceWall=true;
          window.__impellerSplitterSequence=(window.__impellerSplitterSequence || 0)+1;
          window.__impellerSplitterChoice=null;
          resetFamilyPolicy(next);
          notice='Example restored, including the original wall control points.';
        } else if(triggered==='impeller-config-replacement') {
          if(!replacement) return unchanged;
          if(typeof replacement.splitter_change==='boolean') {
            if(Number.isInteger(replacement.splitter_sequence)
              && replacement.splitter_sequence<(window.__impellerSplitterSequence || 0)) return unchanged;
            const enabled=replacement.splitter_change;
            if(!!next.construction?.splitters===enabled) return unchanged;
            next.construction ||= {shrouded:true,splitters:false};
            next.construction.splitters=enabled;
            window.__impellerSplitterChoice=null;
            if(enabled && next.construction.splitter_length_fraction===undefined)
              next.construction.splitter_length_fraction=.7;
          } else if(replacement.family_change) {
            if(!['ellipse','cubic_bezier','quintic_bezier','smooth_bezier'].includes(replacement.family_change)) return unchanged;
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
            window.__impellerSplitterSequence=(window.__impellerSplitterSequence || 0)+1;
            window.__impellerSplitterChoice=null;
            if(replacement.reset_family_policy) resetFamilyPolicy(next);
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
        window.__impellerFieldSpecs=specs;
        syncControls(draft,next,specs,numberIds,sliderIds,numbers,sliders,edited,bulk,forcedValues);
        window.dispatchEvent?.(new CustomEvent('impeller-metal-angle-draft',{detail:{
          config:next,revision:currentRevision,
          control_values:Object.fromEntries(Object.entries(specs || {}).filter(([path])=>path.includes('.camberline.'))
            .map(([path,spec])=>[path,display(next,path,spec)]))}}));
        syncFamilyControls(next,bulk);
        syncAngleFamilyControls(next,specs);
        syncThicknessFamilyControls(next,specs);
        if(mode!==next.rake.mode) dc.set_props('impeller-rake-mode',{value:next.rake.mode});
        if(interpolation!==sectionControl(next).camberline.interpolation)
          dc.set_props('impeller-angle-interpolation',{value:sectionControl(next).camberline.interpolation});
        if(bulk || next.rake.mode!==draft.rake.mode)
          dc.set_props('impeller-stacking-help',{children:help[next.rake.mode]});
        if(notice!==dc.no_update) dc.set_props('wall-notice',{children:notice});
        return [next,currentRevision,changedWall ? currentWallRevision:dc.no_update];
      },
      accept: function(packet,revision,specs) {
        if(specs) window.__impellerFieldSpecs=specs;
        const dc=window.dash_clientside,skip=Array(9).fill(dc.no_update);
        if(!packet || packet.revision!==revision
          || (window.__impellerDraftRevision!==undefined && packet.revision!==window.__impellerDraftRevision)) return skip;
        if(!packet.valid) {
          window.dispatchEvent?.(new CustomEvent('impeller-metal-angle-rejected',{detail:packet}));
          dc.set_props('impeller-stl-download-button',{disabled:true});
          if(!window.__impellerStlBusy) dc.set_props('impeller-stl-status',{
            children:'Fix the invalid inputs before exporting STL.'});
          return [dc.no_update,dc.no_update,dc.no_update,dc.no_update,dc.no_update,
            dc.no_update,'Invalid draft — showing last valid geometry',packet.error,true];
        }
        const accepted={config:packet.config,revision:packet.revision,fingerprint:packet.fingerprint};
        syncAngleFamilyControls(packet.config,window.__impellerFieldSpecs);
        syncThicknessFamilyControls(packet.config,window.__impellerFieldSpecs);
        syncSplitterControls(packet.config);
        window.__impellerAccepted=accepted;
        syncNoseRadius(packet);
        if(packet.meridional) dc.set_props('impeller-wall-retry',{data:{accepted:true,
          config:packet.config,identity:packet.meridional.wall_identity,
          wall_revision:window.__turbodashWallRevision || 0,revision:packet.revision}});
        previewStatus('Updating 3D preview…');
        const blocked=!!window.__impellerWallPending || !!window.__impellerWallRejected;
        dc.set_props('impeller-stl-download-button',{disabled:!!window.__impellerStlBusy || blocked});
        if(!window.__impellerStlBusy) dc.set_props('impeller-stl-status',{
          children:''});
        window.__impellerFigures=packet.figures;
        window.dispatchEvent?.(new CustomEvent('impeller-metal-angle-accepted',{detail:accepted}));
        const coordinates=window.__impellerCoordinates || {};
        return [packet.figures.angles,packet.figures.thickness,packet.figures.profiles,packet.meridional,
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
