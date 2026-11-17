/* Presentational parameter inspector. Geometry remains in Python. */
(function () {
  'use strict';
  const panels=['blades','channel','angles','thickness','row'];
  const sliderKey='turbodash.impeller.inspector.sliders';
  let sidebar=null,frame=null,flashTimer=null,activePath=null,held=false,highlightedField=null;
  const fields=()=>sidebar ? [...sidebar.querySelectorAll('[data-parameter]')]:[];
  const fieldFor=path=>fields().find(node=>node.dataset.parameter===path);
  function highlight(path) {
    const previous=activePath;
    activePath=path || null;window.__impellerInspectorPath=activePath;
    if(previous!==activePath) window.dispatchEvent(new CustomEvent('impeller-parameter-highlight',{detail:{path:activePath}}));
    document.querySelectorAll('[data-parameter-path]').forEach(node=>{
      const paths=(node.dataset.parameterPath || '').split(' ');
      node.classList.toggle('impeller-linked-point',!!path && paths.includes(path));
    });
  }
  function select(panel,focusTab=false) {
    if(!sidebar || !panels.includes(panel)) return;
    sidebar.dataset.inspectorActive=panel;
    sidebar.querySelectorAll('[data-inspector-panel]').forEach(node=>{
      const selected=node.dataset.inspectorPanel===panel;
      node.hidden=!selected;node.style.display=selected ? '':'none';
    });
    sidebar.querySelectorAll('[data-inspector-tab]').forEach(button=>{
      const selected=button.dataset.inspectorTab===panel;
      button.setAttribute('aria-selected',String(selected));button.tabIndex=selected ? 0:-1;
      if(selected && focusTab) button.focus({preventScroll:true});
    });
  }
  function sliders(show,persist=false) {
    if(!sidebar) return;
    sidebar.dataset.inspectorSliders=String(!!show);
    const button=document.getElementById('impeller-inspector-sliders');
    if(button) {
      button.setAttribute('aria-pressed',String(!!show));
      button.textContent=show ? 'Hide sliders':'Show sliders';
    }
    if(persist) try {localStorage.setItem(sliderKey,String(!!show));} catch (_) {}
  }
  function panelFor(path) {
    if(path==='blade_count' || path?.startsWith('construction.')) return 'blades';
    if(path?.includes('.camberline.')) return 'angles';
    if(path?.includes('.thickness.')) return 'thickness';
    if(path?.startsWith('rake.') || path?.includes('.stacking_offset_deg')) return 'angles';
    if(path?.startsWith('disk.') && !path.startsWith('disk.nose_')) return 'row';
    return 'channel';
  }
  window.__impellerRevealParameter=function(request) {
    scan();
    const path=typeof request==='string' ? request:request?.path;
    if(!sidebar || !path) return;
    const section=typeof request==='object' ? request.section:null;
    if(section==='hub' || section==='shroud') window.__impellerSelectSection?.(section);
    const field=fieldFor(path);
    if(!field) return;
    select(request?.panel || panelFor(path));
    for(let parent=field.parentElement;parent && parent!==sidebar;parent=parent.parentElement)
      if(parent.tagName==='DETAILS') parent.open=true;
    sidebar.querySelectorAll('.impeller-parameter-revealed').forEach(node=>node.classList.remove('impeller-parameter-revealed'));
    const cell=field;highlightedField=cell;
    held=!!request?.held || !!request?.dragging || !!window.__impellerInspectorDragging || !!window.__impellerHandleDragging;
    cell.classList.add('impeller-parameter-revealed');highlight(path);
    clearTimeout(flashTimer);
    const clear=()=>{
      if(held || window.__impellerInspectorDragging || window.__impellerHandleDragging) {flashTimer=setTimeout(clear,150);return;}
      flashTimer=null;cell.classList.remove('impeller-parameter-revealed');
      highlight(document.activeElement?.closest?.('[data-parameter]')?.dataset.parameter || null);
    };
    flashTimer=setTimeout(clear,1800);
    requestAnimationFrame(()=>{
      const container=field.closest('.impeller-inspector-content');
      if(!container) return;
      const bounds=container.getBoundingClientRect(),target=field.getBoundingClientRect();
      if(target.top<bounds.top+8) container.scrollTop+=target.top-bounds.top-8;
      else if(target.bottom>bounds.bottom-8) container.scrollTop+=target.bottom-bounds.bottom+8;
    });
  };
  window.__impellerReleaseParameter=function() {
    held=false;
    clearTimeout(flashTimer);
    flashTimer=setTimeout(()=>{
      flashTimer=null;highlightedField?.classList.remove('impeller-parameter-revealed');
      highlight(document.activeElement?.closest?.('[data-parameter]')?.dataset.parameter || null);
    },1000);
  };
  window.addEventListener('impeller-parameter-gesture',event=>{
    if(event.detail?.active) {held=true;window.__impellerRevealParameter({...event.detail,held:true});}
    else window.__impellerReleaseParameter();
  });
  function schedule() {
    if(frame!==null) return;
    frame=requestAnimationFrame(()=>{frame=null;scan();if(activePath) highlight(activePath);});
  }
  function scan() {
    const candidate=document.querySelector('.impeller-sidebar:has(.impeller-inspector-top)');
    if(!candidate || candidate===sidebar) return;
    sidebar=candidate;
    select(sidebar.dataset.inspectorActive || 'channel');
    let show=false;
    try {show=localStorage.getItem(sliderKey)==='true';} catch (_) {}
    sliders(show);
    sidebar.addEventListener('click',event=>{
      const tab=event.target.closest('[data-inspector-tab]');
      if(tab) {event.preventDefault();select(tab.dataset.inspectorTab);return;}
      if(event.target.closest('#impeller-inspector-sliders')) {
        event.preventDefault();sliders(sidebar.dataset.inspectorSliders!=='true',true);
      }
    });
    sidebar.addEventListener('keydown',event=>{
      const tab=event.target.closest('[data-inspector-tab]');
      if(!tab || !['ArrowLeft','ArrowRight','ArrowUp','ArrowDown','Home','End'].includes(event.key)) return;
      event.preventDefault();
      const index=panels.indexOf(tab.dataset.inspectorTab);
      const target=event.key==='Home' ? 0:event.key==='End' ? panels.length-1:
        (index+(['ArrowRight','ArrowDown'].includes(event.key) ? 1:-1)+panels.length)%panels.length;
      select(panels[target],true);
    });
    sidebar.addEventListener('focusin',event=>highlight(event.target.closest('[data-parameter]')?.dataset.parameter));
    sidebar.addEventListener('focusout',()=>{if(!flashTimer && !held) highlight(null);});
    sidebar.addEventListener('pointerover',event=>{
      const field=event.target.closest('[data-parameter]');if(field) highlight(field.dataset.parameter);
    });
    sidebar.addEventListener('pointerout',event=>{
      const field=event.target.closest('[data-parameter]');
      if(field && !field.contains(event.relatedTarget) && !field.contains(document.activeElement) && !held) highlight(null);
    });
  }
  function init() {
    new MutationObserver(records=>{
      if(records.some(record=>!record.target.closest?.('.impeller-three-plot,#wall-parameter-handles,#metal-angle-handles'))) schedule();
    }).observe(document.body,{childList:true,subtree:true});
    window.addEventListener('impeller-metal-angle-accepted',schedule);
    schedule();
  }
  if(document.readyState==='loading') document.addEventListener('DOMContentLoaded',init);else init();
})();
