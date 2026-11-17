/* One viewport-level tooltip avoids clipping inside the scrolling sidebar. */
(function () {
  'use strict';
  let timer=null, active=null;
  function hide() {
    clearTimeout(timer);timer=null;
    const tooltip=document.getElementById('impeller-tooltip');
    if(tooltip) tooltip.style.display='none';
    active?.removeAttribute('aria-describedby');active=null;
  }
  function show(label) {
    const tooltip=document.getElementById('impeller-tooltip');
    if(!tooltip || !label.isConnected) return;
    tooltip.textContent=label.dataset.tooltip;
    tooltip.style.display='block';
    const bounds=label.getBoundingClientRect(), box=tooltip.getBoundingClientRect();
    let left=bounds.right+14,top=bounds.top;
    if(left+box.width>innerWidth-12) left=Math.max(12,bounds.left-box.width-14);
    top=Math.max(12,Math.min(top,innerHeight-box.height-12));
    tooltip.style.left=left+'px';tooltip.style.top=top+'px';
    label.setAttribute('aria-describedby','impeller-tooltip');
  }
  document.addEventListener('pointerover',event=>{
    const label=event.target.closest?.('label[data-tooltip]');
    if(label===active) return;
    hide();
    if(!label?.dataset.tooltip) return;
    active=label;timer=setTimeout(()=>{if(active===label) show(label);},750);
  });
  document.addEventListener('pointerout',event=>{
    if(active && !active.contains(event.relatedTarget)) hide();
  });
  document.addEventListener('scroll',hide,true);
  window.addEventListener('resize',hide);
  document.addEventListener('keydown',event=>{if(event.key==='Escape') hide();});
  window.addEventListener('turbodash-wall-pending',event=>{
    const pending=!!event.detail?.pending, dc=window.dash_clientside;
    window.__impellerWallPending=pending;
    window.__impellerWallRejected=!!event.detail?.error;
    if(!dc?.set_props) return;
    const accepted=window.__impellerAccepted;
    const current=accepted && accepted.revision===(window.__impellerDraftRevision ?? accepted.revision);
    dc.set_props('impeller-yaml-download-button',{disabled:pending || !current || !!event.detail?.error});
    dc.set_props('impeller-stl-download-button',{disabled:pending || !current || !!window.__impellerStlBusy || !!event.detail?.error});
    dc.set_props('impeller-turbogrid-download-button',{disabled:pending || !current || !!window.__impellerTurboGridBusy || !!event.detail?.error});
    if(pending) dc.set_props('impeller-status',{children:'Updating wall geometry…'});
    else if(event.detail?.error) dc.set_props('impeller-status',{children:'Wall edit rejected — showing last valid geometry'});
    else if(current) dc.set_props('impeller-status',{children:'Geometry up to date'});
  });
}());
