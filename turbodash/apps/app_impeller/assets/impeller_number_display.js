/* Compact values when resting; the native input retains full editable precision. */
(function () {
  'use strict';
  let pending = false;
  function formatted(raw) {
    if (raw === '') return '';
    const value = Number(raw);
    if (!Number.isFinite(value)) return raw;
    const compact = Number(value.toPrecision(6));
    if (compact !== 0 && (Math.abs(compact) < 0.001 || Math.abs(compact) >= 1e7))
      return compact.toExponential().replace('e+', 'e');
    return String(compact);
  }
  function update() {
    pending = false;
    document.querySelectorAll('.impeller-number-wrap').forEach(wrap => {
      const input = wrap.querySelector('input'), label = wrap.querySelector('.impeller-number-display');
      if (!input || !label) return;
      const text = formatted(input.value);
      if (label.textContent !== text) label.textContent = text;
      input.title = input.value === '' ? '' : 'Full precision: ' + input.value;
      wrap.classList.add('impeller-number-ready');
    });
  }
  function refresh() {
    if (!pending) { pending = true; requestAnimationFrame(update); }
  }
  window.__impellerRefreshNumberLabels = refresh;
  function init() {
    const sidebar = document.querySelector('.impeller-sidebar');
    if (!sidebar) { requestAnimationFrame(init); return; }
    // React mirrors controlled numeric values to their value attribute. The
    // explicit refresh hook also covers Python preview writes to native values.
    new MutationObserver(refresh).observe(sidebar, {
      subtree: true, childList: true, attributes: true, attributeFilter: ['value', 'disabled']
    });
    for (const event of ['input', 'change', 'focusin', 'focusout'])
      sidebar.addEventListener(event, refresh, true);
    refresh();
  }
  if (document.readyState === 'loading') document.addEventListener('DOMContentLoaded', init);
  else init();
})();
