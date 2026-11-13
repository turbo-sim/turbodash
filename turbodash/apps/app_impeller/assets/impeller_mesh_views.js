(function () {
  "use strict";
  const note = "Generate a mesh for the current geometry and mesh settings.";
  function emptyFigure() {
    return {data: [{type: "scattergl", x: [], y: [], mode: "lines", showlegend: false}],
      layout: {height: 440, margin: {l: 60, r: 20, t: 20, b: 55},
        paper_bgcolor: "white", plot_bgcolor: "white", xaxis: {visible: false}, yaxis: {visible: false},
        annotations: [{text: note, showarrow: false, xref: "paper", yref: "paper", x: .5, y: .5}]}};
  }
  function current(packet, handle, ready, accepted, revision, values) {
    const latest = window.__impellerAccepted || accepted;
    return packet && handle && ready && latest && latest.revision === revision
      && !window.__impellerWallPending && !window.__impellerWallRejected
      && (window.__impellerDraftRevision === undefined || window.__impellerDraftRevision === revision)
      && packet.revision === revision
      && packet.geometry_fingerprint === latest.fingerprint
      && handle.geometry_fingerprint === latest.fingerprint
      && packet.job_fingerprint === handle.fingerprint
      && JSON.stringify(packet.option_values) === JSON.stringify(values);
  }
  window.dash_clientside = Object.assign({}, window.dash_clientside, {
    impellerMeshViews: {
      plots: function (packet, handle, ready, accepted, revision, coordinate, ...values) {
        if (!current(packet, handle, ready, accepted, revision, values)
            || packet.coordinate !== coordinate || !packet.profile)
          return [emptyFigure(), emptyFigure(), "", ""];
        return [packet.profile, packet.meridional, packet.message || "", packet.summary || ""];
      },
      inspection: function (packet, handle, ready, accepted, revision,
                            mode, metric, axis, fraction, layer, count, threshold, ...values) {
        if (!current(packet, handle, ready, accepted, revision, values)
            || JSON.stringify(packet.inspection_options) !== JSON.stringify([mode, metric, axis, fraction, layer, count, threshold])
            || !packet.viewer)
          return [{key: "impeller-mesh-unavailable", rows: [], inspection: null, quality: null, note: note, copy_limit: 1}, ""];
        return [packet.viewer, packet.message || ""];
      }
    }
  });
})();
