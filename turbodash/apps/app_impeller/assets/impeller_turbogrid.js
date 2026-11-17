/* Export the accepted design and discard results overtaken by geometry edits. */
(function () {
    window.dash_clientside = window.dash_clientside || {};
    const dc = window.dash_clientside;

    function current(accepted, revision) {
        return accepted && accepted.revision === revision
            && (window.__impellerDraftRevision ?? revision) === revision
            && !window.__impellerWallPending && !window.__impellerWallRejected;
    }

    dc.impellerTurboGrid = {
        disabled: function (accepted, revision) {
            return !current(accepted, revision) || !!window.__impellerTurboGridBusy;
        },
        request: function (clicks, accepted, revision) {
            accepted = window.__impellerAccepted || accepted;
            if (!clicks || !current(accepted, revision) || window.__impellerTurboGridBusy) {
                return dc.no_update;
            }
            window.__impellerTurboGridBusy = true;
            window.__impellerTurboGridRequest = clicks;
            dc.set_props('impeller-turbogrid-download-button', {disabled: true});
            dc.set_props('impeller-turbogrid-status', {children: 'Preparing TurboGrid files…'});
            return {...accepted, request_id: clicks};
        },
        complete: function (packet, accepted, revision) {
            if (!packet || packet.request_id !== window.__impellerTurboGridRequest) {
                return dc.no_update;
            }
            accepted = window.__impellerAccepted || accepted;
            window.__impellerTurboGridBusy = false;
            const ready = current(accepted, revision);
            dc.set_props('impeller-turbogrid-download-button', {disabled: !ready});
            if (!ready || packet.revision !== revision || packet.fingerprint !== accepted.fingerprint) {
                dc.set_props('impeller-turbogrid-status', {children: 'Geometry changed during export. Download the current design again.'});
                return dc.no_update;
            }
            if (!packet.valid) {
                dc.set_props('impeller-turbogrid-status', {children: 'TurboGrid export failed. ' + packet.error});
                return dc.no_update;
            }
            dc.set_props('impeller-turbogrid-status', {children: 'TurboGrid ZIP ready.'});
            return packet.download;
        }
    };
}());
