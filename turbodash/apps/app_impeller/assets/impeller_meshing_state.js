/* Keep both tabs mounted, preserve cameras, and guard explicit mesh requests. */
(function () {
    window.dash_clientside = window.dash_clientside || {};
    const dc = window.dash_clientside;
    dc.impellerMeshing = Object.assign(dc.impellerMeshing || {}, {
        tab: function (tab) {
            window.setTimeout(function () {
                window.dispatchEvent(new Event('resize'));
            }, 80);
            return tab === 'meshing'
                ? [{display: 'none'}, {display: 'none'}, {}, {display: 'none'}, {},
                    'Mesh the impeller passage']
                : [{}, {}, {display: 'none'}, {}, {display: 'none'},
                    'Shape the channel and blade'];
        },
        section: function (section) {
            return ['reference', 'spanwise'].map(function (key) {
                return key === section ? {} : {display: 'none'};
            });
        },
        advanced: function (clicks) {
            const show = !!(clicks % 2);
            return [!show, show ? 'Hide advanced options' : 'Show advanced options', String(show)];
        },
        request: function (clicks, accepted, revision) {
            if (!clicks || !accepted || accepted.revision !== revision
                || window.__impellerWallPending || window.__impellerWallRejected
                || (window.__impellerDraftRevision ?? revision) !== revision) {
                return dc.no_update;
            }
            return {revision: revision, fingerprint: accepted.fingerprint, click: clicks};
        },
        requestDownload: function (clicks, handle, accepted, revision, ...values) {
            const latest = window.__impellerAccepted || accepted;
            if (!clicks || !handle || !latest || latest.revision !== revision
                || handle.geometry_fingerprint !== latest.fingerprint
                || window.__impellerWallPending || window.__impellerWallRejected
                || (window.__impellerDraftRevision ?? revision) !== revision) return dc.no_update;
            return {handle: handle, accepted: latest, revision: revision, option_values: values, click: clicks};
        },
        completeDownload: function (packet, handle, accepted, revision, ...values) {
            const latest = window.__impellerAccepted || accepted;
            if (!packet || !handle || !latest || latest.revision !== revision
                || packet.revision !== revision || packet.identity !== handle.fingerprint
                || packet.geometry_fingerprint !== latest.fingerprint
                || window.__impellerWallPending || window.__impellerWallRejected
                || (window.__impellerDraftRevision ?? revision) !== revision
                || JSON.stringify(packet.option_values) !== JSON.stringify(values)) return dc.no_update;
            return packet.download;
        },
        status: function (status, current, accepted, revision) {
            status = status || {};
            window.__impellerMeshStatus = status;
            const running = status.state === 'running';
            const valid = !!accepted && accepted.revision === revision;
            const fresh = current && valid;
            const reference = status.reference_available || status.manifest?.reference_available;
            let text = status.message || 'Select Generate mesh to mesh the current impeller.';
            if (status.stale_reason) text += ' ' + status.stale_reason;
            if (!valid) text += ' Waiting for valid current geometry.';
            return [text, status.fraction == null ? 0 : 100 * status.fraction,
                running || !valid, !running, !(fresh && (status.state === 'complete' || reference)),
                status.state === 'complete' ? 'Download CGNS mesh ZIP' : 'Download 2D mesh ZIP'];
        }
    });
}());
