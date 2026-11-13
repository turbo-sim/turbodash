/* Named engineering handles edit the host configuration and regenerate the walls. */
const clone = value => JSON.parse(JSON.stringify(value));
const wallState = config => ({...Object.fromEntries(
    ['dimensions', 'hub', 'shroud', 'control_point_displacements', 'disk'].map(key => [key, clone(config[key] || {})])),
    meridional_family:config.meridional_family || 'smooth_bezier'});
function sorted(value) {
    if (Array.isArray(value)) return value.map(sorted);
    if (value && typeof value === 'object')
        return Object.fromEntries(Object.keys(value).sort().map(key => [key, sorted(value[key])]));
    return value;
}
const signature = config => JSON.stringify(sorted(wallState(config)));
const svgNamespace = 'http://www.w3.org/2000/svg';
const colorFor = name => ({hub:'#176b89',shroud:'#d16b27',nose:'#c88a2c',hub_continuation:'#8b6b3c'}[name]);
let history = null;
const bowEnabled = config => (config.meridional_family || 'smooth_bezier')==='smooth_bezier';

function svgElement(tag, attributes = {}) {
    const node = document.createElementNS(svgNamespace, tag);
    for (const [key, value] of Object.entries(attributes)) node.setAttribute(key, value);
    return node;
}

function arrow(direction, length = 12) {
    const [x, y] = direction, nx = -y, ny = x;
    return [-1, 1].map(sign => {
        const tx = sign * length * x, ty = sign * length * y;
        return `M ${sign * 5 * x} ${sign * 5 * y} L ${tx} ${ty} `
            + `M ${tx - sign * 4 * x + 3 * nx} ${ty - sign * 4 * y + 3 * ny} `
            + `L ${tx} ${ty} L ${tx - sign * 4 * x - 3 * nx} ${ty - sign * 4 * y - 3 * ny}`;
    }).join(' ');
}

// Keep one Python request in flight and replace waiting work with the latest
// pointer position. A newer pointer move must not suppress a useful response
// from the same gesture; only ending that gesture or replacing the session does.
export function createPreviewQueue({post, onResult, onError, isCurrent,
    requestFrame = requestAnimationFrame, cancelFrame = cancelAnimationFrame}) {
    let queued = null, fetching = false, frame = null, generation = 0, disposed = false;

    function schedule() {
        if (disposed || fetching || frame !== null || !queued) return;
        frame = requestFrame(() => {frame = null; run();});
    }

    async function run() {
        if (disposed || fetching || !queued) return;
        if (!isCurrent()) {queued = null; return;}
        const request = queued;
        queued = null; fetching = true;
        const current = () => !disposed && request.generation === generation && isCurrent();
        try {
            const result = await post(request.body);
            if (current()) onResult(result, request.context);
        } catch (error) {
            if (current()) onError(error, request.context);
        } finally {fetching = false; schedule();}
    }

    function clear() {
        generation++;
        queued = null;
        if (frame !== null) cancelFrame(frame);
        frame = null;
    }

    return {
        submit(body, context) {queued = {body, context, generation}; schedule();},
        clear,
        dispose() {disposed = true; clear();},
    };
}

// Pointer interpretation is UI-only; Python remains responsible for wall
// coefficients and point positions. Modes are chosen once at pointer-down.
export function handleGestureMode(event, handle) {
    if(event.isPrimary===false) return null;
    if(event.button===0) return handle.kind==='tangent' && event.altKey ? 'angle':'reach';
    if(event.button===2 && handle.kind==='tangent') return 'angle';
    return null;
}

export function initiatingButtonHeld(event, button) {
    return typeof event.buttons!=='number' || (event.buttons & (button===2 ? 2:1))!==0;
}

export function createAngleTracker(angleDeg, pivot, pointer, fallbackRayDeg, minimumRadius=0) {
    const ray=point=>{
        const dx=point[0]-pivot[0],dy=point[1]-pivot[1];
        return Math.hypot(dx,dy)>minimumRadius ? Math.atan2(dy,dx):null;
    };
    let previous=ray(pointer) ?? fallbackRayDeg*Math.PI/180,value=angleDeg;
    return {
        update(point) {
            const next=ray(point);
            if(next===null) return value;
            const delta=Math.atan2(Math.sin(next-previous),Math.cos(next-previous));
            previous=next;value+=delta*180/Math.PI;
            return value;
        },
    };
}

export function installHandles(session, descriptors, transport) {
    const root = document.getElementById('wall-editor-viewport');
    if (!history || signature(history.entries[history.position]) !== signature(session.config))
        history = {entries: [wallState(session.config)], position: 0};
    const localHistory = history;
    const svg = svgElement('svg', {'aria-label': 'Meridional wall handles'});
    svg.id = 'wall-parameter-handles';
    Object.assign(svg.style, {position: 'absolute', inset: '0', width: '100%', height: '100%',
        pointerEvents: 'none', zIndex: '3', overflow: 'hidden', touchAction: 'none'});
    const style = svgElement('style');
    style.textContent = `
        #wall-editor-viewport[data-nose-preview] #wall-editor-overlay [data-name="Hub nose"],
        #wall-editor-viewport[data-nose-preview] #wall-editor-overlay [data-name="Hub continuation"] {visibility:hidden}
        .wall-parameter-handle {outline:none;cursor:grab;pointer-events:all}
        .wall-parameter-handle:active {cursor:grabbing}
        .wall-control-point:hover .wall-handle-label {display:block}
        .wall-angle-glyph {opacity:0;pointer-events:none}
        .wall-parameter-handle:hover .wall-angle-glyph,
        .wall-parameter-handle:focus .wall-angle-glyph,
        .wall-parameter-handle[data-drag-mode=angle] .wall-angle-glyph {opacity:.9}
        .wall-control-point {pointer-events:all;cursor:default}

        .wall-handle-arrows {opacity:.7;pointer-events:none}
        .wall-parameter-handle:hover .wall-handle-arrows,
        .wall-parameter-handle:focus .wall-handle-arrows {opacity:1;stroke-width:2.2}
        .wall-parameter-handle:focus .wall-handle-dot {stroke-width:3}
        .wall-handle-label {display:none;font:11px 'Segoe UI',sans-serif;fill:#233541;
            paint-order:stroke;stroke:white;stroke-width:4;stroke-linejoin:round;pointer-events:none}
        .wall-parameter-handle:hover .wall-handle-label,
        .wall-parameter-handle:focus .wall-handle-label {display:block}
    `;
    const polygonGroup = svgElement('g', {'pointer-events': 'none', class: 'wall-control-polygons'});
    const previewGroup = svgElement('g', {'pointer-events': 'none'});
    const pointGroup = svgElement('g');
    const handleGroup = svgElement('g');
    svg.append(style, polygonGroup, previewGroup, pointGroup, handleGroup);
    let owner = null, gesture = null, disposed = false;
    let preview = null, drawFrame = null;
    let rejectedNative = false;
    const groups = new Map(), points = new Map();
    let pendingContextMenu = null;
    const busy = () => transport.busy() || owner?.pending || owner?.inFlight || owner?.drag;

    function project(point) {
        const width = owner.viewport.clientWidth, height = owner.viewport.clientHeight;
        const rect = owner.plotRectangle(width, height);
        const p = new session.THREE.Vector3(point[0], point[1], 0).project(owner.camera);
        return [rect.left + (p.x + 1) * rect.width / 2,
            height - rect.bottom - rect.height + (1 - p.y) * rect.height / 2];
    }

    function world(event) {
        const bounds = owner.viewport.getBoundingClientRect();
        const rect = owner.plotRectangle(bounds.width, bounds.height);
        const top = bounds.height - rect.bottom - rect.height;
        const point = new session.THREE.Vector3(
            2 * (event.clientX - bounds.left - rect.left) / rect.width - 1,
            1 - 2 * (event.clientY - bounds.top - top) / rect.height, 0).unproject(owner.camera);
        return [point.x, point.y];
    }

    function constrainedPosition(event) {
        const current = world(event), start = gesture.pointer;
        const delta = current.map((value, axis) => value - start[axis]);
        const direction = gesture.handle.direction;
        const distance = delta[0] * direction[0] + delta[1] * direction[1];
        return gesture.handle.position.map((value, axis) => value + distance * direction[axis]);
    }

    function updateButtons() {
        if (!owner?.editing) return;
        const blocked = busy() || !!gesture;
        owner.undoButton.disabled = blocked || (!rejectedNative && localHistory.position === 0);
        owner.redoButton.disabled = blocked || rejectedNative || localHistory.position === localHistory.entries.length - 1;
    }

    function makeHandle(name, handle) {
        const interactive = handle.kind !== 'locked';
        const group = svgElement('g', {'data-wall': name, 'data-index': handle.index,
            'data-kind': handle.kind,'data-parameter-path':[handle.path,handle.angle_path].filter(Boolean).join(' '),
            class: interactive ? 'wall-parameter-handle' : 'wall-free-handle'});
        const title = svgElement('title');
        title.textContent = handle.label;
        const arrows = svgElement('path', {class: 'wall-handle-arrows', fill: 'none',
            stroke: 'currentColor', 'stroke-width': 1.5, 'stroke-linecap': 'round', 'stroke-linejoin': 'round'});
        group.append(title, arrows);
        if(handle.kind==='tangent') {
            group.setAttribute('data-end',handle.end);
            group.setAttribute('aria-description','Left-drag changes tangent length. Right-drag or Alt+left-drag rotates at fixed length. Arrow keys change length; Alt+arrow keys change angle; Shift gives fine steps.');
            group.setAttribute('aria-keyshortcuts','Alt+ArrowUp Alt+ArrowDown Alt+ArrowLeft Alt+ArrowRight');
            group.append(svgElement('path', {class:'wall-angle-glyph',fill:'none',
                stroke:'currentColor','stroke-width':1.4,'stroke-linecap':'round','stroke-linejoin':'round',
                d:'M -8 -8 A 11.3 11.3 0 0 1 8 -8 M -8 -8 L -7 -12 M -8 -8 L -12 -9 M 8 -8 L 7 -12 M 8 -8 L 12 -9'}));
        }
        if (interactive) {
            group.setAttribute('tabindex', '0');
            group.setAttribute('role', 'slider');
            group.setAttribute('aria-label', handle.label);
            group.setAttribute('aria-valuenow', handle.value);
            if (handle.min != null) group.setAttribute('aria-valuemin', handle.min);
            if (handle.max != null) group.setAttribute('aria-valuemax', handle.max);
            group.append(svgElement('circle', {r: 12, fill: 'transparent', class: 'wall-handle-hit'}));
            group.append(svgElement('circle', {r: 4.5, fill: 'white', stroke: 'currentColor',
                'stroke-width': 2, class: 'wall-handle-dot'}));
            const label = svgElement('text', {x: 16, y: -12, class: 'wall-handle-label'});
            label.textContent = `${handle.label} · ${Number(handle.value.toPrecision(5))}${handle.unit === 'mm' ? ' mm' : ''}`;
            group.append(label);
            group.addEventListener('pointerdown', event => startGesture(event, name, groups.get(name+':'+handle.index).handle));
            group.addEventListener('keydown', event => keyEdit(event, name, groups.get(name+':'+handle.index).handle));
        } else {
            group.style.pointerEvents = 'none';
        }
        handleGroup.append(group);
        groups.set(name+':'+handle.index, {group, arrows, title, handle, name});
    }

    function makePoint(name, index) {
        const derived=name==='nose' ? ![0,1].includes(index):!(descriptors[name] || []).some(handle=>handle.index===index && handle.kind!=='bow');
        const group=svgElement('g',{'data-wall':name,'data-control-point':index,
            'data-kind':derived?'derived':'control-point',class:'wall-control-point'});
        const title=svgElement('title');
        const prefix=name==='nose'?'N':'P',wallLabel={hub:'Hub',shroud:'Shroud',nose:'Nose'}[name];
        title.textContent=`${wallLabel} ${prefix}${index}${derived?' - automatically derived':''}`;
        group.append(title,svgElement('circle',{r:derived?3.3:2.5,fill:colorFor(name),
            stroke:'white','stroke-width':1,opacity:derived ? 0.75 : 0.45}));
        const label=svgElement('text',{x:7,y:-7,class:'wall-handle-label'});
        label.textContent=prefix+index;group.append(label);
        group.addEventListener('pointerdown',event=>{event.preventDefault();event.stopPropagation();});
        pointGroup.append(group);points.set(name+':'+index,{name,index,group});
    }

    function effectiveHandle(name,handle) {
        if(name==='nose') return preview?.nose_handles?.find(item=>item.index===handle.index)
            || (handle.index===0 ? preview?.nose_handle:null) || handle;
        return preview?.parameter_handles?.[name]?.find(item=>item.index===handle.index) || handle;
    }

    function draw(nextOwner) {
        if (disposed) return;
        if (owner !== nextOwner) {
            owner = nextOwner;
            groups.clear();points.clear();
            handleGroup.replaceChildren();pointGroup.replaceChildren();
            for(const [name,handles] of Object.entries(descriptors)) {
                for(const handle of handles) {
                    makeHandle(name,handle);
                }
                for(let index=0;index<(transport.controlPoints?.[name]?.length || 0);index++) makePoint(name,index);
            }
            const original = owner.editing.updateHistory.bind(owner.editing);
            owner.editing.updateHistory = () => {original(); updateButtons();};
            owner.editing.beginChange = () => false;
            owner.editing.panel.toggle.hidden = true;
            owner.resetButton.hidden = true;
            owner.configSections.controls.closest('details').hidden = true;
            owner.root.querySelector('.nrb-heading h3').textContent = 'Meridional channel';
            owner.root.querySelector('[aria-label="Figure object"]')?.closest('label')?.remove();
            owner.root.querySelector('[aria-label="Object visible"]')?.closest('label')?.remove();
            const beforeRender = owner.options.beforeRender;
            owner.options.beforeRender = () => {
                beforeRender?.();
                owner.scene.traverse(object => {
                    if (Number.isInteger(object.userData.index) || object.renderOrder === 10)
                        object.visible = false;
                });
            };
            owner.options.aspect = null;
            owner.resize();
        }
        const noseHandles=preview?.nose_handles || session.overlay?.nose_handles
            || (session.overlay?.nose_handle ? [session.overlay.nose_handle]:[]);
        const noseIndices=new Set(noseHandles.map(handle=>handle.index));
        for(const [key,record] of groups) {
            if(record.name==='nose' && !noseIndices.has(record.handle.index)) {
                record.group.remove();groups.delete(key);
            }
        }
        for(const nose of noseHandles) {
            const key='nose:'+nose.index;
            if(groups.has(key)) groups.get(key).handle=nose; else makeHandle('nose',nose);
        }
        const nosePoints=preview?.nose_control_points ?? session.overlay?.nose_control_points ?? [];
        for(const [key,record] of points) {
            if(record.name==='nose' && record.index>=nosePoints.length) {record.group.remove();points.delete(key);}
        }
        for(let index=0;index<nosePoints.length;index++) if(!points.has('nose:'+index)) makePoint('nose',index);
        if (svg.parentNode !== owner.viewport) owner.viewport.append(svg);
        const visible = owner.is2D && owner.viewMode === 'xy' && owner.handleCheck.checked;
        svg.style.display = visible ? '' : 'none';
        svg.setAttribute('viewBox', `0 0 ${owner.viewport.clientWidth} ${owner.viewport.clientHeight}`);
        const controlPoints={...(preview?.wall_control_points || transport.controlPoints),nose:nosePoints};
        polygonGroup.replaceChildren();
        polygonGroup.style.display=owner.netCheck?.checked===false ? 'none':'';
        for(const [name,coordinates] of Object.entries(controlPoints || {})) {
            if(coordinates.length<3) continue;
            polygonGroup.append(svgElement('polyline', {
                class:'wall-control-polygon','data-wall':name,
                points:coordinates.map(project).map(point=>point.join(',')).join(' '),
                fill:'none',stroke:colorFor(name),'stroke-width':1.25,
                'stroke-dasharray':'1 4','stroke-linecap':'round',
                'stroke-linejoin':'round','vector-effect':'non-scaling-stroke',opacity:.65,
            }));
        }
        for(const {name,index,group} of points.values()) {
            const position=controlPoints?.[name]?.[index];
            group.style.display=position?'':'none';
            if(position) group.setAttribute('transform',`translate(${project(position)})`);
        }
        for (const record of groups.values()) {
            const {group,arrows,title,name}=record,handle=effectiveHandle(name,record.handle);
            group.style.display = handle.optional && !bowEnabled(session.config,name) ? 'none' : '';
            const dragging=gesture?.mode!=='angle' && gesture?.handle.index===handle.index && gesture.name===name;
            const point=dragging?gesture.position:handle.position,p=project(point);
            group.setAttribute('transform', `translate(${p[0]} ${p[1]})`);
            group.setAttribute('aria-valuenow',handle.value);
            group.classList.toggle('impeller-linked-point',(group.dataset.parameterPath || '').split(' ').includes(window.__impellerInspectorPath));
            const label=group.querySelector('.wall-handle-label');
            const value=Number(handle.value.toPrecision(5));
            if(handle.kind==='tangent') {
                const rotating=gesture?.mode==='angle' && gesture.name===name && gesture.handle.index===handle.index;
                const angle=rotating ? gesture.angle_deg:handle.angle_deg;
                const angleText=Number(angle.toFixed(2));
                const description=`${handle.label}: ${value} mm, angle ${angleText} degrees. Left-drag length; right-drag or Alt+left-drag angle. Arrow keys length; Alt+arrows angle; Shift fine steps.`;
                title.textContent=description;
                group.setAttribute('aria-valuetext',`${value} millimetres; angle ${angleText} degrees`);
                if(label) label.textContent=`${value} mm / ${angleText}\u00b0`;
            } else {
                title.textContent=handle.label;
                if(label) label.textContent=`${handle.label} - ${value}${handle.unit==='mm'?' mm':''}`;
            }
            const hit = group.querySelector('.wall-handle-hit');
            if (hit) {
                const neighbours = [...groups.values()]
                    .filter(other => other!==record && (!other.handle.optional || bowEnabled(session.config,other.name)))
                    .map(other => project(effectiveHandle(other.name,other.handle).position));
                const nearest = Math.min(...neighbours.map(q => Math.hypot(q[0] - p[0], q[1] - p[1])));
                hit.setAttribute('r', Math.max(4.5, Math.min(12, nearest * 0.45)));
            }
            group.style.color = colorFor(name);
            if (handle.direction) {
                const q = project(point.map((value, axis) => value + handle.direction[axis]));
                const norm = Math.hypot(q[0] - p[0], q[1] - p[1]);
                arrows.setAttribute('d', norm ? arrow([(q[0] - p[0]) / norm, (q[1] - p[1]) / norm]) : '');
                group.querySelector('.wall-angle-glyph')?.setAttribute('transform',
                    `rotate(${Math.atan2(q[1]-p[1],q[0]-p[0])*180/Math.PI})`);
            }
        }
        root.toggleAttribute('data-nose-preview', !!preview?.curves && Object.hasOwn(preview.curves,'nose'));
        previewGroup.replaceChildren();
        for (const [name, coordinates] of Object.entries(preview?.curves || {})) {
            previewGroup.append(svgElement('polyline', {points: coordinates.map(project).map(p => p.join(',')).join(' '),
                fill: 'none', stroke:colorFor(name), 'stroke-width': 2,'stroke-dasharray': '4 3', opacity: 0.85}));
        }
        updateButtons();
    }

    function gestureEdit(value) {
        const result={name:value.name,index:value.handle.index,position:value.position};
        if(value.mode==='angle') {result.mode='angle';result.angle_deg=value.angle_deg;}
        if(value.name==='nose') result.nose_handle=session.overlay?.nose_handle;
        return result;
    }

    function scheduleDraw() {
        if (disposed || drawFrame !== null) return;
        drawFrame = requestAnimationFrame(() => {
            drawFrame = null;
            if (!disposed) draw(owner);
        });
    }

    const previewRequests = createPreviewQueue({
        post: body => transport.post(body),
        isCurrent: () => session.isCurrent(),
        onResult(result, context) {
            if (!gesture || context !== gesture) return;
            preview = result;
            transport.preview?.(result);
            owner.setStatus(`${gesture.handle.label} - release to apply`);
            scheduleDraw();
        },
        onError(error, context) {
            if (!gesture || context !== gesture) return;
            owner.setStatus(error.message, true);
            scheduleDraw();
        },
    });

    function startGesture(event,name,handle) {
        const mode=handleGestureMode(event,handle);
        if(!mode || busy() || disposed || gesture) return;
        event.preventDefault();event.stopPropagation();
        previewRequests.clear();
        window.__impellerRevealParameter?.({panel:'channel',path:mode==='angle' ? handle.angle_path:handle.path,section:name});
        const group=groups.get(name+':'+handle.index).group;
        group.focus();group.setAttribute('data-drag-mode',mode);
        const pointer=world(event);
        gesture={name,handle,mode,button:event.button,id:event.pointerId,pointer,
            position:handle.position.slice(),moved:false,group,
            controls:owner.controls,controlsEnabled:owner.controls.enabled,
            client:[event.clientX,event.clientY],contextMenuSeen:false};
        if(mode==='angle') {
            gesture.angle_deg=handle.angle_deg;
            const offset=world({clientX:event.clientX+1,clientY:event.clientY});
            const minimumRadius=1.5*Math.hypot(offset[0]-pointer[0],offset[1]-pointer[1]);
            gesture.angleTracker=createAngleTracker(handle.angle_deg,handle.pivot,pointer,
                handle.angle_deg+(handle.end==='outlet'?180:0),minimumRadius);
        }
        owner.controls.enabled=false;svg.setPointerCapture(event.pointerId);
        owner.setStatus(mode==='angle' ? `${handle.label} - rotate at fixed length; release to apply`:
            `${handle.label} - ${handle.kind==='tangent' ? 'drag along tangent':'drag to edit'}; release to apply`);
        transport.pending(true);updateButtons();
    }

    function move(event) {
        if (!gesture || event.pointerId !== gesture.id) return;
        if(!initiatingButtonHeld(event,gesture.button)) {end(event);return;}
        event.preventDefault(); event.stopPropagation();
        gesture.client=[event.clientX,event.clientY];
        if(gesture.mode==='angle') {
            gesture.angle_deg=gesture.angleTracker.update(world(event));
            gesture.moved=Math.abs(gesture.angle_deg-gesture.handle.angle_deg)>1e-9;
        } else {
            gesture.position=constrainedPosition(event);
            gesture.moved=Math.hypot(...gesture.position.map((value,axis)=>value-gesture.handle.position[axis]))>1e-9;
        }
        const body={config:session.config,identity:session.identity,
            ...gestureEdit(gesture),preview_only:true};
        previewRequests.submit(body,gesture);
        scheduleDraw();
    }

    function end(event, cancel = false) {
        if (!gesture || (event.pointerId != null && event.pointerId !== gesture.id)) return;
        if(!cancel && event.type==='pointerup' && event.button!==gesture.button) return;
        event.preventDefault(); event.stopPropagation();
        const finished = gesture;
        gesture = null;
        finished.group.removeAttribute('data-drag-mode');
        finished.controls.enabled=finished.controlsEnabled;
        if(finished.button===2 && !finished.contextMenuSeen) pendingContextMenu={
            id:finished.id,client:finished.client,until:performance.now()+800};
        previewRequests.clear();
        if (svg.hasPointerCapture(finished.id)) svg.releasePointerCapture(finished.id);
        if (cancel || !finished.moved) {
            preview = null;
            transport.preview?.(null);
            owner.setStatus('');
            transport.pending(false);
        }
        else transport.commit({commit:{parameter_edit:gestureEdit(finished)}});
        draw(owner);
    }

    function keyEdit(event, name, handle) {
        const sign = {ArrowUp: 1, ArrowRight: 1, ArrowDown: -1, ArrowLeft: -1}[event.key];
        if (!sign || busy()) return;
        if(handle.kind==='tangent' && event.altKey) {keyAngle(event,name,handle);return;}
        event.preventDefault(); event.stopPropagation();
        window.__impellerRevealParameter?.({panel:'channel',path:handle.path,section:name});
        const step = sign * (event.shiftKey ? 0.1 : 1) * (handle.unit === 'mm' ? 0.25 : handle.kind === 'bow' ? 0.005 : 0.01);
        const position = handle.position.map((value, axis) => value + step * handle.displacement_per_value[axis]);
        transport.commit({commit: {parameter_edit: {name, index: handle.index, position,
            ...(name==='nose'?{nose_handle:session.overlay?.nose_handle}:{}),
            ...(name==='nose' && handle.index===1 ? {parameter_delta:step}:{})}}});
        updateButtons();
    }

    function keyAngle(event,name,handle) {
        const sign={ArrowUp:1,ArrowRight:1,ArrowDown:-1,ArrowLeft:-1}[event.key];
        if(!sign || busy()) return;
        event.preventDefault();event.stopPropagation();
        window.__impellerRevealParameter?.({panel:'channel',path:handle.angle_path,section:name});
        transport.commit({commit:{parameter_edit:{name,index:handle.index,position:handle.position,
            mode:'angle',angle_deg:handle.angle_deg+sign*(event.shiftKey ? 0.1 : 1)}}});
        updateButtons();
    }

    function travel(redo) {
        const target = rejectedNative && !redo ? localHistory.position : localHistory.position + (redo ? 1 : -1);
        if (busy() || gesture || target < 0 || target >= localHistory.entries.length) return;
        transport.commit({commit: {wall_restore: clone(localHistory.entries[target])}, history: {historyTarget: target}});
        updateButtons();
    }

    function click(event) {
        const button = event.target.closest('button');
        if (!button || ![owner?.undoButton, owner?.redoButton].includes(button)) return;
        event.preventDefault(); event.stopImmediatePropagation();
        travel(button === owner.redoButton);
    }

    function keydown(event) {
        if (gesture && event.key === 'Escape') {end(event, true); return;}
        if (!(event.ctrlKey || event.metaKey) || event.altKey
            || event.target.matches('input,textarea,select,[contenteditable="true"]')) return;
        const key = event.key.toLowerCase();
        if (!['z', 'y'].includes(key)) return;
        event.preventDefault(); event.stopImmediatePropagation();
        travel(key === 'y' || event.shiftKey);
    }

    function contextMenu(event) {
        const node=event.target.closest?.('.wall-parameter-handle[data-kind="tangent"]');
        const onTangent=node && handleGroup.contains(node);
        const active=gesture?.button===2;
        const pending=pendingContextMenu;
        const sameRelease=pending && performance.now()<=pending.until
            && (event.pointerId==null || event.pointerId===pending.id)
            && Math.hypot(event.clientX-pending.client[0],event.clientY-pending.client[1])<3;
        if(!onTangent && !active && !sameRelease) return;
        event.preventDefault();event.stopPropagation();
        if(active) gesture.contextMenuSeen=true;
        pendingContextMenu=null;
    }

    root.addEventListener('contextmenu',contextMenu,true);
    root.addEventListener('click', click, true);
    root.addEventListener('keydown', keydown, true);
    svg.addEventListener('pointermove', move);
    svg.addEventListener('pointerup', event => end(event));
    svg.addEventListener('pointercancel', event => end(event, true));
    svg.addEventListener('lostpointercapture', event => end(event, true));
    draw(session.owner);
    return {
        draw,
        accepted(config, sent) {
            transport.preview?.(null,{accepted:true});
            owner.setStatus('');
            rejectedNative = false;
            if (sent.historyTarget != null) localHistory.position = sent.historyTarget;
            else if (signature(config) !== signature(localHistory.entries[localHistory.position])) {
                localHistory.entries.splice(localHistory.position + 1);
                localHistory.entries.push(wallState(config));
                localHistory.position++;
            }
            updateButtons();
        },
        rejected(sent) {
            preview = null;
            transport.preview?.(null);
            if (!sent.command) rejectedNative = true;
            draw(owner);
        },
        dispose() {
            disposed = true;
            if(gesture) {
                const finished=gesture;gesture=null;
                finished.controls.enabled=finished.controlsEnabled;
                finished.group.removeAttribute('data-drag-mode');
                if(svg.hasPointerCapture(finished.id)) svg.releasePointerCapture(finished.id);
            }
            previewRequests.dispose();
            if (drawFrame !== null) cancelAnimationFrame(drawFrame);
            transport.preview?.(null,{disposed:true});
            root.removeEventListener('contextmenu',contextMenu,true);
            root.removeEventListener('click', click, true);
            root.removeEventListener('keydown', keydown, true);
            root.removeAttribute('data-nose-preview');
            svg.remove();
        },
    };
}
