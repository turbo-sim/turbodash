// Host transport only. Native nurbspy owns the multi-object viewport, dragging,
// picking, numeric controls, accepted float64 models, and undo/redo history.
let current = null;
let rendered = null;
let mounting = Promise.resolve();
let sessionSerial = 0;
let overlayPacket = null;
const overlayHosts = new WeakMap();

const clone = value => JSON.parse(JSON.stringify(value));
const geometryKey = state => JSON.stringify(['hub','shroud'].map(name => {
    const p=state.objects[name].geometry.parameters;
    return [p.control_points.values.slice(0,2),p.weights.values];
}));
const wallKey = config => JSON.stringify({meridional_family:config.meridional_family || 'smooth_bezier',dimensions:config.dimensions,
    hub:config.hub,shroud:config.shroud,
    control_point_displacements:config.control_point_displacements || {},disk:config.disk || {}});

function pending(session,value,error=null) {
    if(current!==session || !session.isCurrent()) return;
    if(session.pending===value && !error) return;
    session.pending=value;
    window.dispatchEvent(new CustomEvent('turbodash-wall-pending',{detail:{
        pending:value,error,native_session:session.nativeSession,serial:session.serial}}));
    session.owner?.render();
}

async function evaluateNative(session,task) {
    session.nativeEvaluations=(session.nativeEvaluations || 0)+1;
    if(session.auto) pending(session,true);
    try {return await task();}
    finally {session.nativeEvaluations-=1;}
}

function acceptNativeState(session,state) {
    session.state=state;
    window.dash_clientside.set_props('wall-editor-state',{data:state});
    if(session.auto && !session.nativeEvaluations && !session.sent.size
        && geometryKey(state)===session.committedKey) pending(session,false);
    queueAuto(session);
}

function queueAuto(session) {
    if(!session.auto || session.autoQueued || session.nativeEvaluations
        || !session.controller || !session.isCurrent()) return;
    if(geometryKey(session.state)===session.committedKey) return;
    session.autoQueued=true;
    (async()=>{
        await session.controller.ready();
        if(current!==session || !session.isCurrent()) return;
        const state=session.controller.snapshot(),key=geometryKey(state);
        session.state=state;
        if(key===session.committedKey || (session.sentKey===key && session.sentIdentity===session.identity)) return;
        const serial=++session.serial;
        session.sent.set(serial,{key});session.sentKey=key;session.sentIdentity=session.identity;
        pending(session,true);
        window.dash_clientside.set_props('wall-commit',{data:{automatic:true,
            native_session:session.nativeSession,serial,identity:session.identity,
            source_wall_key:wallKey(session.config),state,nonce:Date.now()}});
    })().catch(()=>{
        // A new gesture or camera motion may begin after ready(). Its settled
        // onState callback retries; no intermediate geometry is committed.
    }).finally(()=>{session.autoQueued=false;});
}

export function acknowledge(data) {
    const session=current;
    if(!session || data.native_session!==session.nativeSession || !session.isCurrent()) return {superseded:true};
    if(!Number.isInteger(data.serial) || data.serial<=session.acknowledgedSerial) return {ignored:true};
    const sent=session.sent.get(data.serial);
    if(!sent) return {ignored:true};
    if(data.error) {
        session.acknowledgedSerial=data.serial;
        for(const serial of session.sent.keys()) if(serial<=data.serial) session.sent.delete(serial);
        session.engineering?.rejected(sent);
        window.dash_clientside.set_props('wall-notice',{children:String(data.error)});
        const newer=geometryKey(session.state)!==sent.key;
        pending(session,newer,newer ? null:String(data.error));
        if(newer) queueAuto(session);
        return {rejected:true,native_session:session.nativeSession,serial:data.serial};
    }
    if(!data.config || !data.identity) return {ignored:true};
    if(data.wall_revision!==undefined && data.wall_revision!==window.__turbodashWallRevision) return {superseded:true};
    session.identity=data.identity;session.config=clone(data.config);
    session.engineering?.accepted(data.config,sent);
    session.committedKey=sent.key;session.acknowledgedSerial=data.serial;
    for(const serial of session.sent.keys()) if(serial<=data.serial) session.sent.delete(serial);
    useOverlay(session,overlayPacket);
    pending(session,geometryKey(session.state)!==session.committedKey);
    queueAuto(session);
    return {acknowledged:true,native_session:session.nativeSession,serial:data.serial};
}

export function retryAuto(data) {
    const session=current;
    const accepted=data.accepted===true && data.native_session===undefined;
    if(!session || (!accepted && data.native_session!==session.nativeSession) || !session.isCurrent()
        || data.identity!==session.identity || !data.config
        || wallKey(data.config)!==wallKey(session.config)) return {superseded:true};
    if(data.wall_revision!==undefined && data.wall_revision!==window.__turbodashWallRevision) return {superseded:true};
    session.config=clone(data.config);
    const command=[...session.sent.values()].reverse().find(sent=>sent.command);
    if(!accepted && command && session.sendEngineering) {
        session.sendEngineering({commit:command.command,history:{historyTarget:command.historyTarget}});
        return {retrying:true,native_session:session.nativeSession};
    }
    if(geometryKey(session.state)===session.committedKey) return {clean:true};
    session.sentIdentity=null;
    queueAuto(session);
    return {retrying:true,native_session:session.nativeSession};
}

function useOverlay(session,data) {
    if(!data || data.wall_identity!==session.identity) return false;
    session.overlay=data;session.overlayVersion=(session.overlayVersion || 0)+1;
    session.owner?.render();
    return true;
}

export function updateOverlay(data) {
    if(!data || (window.__impellerDraftRevision!==undefined && data.revision!==window.__impellerDraftRevision))
        return {superseded:true};
    overlayPacket=data;
    if(current?.isCurrent()) useOverlay(current,data);
    return {revision:data.revision,fingerprint:data.fingerprint};
}

async function prepareOverlay(session,base,root) {
    const {Explorer}=await import(base+'/assets/explorer.js');
    session.THREE=await import(base+'/assets/vendor/three.module.js');
    overlayHosts.set(root,session);
    // Decorate the native render lifecycle only for registered host viewports.
    // Its actual camera and plot rectangle drive projection on every frame.
    // Existing native state/history publication remains the original callback.
    if(!Explorer.prototype.__turbodashOverlayRender) {
        const original=Explorer.prototype.render;
        Explorer.prototype.render=function(...args) {
            const host=overlayHosts.get(this.root);
            if(host && this.__turbodashOverlayHost!==host) {
                const after=this.options.afterRender;
                this.options.afterRender=()=>{after?.();drawOverlay(host,this);};
                this.__turbodashOverlayHost=host;
            }
            return original.apply(this,args);
        };
        Explorer.prototype.__turbodashOverlayRender=true;
    }
}

function disposePatches(session) {
    for(const mesh of session.patchMeshes || []) {
        session.patchOwner?.referenceScene?.remove(mesh);
        mesh.geometry.dispose();mesh.material.dispose();
    }
    session.patchMeshes=[];session.patchOwner=null;session.patchVersion=null;
}

function drawPatches(session,owner) {
    if(session.patchOwner===owner && session.patchVersion===session.overlayVersion) return false;
    disposePatches(session);
    session.patchOwner=owner;session.patchVersion=session.overlayVersion;
    for(const record of session.overlay?.patches || []) {
        if(record.points.length<3) continue;
        const shape=new session.THREE.Shape();
        shape.moveTo(record.points[0][0],record.points[0][1]);
        for(const point of record.points.slice(1)) shape.lineTo(point[0],point[1]);
        shape.closePath();
        const mesh=new session.THREE.Mesh(new session.THREE.ShapeGeometry(shape),
            new session.THREE.MeshBasicMaterial({color:record.color,transparent:true,
                opacity:record.opacity ?? 0.18,side:session.THREE.DoubleSide,
                depthTest:false,depthWrite:false}));
        mesh.name=record.name;mesh.renderOrder=-100;mesh.frustumCulled=false;
        // Native wall curves and control points render in the main scene after
        // this reference layer. The disk never becomes an editable object.
        owner.referenceScene.add(mesh);session.patchMeshes.push(mesh);
    }
    owner.render();
    return true;
}

function drawOverlay(session,owner) {
    if(current!==session || !session.isCurrent()) return;
    if(session.owner!==owner) session.overlayDrawKey=null;
    session.owner=owner;
    session.engineering?.draw(owner);
    if(!owner.__turbodashOverlayBounds) {
        owner.options.bounds=()=>{
            const points=[];
            for(const name of ['hub','shroud']) {
                const p=session.state.objects[name].geometry.parameters.control_points.values;
                for(let i=0;i<p[0].length;i++) points.push(new session.THREE.Vector3(p[0][i],p[1][i],p[2]?.[i] || 0));
            }
            const records=[...(session.overlay?.lines || []),...(session.overlay?.patches || [])];
            for(const record of records)
                for(const point of record.points) points.push(new session.THREE.Vector3(point[0],point[1],0));
            return new session.THREE.Box3().setFromPoints(points);
        };
        owner.__turbodashOverlayBounds=true;
    }
    if(!session.svg || !session.overlay) return;
    const changedPatches=drawPatches(session,owner);
    session.svg.dataset.patchesReady=changedPatches ? 'pending':'true';
    if(session.svg.parentNode!==owner.viewport) owner.viewport.append(session.svg);
    const width=owner.viewport.clientWidth,height=owner.viewport.clientHeight;
    const nativeRect=owner.plotRectangle(width,height),camera=owner.camera;
    // WebGL viewports use bottom-origin coordinates. Fixed Figure aspect can
    // add vertical letterboxing, so derive SVG's top from the actual viewport.
    const rect={...nativeRect,top:height-nativeRect.bottom-nativeRect.height};
    const axes=owner.viewport.querySelector('.nrb-planar-axes');
    if(axes) axes.style.transform=`translateY(${rect.top-nativeRect.top}px)`;
    const key=[session.overlayVersion,width,height,...camera.matrixWorld.elements,
        ...camera.projectionMatrix.elements,rect.left,rect.top,rect.width,rect.height].join(',');
    if(key===session.overlayDrawKey) return;
    session.overlayDrawKey=key;
    const ns='http://www.w3.org/2000/svg',make=(tag,attrs={})=>{
        const node=document.createElementNS(ns,tag);
        for(const [name,value] of Object.entries(attrs))node.setAttribute(name,value);
        return node;
    };
    session.svg.setAttribute('viewBox',`0 0 ${width} ${height}`);
    session.svg.dataset.revision=String(session.overlay.revision);
    session.svg.dataset.fingerprint=session.overlay.fingerprint;
    session.svg.dataset.wallIdentity=session.overlay.wall_identity;
    const clip=make('clipPath',{id:'wall-overlay-clip'});
    clip.append(make('rect',{x:rect.left,y:rect.top,width:rect.width,height:rect.height}));
    const defs=make('defs');defs.append(clip);
    const group=make('g',{'clip-path':'url(#wall-overlay-clip)'});
    const project=points=>points.map(point=>{
        const p=new session.THREE.Vector3(point[0],point[1],0).project(camera);
        return `${rect.left+(p.x+1)*rect.width/2},${rect.top+(1-p.y)*rect.height/2}`;
    }).join(' ');
    for(const patch of session.overlay.patches || []) {
        group.append(make('polygon',{points:project(patch.points),fill:'none',
            stroke:patch.color,'stroke-opacity':0.55,'stroke-width':1,
            'data-name':patch.name,'data-render-layer':'native-reference',
            'vector-effect':'non-scaling-stroke'}));
    }
    for(const line of session.overlay.lines) {
        const points=project(line.points);
        const path=make('polyline',{points,fill:'none',stroke:line.color,'stroke-width':1.8,
            'data-name':line.name,'vector-effect':'non-scaling-stroke'});
        group.append(path);
    }
    session.svg.replaceChildren(defs,group);
    if(owner.is2D && owner.viewMode==='xy') {
        const labels=owner.viewport.querySelectorAll('.nrb-axis-title');
        if(labels.length===2){labels[0].textContent='z [mm]';labels[1].textContent='r [mm]';}
    }
}

function coordinatePolicy(root) {
    // Native controls remain responsible for edits. Suppress an untouched
    // field's Enter/blur so its rounded display string never alters float64 data.
    const initial = event => {
        if (event.target.matches('.nrb-coordinate')) event.target.dataset.hostValue = event.target.value;
    };
    const unchanged = event => {
        const field = event.target;
        if (!field.matches('.nrb-coordinate') || (event.type === 'keydown' && event.key !== 'Enter')) return;
        if (field.value === field.dataset.hostValue) {
            event.preventDefault(); event.stopImmediatePropagation();
        } else field.dataset.hostValue = field.value;
    };
    const commitBeforePicking = event => {
        const field = document.activeElement;
        if (event.target.tagName === 'CANVAS' && root.contains(field) && field.matches('.nrb-coordinate')) field.blur();
    };
    root.addEventListener('focusin', initial);
    root.addEventListener('keydown', unchanged, true);
    root.addEventListener('change', unchanged, true);
    root.addEventListener('pointerdown', commitBeforePicking, true);
    return () => {
        root.removeEventListener('focusin', initial);
        root.removeEventListener('keydown', unchanged, true);
        root.removeEventListener('change', unchanged, true);
        root.removeEventListener('pointerdown', commitBeforePicking, true);
    };
}

async function post(base, path, body) {
    const response = await fetch(base + path, {
        method: 'POST', headers: {'Content-Type': 'application/json'},
        body: JSON.stringify(body),
    });
    const result = await response.json();
    if (!response.ok) throw new Error(result.error || 'Wall evaluation failed.');
    return result;
}

export function mount(scene, base, isCurrent = () => true) {
    if (!isCurrent()) return Promise.resolve({superseded: true});
    window.__turbodashWallAcknowledge=acknowledge;
    const session = {identity: scene.identity, config: scene.host_config,
        state: scene.state, controller: null, isCurrent,auto:!!scene.auto_commit,
        controlFields:{control_values:scene.control_values,control_limits:scene.control_limits},
        nativeSession:Date.now()+'-'+(++sessionSerial),serial:0,acknowledgedSerial:0,
        sent:new Map(),committedKey:geometryKey(scene.state),overlay:scene.overlay};
    if(overlayPacket?.wall_identity===session.identity) session.overlay=overlayPacket;
    session.overlayVersion=1;
    current = session;
    window.dash_clientside.set_props('wall-apply', {disabled: true});
    // Dash may deliver several geometry generations while native mounting is
    // awaiting its first frame. Serialize that lifecycle and skip superseded
    // generations so the visible Figure and captured controller stay identical.
    const result = mounting.then(() => mountSession(session, scene, base));
    mounting = result.catch(() => {});
    return result;
}

async function mountSession(session, scene, base) {
    if (current !== session || !session.isCurrent()) return {superseded: true};
    if(scene.parameter_handles && rendered?.controller) {
        // Native selection/camera publication is debounced. Preserve the live
        // view while replacing only the regenerated engineering geometry.
        try {
            await rendered.controller.ready();
            if(current!==session || !session.isCurrent()) return {superseded:true};
            const previous=rendered.controller.snapshot();
            scene={...scene,state:{...scene.state,camera:previous.camera,active:previous.active}};
            session.state=scene.state;
        } catch (_) { /* The server scene already carries the last settled view. */ }
    }
    rendered?.cleanup?.();
    rendered?.engineering?.dispose();
    if(rendered) disposePatches(rendered);
    rendered?.svg?.remove();
    rendered?.controller?.dispose();
    rendered = null;
    try {
        const {mountFigure} = await import(base + '/assets/figure.js');
        if (current !== session || !session.isCurrent()) return {superseded: true};
        const root=document.getElementById('wall-editor-viewport');
        if(session.overlay || session.auto) await prepareOverlay(session,base,root);
        if(current!==session || !session.isCurrent()) return {superseded:true};
        session.controller = await mountFigure('wall-editor-viewport', scene, {
            inspect: (name, packet) => post(base, '/inspect', {config: session.config, name, packet}),
            evaluate: async (name, packet) => {
                return evaluateNative(session,async()=>{
                    const result = await post(base, '/evaluate', {
                        config: session.config, state: session.state, name, packet,
                    });
                    const bytes = Uint8Array.from(atob(result.vertices), c => c.charCodeAt(0));
                    return {...result, positions: new Float32Array(bytes.buffer)};
                });
            },
            scenes: async state => {
                session.state = state;
                return post(base, '/scenes', {config: session.config, state});
            },
            onState: state => {
                if (current !== session || !session.isCurrent()) return;
                acceptNativeState(session,state);
            },
        });
        if (current !== session || !session.isCurrent()) {
            session.controller.dispose();
            return {superseded: true};
        }
        rendered = session;
        if(scene.parameter_handles) {
            const {installHandles}=await import(base+'/handles.mjs');
            if(current!==session || !session.isCurrent()) return {superseded:true};
            session.sendEngineering=body=>{
                const serial=++session.serial;
                session.sent.set(serial,{key:geometryKey(session.state),command:body.commit,...body.history});
                pending(session,true);
                window.dash_clientside.set_props('wall-commit',{data:{automatic:true,
                    native_session:session.nativeSession,serial,identity:session.identity,
                    source_wall_key:wallKey(session.config),...body.commit,nonce:Date.now()}});
            };
            session.engineering=installHandles(session,scene.parameter_handles,{
                post:body=>post(base,'/parameter',body),
                controlPoints:scene.wall_control_points,
                preview:(packet,options)=>window.__impellerPreviewFields?.(packet,
                    options?.disposed ? {...options,restore:current?.controlFields}:options),
                commit:session.sendEngineering,
                busy:()=>session.pending || !session.isCurrent(),
                pending:value=>pending(session,value),
            });
        }
        if(session.auto) pending(session,false);
        if(session.overlay || session.auto) {
            session.svg=document.createElementNS('http://www.w3.org/2000/svg','svg');
            session.svg.id='wall-editor-overlay';session.svg.setAttribute('aria-hidden','true');
            Object.assign(session.svg.style,{position:'absolute',inset:'0',width:'100%',height:'100%',
                pointerEvents:'none',zIndex:'2',overflow:'hidden'});
            root.querySelector('.nrb-canvas').append(session.svg);
            session.controller.setMarkersVisible(false);
            session.owner?.render();
        }
        session.cleanup = coordinatePolicy(document.getElementById('wall-editor-viewport'));
        if (current === session && session.isCurrent()) window.dash_clientside.set_props('wall-apply', {disabled: false});
        return {mounted: true, identity: scene.identity};
    } catch (error) {
        if (current === session && session.isCurrent()) window.dash_clientside.set_props('wall-notice', {
            children: 'Editor unavailable: ' + error.message,
        });
        return {error: error.message};
    }
}

export async function capture() {
    const session = current;
    if (!session?.controller) return {error: 'Wait for the wall editor to load.'};
    if (!session.isCurrent()) return {error: 'Engineering inputs changed. Wait for the refreshed editor before applying.'};
    window.dash_clientside.set_props('wall-apply', {disabled: true});
    try {
        await session.controller.ready();
        if (current !== session || !session.isCurrent()) throw new Error('Engineering inputs changed. Apply after the editor refreshes.');
        return {identity: session.identity, state: session.controller.snapshot(), nonce: Date.now()};
    } catch (error) {
        return {error: error.message, nonce: Date.now()};
    } finally {
        if (current === session && session.isCurrent()) window.dash_clientside.set_props('wall-apply', {disabled: false});
    }
}
