"""Physics-disabled, two-RGB-view replay. Source files are opened read-only.

Run with the Isaac Python interpreter; --audit-only does not start SimulationApp.
Frames are lossless PNG pairs, atomically published with hashes and calibration.
"""
import argparse
import concurrent.futures
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time
import traceback
import threading

import numpy as np
from scipy.spatial.transform import Rotation

CAMERAS = ('cam_high', 'cam_right_wrist')
VERSION = 1
W, H = 640, 480
LOG_LOCK = threading.Lock()


def sha(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for b in iter(lambda: f.read(4 << 20), b''):
            h.update(b)
    return h.hexdigest()


def atomic_json(path, value):
    path = Path(path)
    tmp = path.with_name(f'{path.name}.tmp.{os.getpid()}.{threading.get_ident()}')
    with tmp.open('w') as f:
        json.dump(value, f, indent=2, ensure_ascii=False)
        f.write('\n'); f.flush(); os.fsync(f.fileno())
    os.replace(tmp, path)


def log(event, **kw):
    with LOG_LOCK:
        sys.stdout.write(json.dumps(dict(time=time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()), event=event, **kw))+'\n');sys.stdout.flush()


class WorkerTimeout(RuntimeError):
    pass


class WorkerCancelled(RuntimeError):
    pass


def supervise(command, status_path, frame_timeout=20., startup_timeout=180., shutdown_timeout=60., poll_seconds=.25, stop_event=None):
    """Bound native renderer waits from the parent, even if Python cannot interrupt them."""
    process=subprocess.Popen(command)
    launched=time.monotonic()
    try:
        while process.poll() is None:
            if stop_event is not None and stop_event.is_set():raise WorkerCancelled('Another worker failed; stopping cleanly')
            status=None
            try:
                s=json.loads(status_path.read_text())
                if s.get('pid')==process.pid:status=s
            except (OSError,ValueError):pass
            elapsed=time.monotonic()-launched
            limit=startup_timeout;phase='initializing'
            if status:
                phase=status.get('state','initializing')
                if phase=='frame':
                    elapsed=time.time()-status['frame_started_wall'];limit=frame_timeout
                elif phase=='closing':
                    elapsed=time.time()-status['updated_wall'];limit=shutdown_timeout
                elif phase=='between_frames':
                    elapsed=time.time()-status['updated_wall'];limit=frame_timeout
            if elapsed>limit:
                log('WORKER_TIMEOUT',pid=process.pid,elapsed=elapsed,limit=limit,status=status)
                # Registered inside real workers: dump the Python call stack before terminating.
                import signal
                try:os.kill(process.pid,signal.SIGUSR1)
                except ProcessLookupError:pass
                time.sleep(.1)
                raise WorkerTimeout(f'{phase} exceeded {limit}s; last status={status}')
            time.sleep(poll_seconds)
        return process.returncode
    finally:
        if process.poll() is None:
            process.terminate()
            try:process.wait(timeout=5)
            except subprocess.TimeoutExpired:process.kill();process.wait(timeout=5)


def space(args, additional=0):
    free = shutil.disk_usage(args.output).free
    if free < args.min_free_gb * 2**30 + additional:
        raise RuntimeError(f'Insufficient disk: free={free}, reserve={args.min_free_gb} GiB, additional={additional}')


def transform(spec):
    t = np.eye(4)
    t[:3, :3] = Rotation.from_euler('xyz', spec['rpy_rad']).as_matrix()
    t[:3, 3] = spec['xyz_m']
    return t


def intrinsics(fov):
    f = W / (2 * np.tan(np.deg2rad(fov / 2)))
    return np.array([[f, 0, W / 2], [0, f, H / 2], [0, 0, 1.]])


def roi_arg(s):
    if s == 'auto':
        return s
    r = [int(x) for x in s.split(',')]
    if len(r) != 4 or not (0 <= r[0] < r[2] <= W and 0 <= r[1] < r[3] <= H):
        raise argparse.ArgumentTypeError('ROI must be x0,y0,x1,y1 within 640x480')
    return r


def dataset_digest(ds):
    h = hashlib.sha256()
    if ds.shape == ():
        h.update(np.asarray(ds[()]).tobytes())
    else:
        for i in range(0, len(ds), 128):
            a = ds[i:i+128]
            if a.dtype.kind in 'fc' and not np.isfinite(a).all():
                raise RuntimeError('Nonfinite numeric input: ' + ds.name)
            if a.dtype.kind in 'OSU':
                for v in a.flat:
                    b = v if isinstance(v, bytes) else str(v).encode()
                    h.update(len(b).to_bytes(8, 'little')); h.update(b)
            else:
                h.update(a.tobytes())
    return h.hexdigest()


def sensor_path(k):
    return k == 'calibration' or k.startswith(('calibration/', 'sensor_', 'observations/images', 'observations/depth', 'terminal/images', 'terminal/depth'))


def numeric_audit(source, target=None):
    """Read paused legacy writer's immutable numeric portion, never its sensor data."""
    import h5py
    records = {}
    with h5py.File(source, 'r', locking=False) as f:
        names = []
        f.visititems(lambda k, v: names.append(k) if isinstance(v, h5py.Dataset) and not sensor_path(k) else None)
        for k in names:
            records[k] = dict(shape=list(f[k].shape), dtype=str(f[k].dtype), sha256=dataset_digest(f[k]))
        if target:
            tmp = target.with_name(target.name + '.tmp')
            with h5py.File(tmp, 'w') as out:
                for k in names:
                    parent, _, leaf = k.rpartition('/')
                    g = out.require_group(parent) if parent else out
                    f.copy(f[k], g, name=leaf)
                out.attrs.update(camera_names=json.dumps(CAMERAS), timing='s_t before u_t; complete terminal observation', physics_recomputed=False)
                out.flush()
            with h5py.File(tmp, 'r') as check:
                for k, r in records.items():
                    if dataset_digest(check[k]) != r['sha256']:
                        raise RuntimeError('Numeric copy mismatch: ' + k)
            os.replace(tmp, target)
    return records


def discover(args):
    base = args.input.resolve()
    visionpro = getattr(args, 'visionpro', False)
    registered = {}
    if not visionpro:
        registry = json.loads((base / 'registry.json').read_text())
        registered = {int(r['episode_index']): r for r in registry['episodes']}
    candidates, ignored = {}, []
    for sub in (('raw',) if visionpro else ('raw', 'pending20')):
        for d in sorted((base / sub).glob('episode*')):
            try:
                m = json.loads((d / 'manifest.json').read_text())
                i = int(m['episode_index'])
                if not args.start <= i < args.stop:
                    continue
                r = json.loads((d / 'result.json').read_text())
                eligible = r.get('task_success')
                if visionpro:
                    eligible = r.get('capture_source') == 'visionpro' and m.get('result') == r and not m.get('sensor_complete')
                if (d / 'rejected.json').exists() or not m.get('numeric_complete') or not eligible or r.get('numeric_capture_failed'):
                    ignored.append(str(d)); continue
                if i in candidates:
                    raise RuntimeError(f'Duplicate completed episode {i}')
                files = {n: sha(d / n) for n in ('scene.usdc', 'trace.npz', 'scene_config.json', 'manifest.json', 'result.json')}
                with np.load(d / 'trace.npz', allow_pickle=False) as t:
                    n = int(m['transitions'])
                    for key in t.files:
                        a = t[key]
                        if a.dtype.kind in 'fc' and not np.isfinite(a).all():
                            raise RuntimeError(f'Nonfinite {d}/{key}')
                    for key in ('positions', 'quaternions', 'qpos', 'qvel', 'phases', 'sim_time', 'hand_qpos', 'command', 'actuator_effort', 'projected_joint_force', 'state14', 'wall_time_ns'):
                        if len(t[key]) != n+1:
                            raise RuntimeError(f'Missing states or terminal: {d}/{key}')
                    if t['qpos'].shape != (n+1, 38) or t['actions14'].shape != (n, 14) or t['commanded_qpos'].shape != (n,38):
                        raise RuntimeError('Invalid state/action dimensions: ' + str(d))
                    if not np.allclose(np.diff(t['sim_time']), 1 / m['control_hz'], atol=1e-7):
                        raise RuntimeError('Invalid source timestamps')
                    if not np.allclose(np.linalg.norm(t['quaternions'], axis=-1), 1, atol=1e-4):
                        raise RuntimeError('Invalid recorded quaternion')
                    timestamps = [float(t['sim_time'][0]), float(t['sim_time'][-1])]
                h5 = d / m.get('hdf5', f'episode_{i:06d}.hdf5')
                nr = numeric_audit(h5)
                for k, shape in {'raw/observations/qpos': [n+1,38], 'raw/observations/positions':[n+1,45,3], 'raw/physics_240hz/qpos':[n*10,38], 'raw/physics_240hz/positions':[n*10,45,3], 'action':[n,14]}.items():
                    if nr[k]['shape'] != shape:
                        raise RuntimeError(f'Incomplete physical records {d}/{k}')
                import h5py
                with np.load(d/'trace.npz') as t, h5py.File(h5,'r',locking=False) as h:
                    for tk,hk in [('positions','raw/observations/positions'),('quaternions','raw/observations/quaternions'),('qpos','raw/observations/qpos'),('sim_time','raw/observations/sim_time'),('actions14','action')]:
                        if not np.array_equal(t[tk],h[hk][:]):
                            raise RuntimeError('HDF5/trace mismatch: '+str(d)+'/'+tk)
                    if m.get('sensor_complete'):
                        cameras=json.loads((d/'scene_config.json').read_text())['observation_cameras']
                        for name,specname in [('cam_high','head'),('cam_right_wrist','wrist_right')]:
                            K=intrinsics(cameras[specname]['horizontal_fov_deg'])
                            if not np.array_equal(K,h['calibration/'+name+'/K'][:]):
                                raise RuntimeError('Native calibration disagrees with recorded camera')
                        if not np.array_equal(transform(cameras['head']),h['calibration/cam_high/T_world_optical'][0]):
                            raise RuntimeError('High camera pose disagrees with original recording')
                if i in registered and (base/registered[i]['raw_path']).resolve() != d.resolve():
                    raise RuntimeError('Registry path disagrees with actual input')
                candidates[i] = dict(index=i, source=str(d.resolve()), hashes=files, observations=n+1, transitions=n, hz=m['control_hz'], numeric_file=str(h5.resolve()), numeric_records=nr, registered=i in registered, sensor_complete=m.get('sensor_complete',False), timestamps=timestamps)
                log('INPUT_VERIFIED', episode=i, observations=n+1, numeric_datasets=len(nr))
            except FileNotFoundError:
                ignored.append(str(d))
    missing = set(range(args.start,args.stop)) - candidates.keys()
    if missing:
        raise RuntimeError(f'Missing completed episodes {sorted(missing)}; ignored {ignored}')
    return [candidates[i] for i in sorted(candidates)], ignored


def crop_audit(episodes):
    """All-frame conservative projection of visible right hand, carrot and basket.

    Mesh convex hull vertices retain exact projective extrema. No frame sampling.
    Local meshes follow their nearest recorded rigid body, including finger links.
    """
    from pxr import Usd, UsdGeom
    from scipy.spatial import ConvexHull, QhullError
    candidate = [142,104,462,344]
    reports = []
    union_lo, union_hi = np.array([np.inf,np.inf]), np.array([-np.inf,-np.inf])
    for e in episodes:
        d=Path(e['source']); t=np.load(d/'trace.npz'); paths=list(t['paths'])
        stage=Usd.Stage.Open(str(d/'scene.usdc'))
        if stage is None: raise RuntimeError('Unreadable saved USD: '+str(d))
        for p in paths:
            if not stage.GetPrimAtPath(str(p)).IsValid(): raise RuntimeError('Trace body absent in scene: '+str(p))
        spec=json.loads((d/'scene_config.json').read_text())['observation_cameras']['head']
        camera=transform(spec); K=intrinsics(spec['horizontal_fov_deg'])
        camR=camera[:3,:3]; campos=camera[:3,3]
        bounds_lo=np.full((e['observations'],2),np.inf); bounds_hi=-bounds_lo.copy()
        count=0
        for prim in stage.Traverse():
            p=str(prim.GetPath())
            if prim.GetTypeName()!='Mesh' or not (p.startswith('/World/Carrot') or p.startswith('/World/TrayBody') or ('/Arm_right/' in p and ('/SG100' in p or p.endswith('/flange_link')))):
                continue
            im=UsdGeom.Imageable(prim)
            if im.ComputeVisibility()=='invisible' or im.ComputePurpose() in ('guide','proxy'): continue
            points=np.asarray(UsdGeom.Mesh(prim).GetPointsAttr().Get(),dtype=float)
            if len(points)<1:continue
            meshT=np.asarray(UsdGeom.Xformable(prim).ComputeLocalToWorldTransform(Usd.TimeCode.Default())).T
            ancestors=[(len(str(v)),j) for j,v in enumerate(paths) if p==v or p.startswith(str(v)+'/')]
            if ancestors:
                j=max(ancestors)[1]
                bodyT=np.asarray(UsdGeom.Xformable(stage.GetPrimAtPath(str(paths[j]))).ComputeLocalToWorldTransform(Usd.TimeCode.Default())).T
                rel=np.linalg.inv(bodyT)@meshT
                points=points@rel[:3,:3].T+rel[:3,3]
            else:j=None
            try: points=points[ConvexHull(points).vertices]
            except QhullError:pass
            for a in range(0,e['observations'],32):
                b=min(a+32,e['observations'])
                if j is None:
                    world=np.broadcast_to(points@meshT[:3,:3].T+meshT[:3,3],(b-a,len(points),3))
                else:
                    q=t['quaternions'][a:b,j]; R=Rotation.from_quat(q[:,[1,2,3,0]]).as_matrix()
                    world=np.einsum('tij,vj->tvi',R,points)+t['positions'][a:b,j,None,:]
                optical=(world-campos)@camR
                if (optical[...,2]<=.01).any():raise RuntimeError('Audit geometry behind camera')
                xy=optical[...,:2]/optical[...,2,None]*K[0,0]+[320,240]
                bounds_lo[a:b]=np.minimum(bounds_lo[a:b],xy.min(axis=1));bounds_hi[a:b]=np.maximum(bounds_hi[a:b],xy.max(axis=1))
            count+=1
        if not count or not np.isfinite(bounds_lo).all():raise RuntimeError('Empty crop audit')
        lo=bounds_lo.min(axis=0);hi=bounds_hi.max(axis=0)
        union_lo=np.minimum(union_lo,lo);union_hi=np.maximum(union_hi,hi)
        bad=np.flatnonzero((bounds_lo[:,0]<candidate[0])|(bounds_lo[:,1]<candidate[1])|(bounds_hi[:,0]>=candidate[2])|(bounds_hi[:,1]>=candidate[3]))
        reports.append(dict(episode=e['index'], observations=e['observations'], meshes=count, all_frame_pixel_bounds=[*lo.tolist(),*hi.tolist()], candidate_failing_frames=int(len(bad)), first_failing_source_frame=int(bad[0]) if len(bad) else None, phases=list(dict.fromkeys(map(str,t['phases'])))))
        log('CROP_AUDITED', **{k:reports[-1][k] for k in ('episode','all_frame_pixel_bounds','candidate_failing_frames')})
        t.close();del stage
    needed=[max(0,int(np.floor(union_lo[0]-8))),max(0,int(np.floor(union_lo[1]-8))),min(W,int(np.ceil(union_hi[0]+8))),min(H,int(np.ceil(union_hi[1]+8)))]
    if np.all(union_lo>=np.array(candidate[:2])+8) and np.all(union_hi<np.array(candidate[2:])-8):
        selected=candidate
    else:
        # One fixed rectangle for the entire job; round outward to codec-friendly even sizes.
        selected=[needed[0]//2*2,needed[1]//2*2,min(W,(needed[2]+1)//2*2),min(H,(needed[3]+1)//2*2)]
    return dict(candidate_high_roi=candidate, selected_high_roi=selected, margin_px=8, audited_frames=sum(e['observations'] for e in episodes), method='visible mesh convex hull projection; every state; all task phases; right hand + carrot + basket', per_episode=reports, right_wrist_roi=[0,0,W,H], native_out_of_frame=bool((union_lo<0).any() or (union_hi>[W,H]).any()))


def frame_valid(path, job_hash, e, i):
    from PIL import Image
    try:
        if sha(path/'frame.json') != (path/'frame.sha256').read_text().strip():return False
        m=json.loads((path/'frame.json').read_text())
        if m['job_hash']!=job_hash or m['source_frame']!=i or m['camera_names']!=list(CAMERAS) or set(m['cameras'])!=set(CAMERAS) or not m['complete']:return False
        for name,c in m['cameras'].items():
            f=path/(name+'.png')
            if sha(f)!=c['png_sha256'] or not c['valid']:return False
            with Image.open(f) as im:
                a=np.asarray(im)
                if a.shape!=(c['resolution'][1],c['resolution'][0],3) or a.dtype!=np.uint8 or a.std()<1 or hashlib.sha256(a.tobytes()).hexdigest()!=c['rgb_sha256']:return False
        return m['terminal_observation']==(i==e['transitions'])
    except (OSError,KeyError,ValueError):return False


def make_video(args,e,d,job_hash):
    from PIL import Image, ImageDraw
    import imageio.v2 as imageio
    import imageio_ffmpeg
    final=d/f"expert_{e['index']:06d}.mp4";tmp=d/f"expert_{e['index']:06d}.tmp.mp4"
    rois=args.rois; widths=[r[2]-r[0] for r in rois.values()]; heights=[r[3]-r[1] for r in rois.values()]
    ww=sum(widths);hh=max(heights)+32
    ww=(ww+1)//2*2;hh=(hh+1)//2*2
    space(args,ww*hh*3*4)
    with imageio.get_writer(str(tmp),fps=e['hz'],codec='libx264',quality=8,macro_block_size=2,ffmpeg_log_level='error',ffmpeg_params=['-movflags','+faststart']) as writer:
        for i in range(e['observations']):
            if not frame_valid(d/'frames'/f'{i:06d}',job_hash,e,i):raise RuntimeError('Video source frame failed validation')
            canvas=Image.new('RGB',(ww,hh),(18,23,30));draw=ImageDraw.Draw(canvas);x=0
            for name in CAMERAS:
                with Image.open(d/'frames'/f'{i:06d}'/(name+'.png')) as im:
                    canvas.paste(im,(x,32));draw.text((x+5,8),f'{name} | source {i} | {i/e["hz"]:.3f}s',fill='white');x+=im.width
            writer.append_data(np.asarray(canvas))
            if i%120==0:space(args);log('VIDEO_ENCODING',episode=e['index'],source_frame=i)
    # Full decode, rather than trusting the container's advertised frame count.
    reader=imageio_ffmpeg.read_frames(str(tmp),pix_fmt='rgb24');meta=next(reader);count=sum(1 for _ in reader)
    if count!=e['observations'] or tuple(meta['size'])!=(ww,hh):raise RuntimeError('Encoded video failed full decode validation')
    os.replace(tmp,final)
    return dict(file=final.name,sha256=sha(final),frames=count,fps=e['hz'],resolution=[ww,hh])


def worker(args,plan,frame_indices=None):
    from PIL import Image
    import fcntl
    if args.spp!=plan['settings']['spp']:raise ValueError('Worker SPP differs from immutable output plan')
    e=next(e for e in plan['episodes'] if e['index']==args.worker)
    source=Path(e['source']);d=args.output/f"episode_{e['index']:06d}";d.mkdir(exist_ok=True);(d/'frames').mkdir(exist_ok=True)
    worker_lock=(d/'.worker.lock').open('a');fcntl.flock(worker_lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    import faulthandler,signal
    faulthandler.enable()
    faulthandler.register(signal.SIGUSR1,all_threads=False,chain=False)
    status=dict(pid=os.getpid(),episode=e['index'],state='initializing')
    def heartbeat(**kw):
        status.update(kw);status['updated_wall']=time.time();atomic_json(d/'worker_status.json',status)
    heartbeat()
    job_hash=plan['job_hash'];args.rois=plan['settings']['rois']
    for name,h in e['hashes'].items():
        if sha(source/name)!=h:raise RuntimeError('Source changed since preflight: '+name)
    if (d/'manifest.json').exists() and not args.resume:raise RuntimeError('Output exists; use --resume')
    if not (d/'numeric.hdf5').exists():
        records=numeric_audit(Path(e['numeric_file']),d/'numeric.hdf5')
        if records!=e['numeric_records']:raise RuntimeError('Source numerical records changed')
    else:
        if numeric_audit(d/'numeric.hdf5')!=e['numeric_records']:raise RuntimeError('Derived numeric file corrupted')
    if not (d/'trace.npz').exists():
        shutil.copyfile(source/'trace.npz',d/'trace.npz.tmp');os.replace(d/'trace.npz.tmp',d/'trace.npz')
    if sha(d/'trace.npz')!=e['hashes']['trace.npz']:raise RuntimeError('Output trace differs from source')
    requested=list(range(e['observations'])) if frame_indices is None else sorted(set(frame_indices))
    if not requested or requested[0]<0 or requested[-1]>=e['observations']:raise ValueError('Invalid preview frame range')
    pending=[i for i in requested if not frame_valid(d/'frames'/f'{i:06d}',job_hash,e,i)]
    log('RESUME_SCAN',episode=e['index'],validated=len(requested)-len(pending),remaining=len(pending))
    if pending:
        from isaacsim import SimulationApp
        launch={'headless':True,'disable_viewport_updates':True,'extra_args':['--/rtx/verifyDriverVersion/enabled=false']}
        app=SimulationApp(launch)
        import omni.usd, omni.replicator.core as rep, carb
        from pxr import UsdGeom,Gf,Sdf
        code=1
        try:
            t=np.load(source/'trace.npz');cfg=json.loads((source/'scene_config.json').read_text())
            ctx=omni.usd.get_context()
            if not ctx.open_stage(str(source/'scene.usdc')):raise RuntimeError('Cannot open saved scene')
            stage=ctx.get_stage();remove=[]
            for layer in stage.GetLayerStack():layer.SetPermissionToSave(False)
            for p in stage.Traverse():
                if 'Joint' in p.GetTypeName() or p.GetTypeName()=='PhysicsScene':remove.append(p.GetPath())
                p.SetMetadata('apiSchemas',Sdf.TokenListOp.CreateExplicit([]))
            for p in remove:stage.RemovePrim(p)
            # No timeline.play, World.step, PhysX step, joint command, or stage save.
            ops=[]
            for path in t['paths']:
                x=UsdGeom.Xformable(stage.GetPrimAtPath(str(path)));x.ClearXformOpOrder();x.SetResetXformStack(True)
                ops.append((x.AddTranslateOp(opSuffix='offline_replay'),x.AddOrientOp(opSuffix='offline_replay')))
            paths=list(t['paths']);j=next(i for i,p in enumerate(paths) if '/Arm_right/' in p and p.endswith('/flange_link'))
            specs=cfg['observation_cameras'];head=transform(specs['head']);wrist=transform(specs['wrist_right']);F=np.diag([1.,-1.,-1.,1.])
            anns={};camera_ops={};Ks={};products=[]
            # Remove existing camera prims from the in-memory stage only. Models remain visible.
            for p in list(stage.Traverse()):
                if p.GetTypeName()=='Camera':stage.RemovePrim(p.GetPath())
            for name in CAMERAS:
                cp='/World/OfflineSensors/'+name;cam=UsdGeom.Camera.Define(stage,cp)
                spec=specs['head' if name=='cam_high' else 'wrist_right'];fov=spec['horizontal_fov_deg'];focal=24.;aperture=2*focal*np.tan(np.deg2rad(fov/2))
                cam.CreateFocalLengthAttr(focal);cam.CreateHorizontalApertureAttr(float(aperture));cam.CreateVerticalApertureAttr(float(aperture*H/W));cam.CreateClippingRangeAttr(Gf.Vec2f(.01,5.))
                x=UsdGeom.Xformable(cam);x.ClearXformOpOrder();camera_ops[name]=x.AddTransformOp();Ks[name]=intrinsics(fov)
                rp=rep.create.render_product(cp,(W,H));a=rep.AnnotatorRegistry.get_annotator('rgb');a.attach(rp);anns[name]=a;products.append(rp)
            settings=carb.settings.get_settings();rep.settings.set_render_pathtraced(samples_per_pixel=args.spp)
            settings.set('/rtx/pathtracing/spp',args.spp);settings.set('/rtx/pathtracing/totalSpp',args.spp)
            def settings_check():
                for key in ('enabled','temporalMode/enabled','AOV'):settings.set('/rtx/pathtracing/optixDenoiser/'+key,False)
                settings.set('/rtx/post/tvNoise/enabled',False);settings.set('/rtx/post/filmGrain/enabled',False)
                if settings.get('/rtx/rendermode')!='PathTracing' or settings.get('/rtx/pathtracing/spp')!=args.spp or settings.get('/rtx/pathtracing/totalSpp')!=args.spp:
                    raise RuntimeError('PathTracing/SPP settings did not stick')
            def place(i):
                for b,(p,qop) in enumerate(ops):
                    p.Set(Gf.Vec3d(*map(float,t['positions'][i,b])));q=t['quaternions'][i,b];qop.Set(Gf.Quatf(float(q[0]),Gf.Vec3f(*map(float,q[1:]))))
                q=t['quaternions'][i,j];body=np.eye(4);body[:3,:3]=Rotation.from_quat(q[[1,2,3,0]]).as_matrix();body[:3,3]=t['positions'][i,j]
                poses={'cam_high':head,'cam_right_wrist':body@wrist}
                for name,T in poses.items():camera_ops[name].Set(Gf.Matrix4d((T@F).T.tolist()))
                return poses
            place(pending[0]);settings_check()
            for _ in range(2):rep.orchestrator.step(rt_subframes=1,pause_timeline=True)
            for i in pending:
                space(args,10<<20);started=time.monotonic();last_error=None;timings={}
                heartbeat(state='frame',source_frame=i,frame_started_wall=time.time(),stage='place')
                def timed(stage_name,operation):
                    heartbeat(stage=stage_name);begin=time.monotonic()
                    result=operation();timings[stage_name]=timings.get(stage_name,0.)+time.monotonic()-begin
                    return result
                for attempt in range(args.retries):
                    try:
                        poses=timed('place',lambda:place(i))
                        timed('app_update',app.update);settings_check()
                        timed('render',lambda:rep.orchestrator.step(rt_subframes=1,pause_timeline=True))
                        settings_check()
                        heartbeat(stage='readback');begin=time.monotonic()
                        images={}
                        for name in CAMERAS:
                            rgb=np.ascontiguousarray(np.asarray(anns[name].get_data())[...,:3])
                            if rgb.shape!=(H,W,3) or rgb.dtype!=np.uint8 or rgb.std()<1:raise RuntimeError(f'Invalid RGB {name} frame {i}')
                            x0,y0,x1,y1=args.rois[name];images[name]=rgb[y0:y1,x0:x1].copy()
                        timings['readback']=time.monotonic()-begin
                        break
                    except Exception as ex:
                        last_error=ex;log('RENDER_RETRY',episode=e['index'],source_frame=i,attempt=attempt+1,error=str(ex))
                else:raise RuntimeError(f'Frame {i} failed {args.retries} times') from last_error
                heartbeat(stage='png_write_and_validation');begin=time.monotonic()
                tmp=d/'frames'/f'.{i:06d}.tmp';tmp.mkdir(exist_ok=True)
                fm=dict(complete=True,job_hash=job_hash,camera_names=list(CAMERAS),source_frame=i,sim_time=float(t['sim_time'][i]),source_wall_time_ns=int(t['wall_time_ns'][i]),phase=str(t['phases'][i]),terminal_observation=i==e['transitions'],observation_before_action=i<e['transitions'],renderer='PathTracing',spp=args.spp,cameras={})
                for name,a in images.items():
                    p=tmp/(name+'.png');Image.fromarray(a).save(p,compress_level=2)
                    with p.open('rb') as f:os.fsync(f.fileno())
                    K=Ks[name].copy();r=args.rois[name];K[0,2]-=r[0];K[1,2]-=r[1]
                    fm['cameras'][name]=dict(valid=True,roi=r,native_resolution=[W,H],resolution=[a.shape[1],a.shape[0]],K_native=Ks[name].tolist(),K=K.tolist(),T_world_optical=poses[name].tolist(),png_sha256=sha(p),rgb_sha256=hashlib.sha256(a.tobytes()).hexdigest())
                atomic_json(tmp/'frame.json',fm)
                with (tmp/'frame.sha256').open('w') as f:
                    f.write(sha(tmp/'frame.json')+'\n');f.flush();os.fsync(f.fileno())
                if not frame_valid(tmp,job_hash,e,i):raise RuntimeError('Temporary frame failed verification')
                final=d/'frames'/f'{i:06d}'
                if final.exists():os.replace(final,d/'frames'/f'.{i:06d}.invalid.{time.time_ns()}')
                os.replace(tmp,final)
                timings['png_write_and_validation']=time.monotonic()-begin
                progress=dict(episode=e['index'],source_frame=i,total_observations=e['observations'],remaining=e['observations']-i-1,remaining_in_batch=sum(k>i for k in pending),seconds=time.monotonic()-started,phase=fm['phase'],state='rendering',timings=timings)
                atomic_json(d/'progress.json',progress);atomic_json(args.output/'progress.json',progress);log('FRAME_COMPLETE',**progress)
                heartbeat(state='between_frames',stage='frame_complete')
            t.close();code=0
        finally:
            heartbeat(state='closing',stage='app_close');app.close(exit_code=code)
    # SimulationApp.close may exit the interpreter. Finalization is performed by the controller.


def finalize(args,e,plan):
    d=args.output/f"episode_{e['index']:06d}";args.rois=plan['settings']['rois']
    if not all(frame_valid(d/'frames'/f'{i:06d}',plan['job_hash'],e,i) for i in range(e['observations'])):
        raise RuntimeError(f'Episode {e["index"]}: incomplete frames after worker exit')
    manifest_path=d/'manifest.json'
    if manifest_path.exists():
        m=json.loads(manifest_path.read_text());v=d/m['video']['file']
        if m['job_hash']==plan['job_hash'] and m.get('complete') and v.exists() and sha(v)==m['video']['sha256']:
            log('EPISODE_ALREADY_COMPLETE',episode=e['index']);return m
    video=make_video(args,e,d,plan['job_hash'])
    for name,h in e['hashes'].items():
        if sha(Path(e['source'])/name)!=h:raise RuntimeError('Source changed during rendering: '+name)
    m=dict(schema='offline_rgb2_v1',complete=True,job_hash=plan['job_hash'],episode_index=e['index'],camera_names=list(CAMERAS),observations=e['observations'],transitions=e['transitions'],terminal_observations=1,control_hz=e['hz'],timing='s_t before u_t; terminal s_N retained',settings=plan['settings'],source=e,numeric_file='numeric.hdf5',trace_file='trace.npz',video=video,physics_recomputed=False,cleaning_applied=False,frame_metadata='frames/{source_frame:06d}/frame.json')
    if 'batch_job_hash' in plan:m['batch_job_hash']=plan['batch_job_hash']
    atomic_json(manifest_path,m);log('EPISODE_COMPLETE',episode=e['index'],video=video['file']);return m


def render_episode(args,e,plan,stop_event):
    d=args.output/f"episode_{e['index']:06d}"
    for start in range(0,e['observations'],args.batch_size):
        if stop_event.is_set():raise WorkerCancelled('Batch scheduler cancelled')
        stop=min(start+args.batch_size,e['observations'])
        def batch_complete():return all(frame_valid(d/'frames'/f'{i:06d}',plan['job_hash'],e,i) for i in range(start,stop))
        if batch_complete():log('BATCH_ALREADY_COMPLETE',episode=e['index'],start=start,stop=stop);continue
        for attempt in range(args.max_worker_restarts+1):
            cmd=[sys.executable,'-u',str(Path(__file__).resolve()),'--input',str(args.input),'--output',str(args.output),'--spp',str(args.spp),'--worker',str(e['index']),'--min-free-gb',str(args.min_free_gb),'--retries',str(args.retries),'--frame-start',str(start),'--frame-stop',str(stop)]
            if getattr(args,'worker_plan',None) is not None:cmd.extend(['--worker-plan',str(args.worker_plan)])
            if args.resume:cmd.append('--resume')
            log('WORKER_START',episode=e['index'],start=start,stop=stop,attempt=attempt+1)
            try:
                rc=supervise(cmd,d/'worker_status.json',frame_timeout=args.max_frame_seconds,stop_event=stop_event)
                if rc:raise RuntimeError(f'Render worker exited {rc}')
                if not batch_complete():raise RuntimeError('Worker exited without validated complete batch')
                break
            except (WorkerTimeout,RuntimeError) as ex:
                if stop_event.is_set():raise
                log('WORKER_RECOVERY',episode=e['index'],start=start,stop=stop,attempt=attempt+1,error=str(ex))
                if attempt==args.max_worker_restarts:raise RuntimeError(f'Batch failed {attempt+1} times; progress retained') from ex
    if stop_event.is_set():raise WorkerCancelled('Finalization cancelled')
    # Per-episode options: finalizers do not mutate shared arguments across threads.
    import copy
    return finalize(copy.copy(args),e,plan)


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--input',type=Path,required=True,help='Dataset root containing raw/ and (for experts) registry.json')
    ap.add_argument('--visionpro', action='store_true', help='Replay completed Vision Pro recordings, including unsuccessful attempts')
    ap.add_argument('--output',type=Path,required=True)
    ap.add_argument('--spp',type=int,default=32)
    ap.add_argument('--high-roi',type=roi_arg,default='auto',help='auto audits all frames, or x0,y0,x1,y1')
    ap.add_argument('--right-wrist-roi',type=roi_arg,default=[0,0,W,H])
    ap.add_argument('--start',type=int,default=0);ap.add_argument('--stop',type=int,default=20,help='Exclusive episode index')
    ap.add_argument('--resume',action='store_true');ap.add_argument('--audit-only',action='store_true')
    ap.add_argument('--min-free-gb',type=float,default=3);ap.add_argument('--retries',type=int,default=3)
    ap.add_argument('--batch-size',type=int,default=192,help='Recycle simulator after this many source observations')
    ap.add_argument('--workers',type=int,default=2,help='Parallel episodes; each worker has an isolated simulator')
    ap.add_argument('--max-frame-seconds',type=float,default=20)
    ap.add_argument('--max-worker-restarts',type=int,default=2)
    ap.add_argument('--worker',type=int,default=None,help=argparse.SUPPRESS)
    ap.add_argument('--worker-plan',type=Path,default=None,help=argparse.SUPPRESS)
    ap.add_argument('--frame-start',type=int,default=None,help=argparse.SUPPRESS)
    ap.add_argument('--frame-stop',type=int,default=None,help=argparse.SUPPRESS)
    args=ap.parse_args();args.input=args.input.resolve();args.output=args.output.resolve()
    if args.spp<1 or not 0<=args.start<args.stop or not 1<=args.retries<=5 or args.min_free_gb<1:ap.error('Invalid range, SPP, retries or disk reserve')
    if args.batch_size<1 or args.max_frame_seconds<=0 or not 0<=args.max_worker_restarts<=5:ap.error('Invalid batch size, frame timeout, or restart limit')
    if not 1<=args.workers<=2:ap.error('Use one or two rendering workers on this host')
    if args.right_wrist_roi=='auto':ap.error('Wrist ROI must be explicit; default is full frame')
    # Never allow a derived export to overlap a source capture directory or its ancestors.
    for capture_root in (args.input/'raw',args.input/'pending20'):
        if args.output==args.input or args.output==capture_root or capture_root in args.output.parents or args.output in capture_root.parents:
            ap.error('Output overlaps protected source data')
    args.output.mkdir(parents=True,exist_ok=True)
    if args.worker is not None:
        indices=None if args.frame_start is None else range(args.frame_start,args.frame_stop)
        worker(args,json.loads((args.worker_plan or args.output/'plan.json').read_text()),frame_indices=indices);return
    import fcntl
    lock=(args.output/'.render.lock').open('a');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    try:
        if (args.output/'error.json').exists():
            os.replace(args.output/'error.json',args.output/f'error.previous.{time.time_ns()}.json')
        space(args)
        episodes,ignored=discover(args)
        pp=args.output/'plan.json'
        previous=json.loads(pp.read_text()) if args.resume and pp.exists() else None
        if previous and previous['episodes']==episodes:
            audit=previous['crop_audit'];log('CROP_AUDIT_REUSED',observations=audit['audited_frames'])
        else:audit=crop_audit(episodes)
        high=audit['selected_high_roi'] if args.high_roi=='auto' else args.high_roi
        if args.high_roi!='auto':
            for r in audit['per_episode']:
                b=r['all_frame_pixel_bounds']
                if b[0]<high[0] or b[1]<high[1] or b[2]>=high[2] or b[3]>=high[3]:raise RuntimeError('Explicit high crop cuts audited task geometry')
        settings=dict(renderer='PathTracing',spp=args.spp,native_resolution=[W,H],camera_names=list(CAMERAS),rois=dict(zip(CAMERAS,(high,args.right_wrist_roi))),denoiser=False,depth=False,version=VERSION)
        identity=dict(settings=settings,sources=[dict(index=e['index'],hashes=e['hashes'],numeric_records=e['numeric_records']) for e in episodes])
        job_hash=hashlib.sha256(json.dumps(identity,sort_keys=True).encode()).hexdigest()
        plan=dict(job_hash=job_hash,settings=settings,episodes=episodes,ignored_incomplete=ignored,crop_audit=audit)
        if pp.exists():
            old=json.loads(pp.read_text())
            if not args.resume:raise RuntimeError('Existing output plan; pass --resume')
            if old['job_hash']!=job_hash:raise RuntimeError('Configuration/input changed; choose a new output directory')
        atomic_json(pp,plan);atomic_json(args.output/'crop_audit.json',audit)
        pixels=sum((r[2]-r[0])*(r[3]-r[1]) for r in settings['rois'].values())
        # PNG worst-case budget plus numeric copies and video; already-complete frames count toward allocated output.
        if not args.resume or not any(args.output.glob('episode_*/frames/[0-9]*')):
            space(args,int(sum(e['observations'] for e in episodes)*pixels*3*1.03+2*2**30))
        log('PREFLIGHT_COMPLETE',episodes=len(episodes),observations=sum(e['observations'] for e in episodes),settings=settings,free_gb=shutil.disk_usage(args.output).free/2**30)
        if args.audit_only:return
        atomic_json(args.output/'runtime.json',dict(controller_pid=os.getpid(),workers=args.workers,batch_size=args.batch_size,max_frame_seconds=args.max_frame_seconds,max_worker_restarts=args.max_worker_restarts,default_viewport_updates=False,script_sha256=sha(Path(__file__))))
        stop_event=threading.Event()
        pool=concurrent.futures.ThreadPoolExecutor(max_workers=args.workers)
        futures=[pool.submit(render_episode,args,e,plan,stop_event) for e in episodes]
        try:
            for f in concurrent.futures.as_completed(futures):f.result()
        except BaseException:
            stop_event.set()
            for f in futures:f.cancel()
            raise
        finally:pool.shutdown(wait=True,cancel_futures=True)
        atomic_json(args.output/'complete.json',dict(complete=True,job_hash=job_hash,episodes=len(episodes),videos=[f"episode_{e['index']:06d}/expert_{e['index']:06d}.mp4" for e in episodes],observations=sum(e['observations'] for e in episodes)))
        atomic_json(args.output/'progress.json',dict(state='complete',episodes=len(episodes)));log('ALL_COMPLETE',episodes=len(episodes))
    except BaseException as ex:
        atomic_json(args.output/'error.json',dict(error=str(ex),type=type(ex).__name__,time=time.time(),traceback=traceback.format_exc(),resume_command='Use the same CLI with --resume'))
        log('FATAL',error=str(ex));raise


if __name__=='__main__':main()
