"""Render EVERY recorded observation into lossless RGB/depth + calibrated ALOHA-style HDF5."""
import argparse,hashlib,json,sys,time
from pathlib import Path
import numpy as np
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
CAMERAS=('cam_high','cam_low','cam_left_wrist','cam_right_wrist')

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--input',type=Path,required=True)
    ap.add_argument('--samples',type=int,default=4)
    ap.add_argument('--preview-frame',type=int,default=None);args=ap.parse_args()
    if args.samples<1:ap.error('Positive sample count required')
    import fcntl
    export_lock=(args.input/'.sensor_export.lock').open('a')
    fcntl.flock(export_lock,fcntl.LOCK_EX)
    t=np.load(args.input/'trace.npz');m=json.loads((args.input/'manifest.json').read_text())
    episode_id=f"episode_{int(m.get('episode_index',0)):06d}"
    cfg=json.loads((args.input/'scene_config.json').read_text());N=m['transitions'];W,H=640,480
    if len(t['positions'])!=N+1:raise RuntimeError('Missing terminal observation')
    from isaacsim import SimulationApp
    import os
    launch={'headless':True}
    if os.environ.get('ISAAC_RTX_BYPASS_DRIVER_CHECK')=='1':launch['extra_args']=['--/rtx/verifyDriverVersion/enabled=false']
    app=SimulationApp(launch)
    import omni.usd,omni.replicator.core as rep,carb,h5py
    from pxr import Usd,UsdGeom,Gf,Sdf
    from scipy.spatial.transform import Rotation
    from PIL import Image,ImageDraw,ImageFont
    import imageio.v2 as imageio
    exit_code=0;writer=None;hf=None
    try:
        ctx=omni.usd.get_context();ctx.open_stage(str(args.input/'scene.usdc'));stage=ctx.get_stage()
        to_remove=[]
        for p in stage.Traverse():
            if 'Joint' in p.GetTypeName() or p.GetTypeName()=='PhysicsScene':to_remove.append(p.GetPath())
            p.SetMetadata('apiSchemas',Sdf.TokenListOp.CreateExplicit([]))
        for path in to_remove:stage.RemovePrim(path)
        ops=[]
        for path in t['paths']:
            x=UsdGeom.Xformable(stage.GetPrimAtPath(str(path)));x.ClearXformOpOrder();x.SetResetXformStack(True)
            ops.append((x.AddTranslateOp(opSuffix='sensor_replay'),x.AddOrientOp(opSuffix='sensor_replay')))
        F=np.diag([1.,-1.,-1.,1.]);paths=list(t['paths'])
        flange_ids={side:next(i for i,p in enumerate(paths) if f'/Arm_{side}/' in p and p.endswith('/flange_link')) for side in ('left','right')}
        def transform(xyz,rpy):
            a=np.eye(4);a[:3,:3]=Rotation.from_euler('xyz',rpy).as_matrix();a[:3,3]=xyz;return a
        specs=cfg['observation_cameras'];world_fixed={}
        world_fixed['cam_high']=transform(specs['head']['xyz_m'],specs['head']['rpy_rad'])
        look=Gf.Matrix4d().SetLookAt(Gf.Vec3d(1.1,1.3,1.15),Gf.Vec3d(0,.08,.85),Gf.Vec3d(0,0,1)).GetInverse()
        world_fixed['cam_low']=np.asarray(look).T@F
        local={s:transform(specs['wrist_'+s]['xyz_m'],specs['wrist_'+s]['rpy_rad']) for s in ('left','right')}
        fov={'cam_high':specs['head']['horizontal_fov_deg'],'cam_low':65.,
             'cam_left_wrist':specs['wrist_left']['horizontal_fov_deg'],
             'cam_right_wrist':specs['wrist_right']['horizontal_fov_deg']}
        hf=h5py.File(args.input/m.get('hdf5',episode_id+'.hdf5'),'r+')
        # An interrupted sensor pass can restart without changing any numeric data.
        for group in ['observations/images','observations/depth','calibration','terminal/images','terminal/depth','sensor_frame_sha256','sensor_render_wall_time_ns']:
            if group in hf:del hf[group]
        hf.attrs['complete']=False;hf.flush()
        stores={};products=[];ann=[];cal={};camera_ops={};frame_hashes=np.zeros((N+1,4),dtype='S64')
        for name in CAMERAS:
            path='/World/Sensors/'+name;cam=UsdGeom.Camera.Define(stage,path)
            focal=24.;aperture=2*focal*np.tan(np.deg2rad(fov[name]/2))
            cam.CreateFocalLengthAttr(focal);cam.CreateHorizontalApertureAttr(float(aperture))
            cam.CreateVerticalApertureAttr(float(aperture*H/W));cam.CreateClippingRangeAttr(Gf.Vec2f(.01,5.))
            x=UsdGeom.Xformable(cam);x.ClearXformOpOrder();camera_ops[name]=x.AddTransformOp()
            K=np.array([[W/(2*np.tan(np.deg2rad(fov[name]/2))),0,W/2],
                        [0,W/(2*np.tan(np.deg2rad(fov[name]/2))),H/2],[0,0,1]])
            hf.create_dataset('calibration/'+name+'/K',data=K)
            hf.create_dataset('calibration/'+name+'/resolution',data=[W,H])
            cal[name]=hf.create_dataset('calibration/'+name+'/T_world_optical',shape=(N+1,4,4),dtype='f8')
            stores[name]=(hf.create_dataset('observations/images/'+name,shape=(N,H,W,3),dtype='u1',chunks=(1,H,W,3),compression='gzip',compression_opts=1),
                          hf.create_dataset('observations/depth/'+name,shape=(N,H,W),dtype='f4',chunks=(1,H,W),compression='gzip',compression_opts=1))
            rp=rep.create.render_product(path,(W,H));rgb=rep.AnnotatorRegistry.get_annotator('rgb');rgb.attach(rp)
            depth=rep.AnnotatorRegistry.get_annotator('distance_to_image_plane');depth.attach(rp)
            products.append(rp);ann.append((rgb,depth))
        settings=carb.settings.get_settings()
        rep.settings.set_render_pathtraced(samples_per_pixel=args.samples)
        def no_denoiser():
            for key in ('enabled','temporalMode/enabled','AOV'):settings.set('/rtx/pathtracing/optixDenoiser/'+key,False)
            settings.set('/rtx/post/tvNoise/enabled',False);settings.set('/rtx/post/filmGrain/enabled',False)
        def place(i):
            for j,(p,q) in enumerate(ops):
                p.Set(Gf.Vec3d(*map(float,t['positions'][i,j])));qq=t['quaternions'][i,j]
                q.Set(Gf.Quatf(float(qq[0]),Gf.Vec3f(*map(float,qq[1:]))))
            for name in CAMERAS:
                if name in world_fixed:T=world_fixed[name]
                else:
                    side='left' if name=='cam_left_wrist' else 'right';j=flange_ids[side];q=t['quaternions'][i,j]
                    T=np.eye(4);T[:3,:3]=Rotation.from_quat(q[[1,2,3,0]]).as_matrix();T[:3,3]=t['positions'][i,j];T=T@local[side]
                camera_ops[name].Set(Gf.Matrix4d((T@F).T.tolist()));cal[name][i]=T
        place(0);no_denoiser()
        for _ in range(2):rep.orchestrator.step(rt_subframes=1,pause_timeline=True)
        font=ImageFont.truetype('/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf',18)
        writer=imageio.get_writer(str(args.input/('rig_preview.mp4' if args.preview_frame is not None else f"expert_{m['episode_index']:06d}.mp4")),fps=24,codec='libx264',quality=7,
                                  macro_block_size=16,ffmpeg_params=['-movflags','+faststart'])
        render_wall=[];phase_saved=set();image_valid=np.zeros((N+1,4),dtype=bool)
        indices=[args.preview_frame] if args.preview_frame is not None else range(N+1)
        for i in indices:
            place(i);app.update();no_denoiser();rep.orchestrator.step(rt_subframes=1,pause_timeline=True)
            rgb_images=[]
            for c,name in enumerate(CAMERAS):
                rgb=np.ascontiguousarray(np.asarray(ann[c][0].get_data())[...,:3])
                depth=np.asarray(ann[c][1].get_data()).reshape(H,W).astype(np.float32)
                if rgb.shape!=(H,W,3) or rgb.dtype!=np.uint8 or rgb.std()<1:
                    raise RuntimeError(f'Invalid RGB {name}, frame {i}')
                frame_hashes[i,c]=hashlib.sha256(rgb.tobytes()).hexdigest().encode();image_valid[i,c]=True
                if i<N:stores[name][0][i]=rgb;stores[name][1][i]=depth
                else:
                    hf.create_dataset('terminal/images/'+name,data=rgb,compression='gzip',compression_opts=1)
                    hf.create_dataset('terminal/depth/'+name,data=depth,compression='gzip',compression_opts=1)
                rgb_images.append(rgb)
            render_wall.append(time.time_ns())
            canvas=Image.new('RGB',(1280,1024),(18,23,30));d=ImageDraw.Draw(canvas)
            phase=str(t['phases'][i]);q=np.degrees(t['hand_qpos'][i])
            d.text((12,5),f'Expert {episode_id} | PiperX + SG100 | actual physics-state replay',font=font,fill='white')
            d.text((12,30),f'{i/24:.2f}s | {phase} | J1 {q[0]:.1f} J4 {q[3]:.1f} J9 {q[8]:.1f} | tray success: {m["result"].get("task_success",False)}',font=font,fill=(130,210,255))
            for c,im in enumerate(rgb_images):
                xy=((c%2)*640,64+(c//2)*480);canvas.paste(Image.fromarray(im),xy)
                d.rectangle([xy[0],xy[1],xy[0]+200,xy[1]+25],fill=(15,20,25));d.text((xy[0]+5,xy[1]+2),CAMERAS[c],font=font,fill='white')
            writer.append_data(np.asarray(canvas))
            if phase not in phase_saved:canvas.save(args.input/(phase+'.jpg'));phase_saved.add(phase)
            if i%120==0:print('SENSORS',i,'/',N,phase,flush=True);hf.flush()
        writer.close();writer=None
        if args.preview_frame is not None:
            hf.flush();print('RIG_PREVIEW_DONE',flush=True);return
        hf.create_dataset('sensor_frame_sha256',data=frame_hashes);hf.create_dataset('sensor_render_wall_time_ns',data=np.array(render_wall))
        hf.attrs.update(complete=True,rgb_storage='lossless RGB uint8 gzip; no overlays',depth_units='metres along optical Z; inf is background',
                        rgb_provenance='exact recorded state replay with physics removed, no resimulation',terminal_observation='terminal/ group')
        hf.flush();hf.close();hf=None
        m['sensor_complete']=True;m['camera_names']=list(CAMERAS);m['native_resolution']=[W,H]
        m['rgb_frames_per_camera']=N;m['terminal_rgb_per_camera']=1;m['depth_frames_per_camera']=N
        m['rgb_provenance']='Every s_t replayed exactly once with physics removed; lossless RGB/depth, no striding, extrinsics from recorded flange poses'
        m['sensor_samples_per_pixel']=args.samples;m['hdf5']=episode_id+'.hdf5';m['human_video']=f"expert_{m['episode_index']:06d}.mp4"
        (args.input/'manifest.json').write_text(json.dumps(m,indent=2)+'\n')
        print('EXPERT_SENSORS_DONE',N,'aligned transitions, four cameras plus terminal',flush=True)
    except Exception:
        exit_code=1
        import traceback;traceback.print_exc();raise
    finally:
        if writer is not None:writer.close()
        if hf is not None:hf.close()
        app.close(exit_code=exit_code)

if __name__=='__main__':main()
