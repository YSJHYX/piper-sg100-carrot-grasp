"""Render recorded body transforms without re-running physics or inventing a grasp."""
import argparse
import json
import sys
import subprocess
import time
from pathlib import Path
import numpy as np

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--input',type=Path,default=ROOT/'outputs/review_attempt')
    ap.add_argument('--stride',type=int,default=2)
    ap.add_argument('--images-only',action='store_true',help='Save native PNG pairs and per-frame calibration; no ffmpeg required')
    ap.add_argument('--resume',action='store_true',help='Verify and skip complete image pairs from the same plan')
    ap.add_argument('--frame-start',type=int,default=0)
    ap.add_argument('--frame-stop',type=int,help='Exclusive stop; default includes terminal observation')
    ap.add_argument('--preview-frame',type=int,default=None)
    ap.add_argument('--benchmark-frames',type=int,default=0,help='Measure a short consecutive-frame run starting at --preview-frame')
    ap.add_argument('--samples',type=int,default=32)
    ap.add_argument('--resolution',nargs=2,type=int,default=None,metavar=('WIDTH','HEIGHT'),
                    help='Native front/wrist PNG resolution; composed overview remains a preview')
    ap.add_argument('--camera-rig',choices=('front-wrist','overview-hand'),default='front-wrist')
    ap.add_argument('--scene-scale',type=float,default=1.,help='Visual-only task assembly scale about floor origin, kitchen preview only')
    ap.add_argument('--appearance',choices=('original','kitchen'),default='original')
    ap.add_argument('--draft',action='store_true',help='Fast 640x360 RTX realtime replay preview')
    ap.add_argument('--output',type=Path,help='Separate output directory; source recording stays unchanged')
    args=ap.parse_args()
    if args.stride < 1 or args.samples < 1: ap.error('--stride and --samples must be positive')
    if args.resolution is not None and any(v<160 or v>4096 or v%2 for v in args.resolution):
        ap.error('--resolution dimensions must be even and between 160 and 4096')
    if args.benchmark_frames and (args.preview_frame is None or not 1<=args.benchmark_frames<=10):
        ap.error('--benchmark-frames needs --preview-frame and a count from 1 to 10')
    if args.resume and not args.images_only: ap.error('--resume requires --images-only')
    if args.images_only and args.camera_rig!='front-wrist': ap.error('--images-only requires --camera-rig front-wrist')
    args.input=args.input.resolve()
    if not .8 <= args.scene_scale <= 1.25 or (args.scene_scale != 1. and args.appearance != 'kitchen'):
        ap.error('--scene-scale must be between 0.8 and 1.25 and requires --appearance kitchen')
    output=(args.output or args.input).resolve()
    output.mkdir(parents=True,exist_ok=True)
    trace=np.load(args.input/'trace.npz')
    result=json.loads((args.input/'result.json').read_text())
    from isaac.replay_io import sha256,atomic_json,prepare_plan,frame_complete,publish_frame,relocate_stage_assets,load_camera_rig
    camera_rig,camera_identity=load_camera_rig(args.input,ROOT)
    if args.resolution is None:args.resolution=camera_rig['resolution_px']
    print('CAMERA_PRESET',json.dumps(camera_identity),flush=True)
    stop=args.frame_stop if args.frame_stop is not None else len(trace['positions'])
    if not 0<=args.frame_start<stop<=len(trace['positions']):ap.error('Invalid frame range')
    if args.preview_frame is not None and not 0<=args.preview_frame<len(trace['positions']):ap.error('Invalid preview frame')
    indices=([args.preview_frame] if args.preview_frame is not None else
             sorted(set(range(args.frame_start,stop,args.stride)) | {stop-1}))
    if args.benchmark_frames:
        indices=list(range(args.preview_frame,min(len(trace['positions']),args.preview_frame+args.benchmark_frames)))
    all_indices=indices[:]
    job_hash=None
    if args.images_only:
        plan=dict(source_hashes={name:sha256(args.input/name) for name in ('scene.usdc','trace.npz')},
                  code_hashes={name:sha256(ROOT/'isaac'/name) for name in ('render_attempt.py','appearance.py','hand_appearance.py','replay_io.py')},
                  camera=camera_rig,camera_identity=camera_identity,
                  appearance=args.appearance,scene_scale=args.scene_scale,resolution=args.resolution,
                  samples=args.samples,draft=args.draft,physics_recomputed=False)
        job_hash=prepare_plan(output,plan,args.resume)
        if args.resume:indices=[i for i in indices if not frame_complete(output/'frames'/f'{i:06d}',job_hash)]
        print(f'FRAME_PLAN requested={len(all_indices)} remaining={len(indices)}',flush=True)
        if not indices:
            atomic_json(output/f'complete_{all_indices[0]:06d}_{all_indices[-1]:06d}.json',dict(job_hash=job_hash,frames=all_indices,complete=True))
            print('ALL_FRAMES_VERIFIED',output,flush=True);return

    from isaacsim import SimulationApp
    import os
    cfg={'headless':True,'disable_viewport_updates':True}
    if os.environ.get('ISAAC_RTX_BYPASS_DRIVER_CHECK')=='1':
        cfg['extra_args']=['--/rtx/verifyDriverVersion/enabled=false']
    app=SimulationApp(cfg)
    import omni.usd
    import omni.timeline
    import omni.replicator.core as rep
    from pxr import Usd,UsdGeom,Gf,Sdf
    from scipy.spatial.transform import Rotation
    from PIL import Image,ImageDraw,ImageFont
    import carb
    settings=carb.settings.get_settings()
    if args.draft:
        settings.set('/rtx/rendermode','RayTracedLighting')
        settings.set('/rtx/post/aa/op',0)
    else:
        rep.settings.set_render_pathtraced(samples_per_pixel=args.samples)
        settings.set('/rtx/pathtracing/spp',min(64,args.samples))
    settings.set('/rtx/pathtracing/optixDenoiser/enabled',False)
    exit_code = 0
    try:
        ctx=omni.usd.get_context()
        ctx.open_stage(str(args.input/'scene.usdc'))
        stage=ctx.get_stage()
        relocate_stage_assets(stage,ROOT)
        for layer in stage.GetLayerStack(): layer.SetPermissionToSave(False)
        # Remove all physical APIs and joint prims before any replay update.
        joints=[]
        for p in stage.Traverse():
            if 'Joint' in p.GetTypeName(): joints.append(p.GetPath())
            p.SetMetadata('apiSchemas',Sdf.TokenListOp.CreateExplicit([]))
        for path in joints: stage.RemovePrim(path)
        if args.appearance == 'kitchen':
            from isaac.appearance import kitchen_preview
            metadata=kitchen_preview(stage)
            from isaac.appearance import scale_task_assembly
            scale_task_assembly(stage,args.scene_scale)
            metadata['visual_task_scale']=args.scene_scale
            metadata['table_size_m']=[v*args.scene_scale for v in metadata['table_size_m']]
            metadata['table_top_z_m']*=args.scene_scale
            metadata['table_leg_height_m']*=args.scene_scale
            metadata['table_leg_width_m']*=args.scene_scale
            metadata['table_to_cabinet_clearance_m']=1.55-.475*args.scene_scale
            (output/'appearance.json').write_text(json.dumps(metadata,indent=2)+'\n')
        transforms=[]
        for path in trace['paths']:
            p=stage.GetPrimAtPath(str(path))
            x=UsdGeom.Xformable(p); x.ClearXformOpOrder(); x.SetResetXformStack(True)
            transforms.append((x.AddTranslateOp(opSuffix='replay'),x.AddOrientOp(opSuffix='replay')))
            x.AddScaleOp(opSuffix='preview').Set(Gf.Vec3f(args.scene_scale,args.scene_scale,args.scene_scale))
        def camera(path,eye,target):
            cam=UsdGeom.Camera.Define(stage,path)
            m=Gf.Matrix4d().SetLookAt(Gf.Vec3d(*map(float,eye)),Gf.Vec3d(*map(float,target)),Gf.Vec3d(0,0,1)).GetInverse()
            x=UsdGeom.Xformable(cam); x.ClearXformOpOrder(); x.AddTransformOp().Set(m)
            cam.CreateFocalLengthAttr(30. if path.endswith('ReplayHand') else 24.)
            cam.CreateHorizontalApertureAttr(24.)
            cam.CreateClippingRangeAttr(Gf.Vec2f(.01,10))
            cam.CreateFStopAttr(0.)  # Keep the whole interaction area in focus.
        camera('/World/ReplayMain',[2.,2.60,1.65] if args.appearance=='kitchen' else [1.1,1.45,1.4],
               [0.,-.12,.65] if args.appearance=='kitchen' else [0,.05,.87])
        camera('/World/ReplayHand',[.65,.5,1.25],[.2,0,1.0])
        rig=None
        if args.camera_rig=='front-wrist':
            rig=camera_rig
            front=rig['front']
            camera('/World/ReplayMain',front['eye_world_m'],front['target_world_m'])
            for name,spec in [('ReplayMain',front),('ReplayHand',rig['wrist_right'])]:
                cam=UsdGeom.Camera(stage.GetPrimAtPath('/World/'+name))
                cam.CreateFocalLengthAttr(24.)
                aperture=48.*np.tan(np.deg2rad(spec['horizontal_fov_deg']/2))
                cam.CreateHorizontalApertureAttr(float(aperture))
                cam.CreateVerticalApertureAttr(float(aperture*args.resolution[1]/args.resolution[0]))
            wrist_spec=rig['wrist_right']
            wrist_index=trace['paths'].tolist().index(wrist_spec['parent_path'])
            wrist_local=np.eye(4)
            wrist_local[:3,:3]=Rotation.from_euler('xyz',wrist_spec['rpy_rad']).as_matrix()
            wrist_local[:3,3]=np.array(wrist_spec['xyz_m'])*args.scene_scale
        products=[]; annotators=[]
        views=[('ReplayMain',tuple(args.resolution) if rig else (800,600)),
               ('ReplayHand',tuple(args.resolution) if rig else (480,600))]
        for name,res in views:
            rp=rep.create.render_product('/World/'+name,tuple(v//2 for v in res) if args.draft else res)
            ann=rep.AnnotatorRegistry.get_annotator('rgb'); ann.attach(rp)
            products.append(rp); annotators.append(ann)
        def set_frame(i):
            for k,(posop,qop) in enumerate(transforms):
                posop.Set(Gf.Vec3d(*map(float,trace['positions'][i,k]*args.scene_scale)))
                q=trace['quaternions'][i,k]
                qop.Set(Gf.Quatf(float(q[0]),Gf.Vec3f(*map(float,q[1:]))))
            if rig:
                body=np.eye(4)
                q=trace['quaternions'][i,wrist_index]
                body[:3,:3]=Rotation.from_quat(q[[1,2,3,0]]).as_matrix()
                body[:3,3]=trace['positions'][i,wrist_index]*args.scene_scale
                optical=body@wrist_local
                usd_camera=optical@np.diag([1.,-1.,-1.,1.])
                xf=UsdGeom.Xformable(stage.GetPrimAtPath('/World/ReplayHand'))
                xf.ClearXformOpOrder();xf.AddTransformOp().Set(Gf.Matrix4d(usd_camera.T.tolist()))
                return
            ids=[k for k,p in enumerate(trace['paths']) if '/Arm_right/' in str(p) and str(p).endswith(('thumb_link3','index_link3','middle_link2','little_link3'))]
            centre=trace['positions'][i,ids].mean(axis=0)*args.scene_scale
            camera('/World/ReplayHand',centre+np.array([.25,.31,.20])*args.scene_scale,centre)
        def frame_metadata(i,imgs):
            camera_metadata=dict(rig=rig,camera_identity=camera_identity,source_frame=i,visual_task_scale=args.scene_scale,
                render_settings=dict(renderer='RayTracedLighting' if args.draft else 'PathTracing',spp=args.samples,denoiser=False,depth_of_field=False,motion_blur=False),cameras={})
            image_height,image_width=imgs[0].shape[:2]
            for name,view in [('cam_front','ReplayMain'),('cam_right_wrist','ReplayHand')]:
                cam=UsdGeom.Camera(stage.GetPrimAtPath('/World/'+view))
                optical=np.array(UsdGeom.Xformable(cam).ComputeLocalToWorldTransform(0.)).T@np.diag([1.,-1.,-1.,1.])
                fov=rig['front' if name=='cam_front' else 'wrist_right']['horizontal_fov_deg']
                focal=(image_width/2)/np.tan(np.deg2rad(fov/2))
                camera_metadata['cameras'][name]=dict(T_world_optical=optical.tolist(),K=[[focal,0,image_width/2],[0,focal,image_height/2],[0,0,1]],resolution=[image_width,image_height])
            # Require the complete tabletop to fit with a small image margin.
            front_pose=np.array(camera_metadata['cameras']['cam_front']['T_world_optical'])
            corners=np.array([[x,y,.72*args.scene_scale,1.] for x in [-.7*args.scene_scale,.7*args.scene_scale] for y in [-.475*args.scene_scale,.475*args.scene_scale]])
            points=(np.linalg.inv(front_pose)@corners.T).T[:,:3]
            pixels=(np.array(camera_metadata['cameras']['cam_front']['K'])@points.T).T
            pixels=pixels[:,:2]/pixels[:,2,None]
            if not (np.all(points[:,2]>0) and np.all(pixels>5) and np.all(pixels<np.array([image_width-5,image_height-5]))):
                raise RuntimeError('Front camera does not contain the full tabletop')
            camera_metadata['tabletop_corner_pixels']=pixels.tolist()
            return camera_metadata

        try:
            font=ImageFont.truetype('DejaVuSans.ttf',18)
            small=ImageFont.truetype('DejaVuSans.ttf',15)
        except OSError:
            font=small=ImageFont.load_default()
        if args.draft:
            settings.set('/rtx/rendermode','RayTracedLighting')
            settings.set('/rtx/post/aa/op',0)
        else:
            rep.settings.set_render_pathtraced(samples_per_pixel=args.samples)
            settings.set('/rtx/pathtracing/spp',min(64,args.samples))
        settings.set('/rtx/post/motionblur/enabled',False)
        settings.set('/rtx/pathtracing/optixDenoiser/enabled',False)
        settings.set('/rtx/pathtracing/optixDenoiser/temporalMode/enabled',False)
        settings.set('/rtx/pathtracing/optixDenoiser/AOV',False)
        settings.set('/rtx/post/tvNoise/enabled',False)
        settings.set('/rtx/post/filmGrain/enabled',False)
        print('RENDER_SETTINGS',settings.get('/rtx/rendermode'),settings.get('/rtx/pathtracing/totalSpp'),flush=True)
        set_frame(indices[0])
        warmup_started=time.monotonic()
        for _ in range(2): rep.orchestrator.step(rt_subframes=1,pause_timeline=True)
        print('WARMUP_SECONDS',time.monotonic()-warmup_started,flush=True)
        timings=[]
        dest=output/('preview.mp4' if args.preview_frame is not None else 'gripper_attempt.mp4')
        canvas_width=1600 if rig else 1280
        size=(canvas_width//2,360) if args.draft else (canvas_width,720)
        writer=None if args.images_only else subprocess.Popen(['ffmpeg','-hide_banner','-loglevel','error','-y','-f','rawvideo',
            '-pix_fmt','rgb24','-s',f'{size[0]}x{size[1]}','-r',str(24/args.stride),'-i','pipe:0',
            '-an','-c:v','libx264','-preset','ultrafast' if args.draft else 'medium','-crf','26' if args.draft else '20',
            '-pix_fmt','yuv420p','-movflags','+faststart',str(dest)],stdin=subprocess.PIPE)
        saved=set()
        try:
            for i in indices:
                frame_started=time.monotonic()
                set_frame(i)
                app.update()
                settings.set('/rtx/pathtracing/optixDenoiser/enabled',False)
                settings.set('/rtx/pathtracing/optixDenoiser/temporalMode/enabled',False)
                settings.set('/rtx/pathtracing/optixDenoiser/AOV',False)
                rep.orchestrator.step(rt_subframes=1,pause_timeline=True)
                imgs=[np.asarray(a.get_data())[...,:3] for a in annotators]
                if any(im.size==0 or im.std()<2 for im in imgs):
                    raise RuntimeError(f'Invalid rendered frame {i}')
                render_seconds=time.monotonic()-frame_started
                if args.images_only:
                    camera_metadata=frame_metadata(i,imgs)
                    camera_metadata.update(sim_time=float(trace['sim_time'][i]),phase=str(trace['phases'][i]))
                    publish_frame(output/'frames'/f'{i:06d}',dict(zip(('cam_front','cam_right_wrist'),imgs)),camera_metadata,job_hash)
                    atomic_json(output/'progress.json',dict(job_hash=job_hash,last_frame=i,requested=len(all_indices)))
                canvas=Image.new('RGB',(canvas_width,720),(18,23,30))
                canvas.paste(Image.fromarray(imgs[0]).resize((800,600)),(0,64)); canvas.paste(Image.fromarray(imgs[1]).resize((800 if rig else 480,600)),(800,64))
                d=ImageDraw.Draw(canvas)
                phase=str(trace['phases'][i]); q=np.degrees(trace['hand_qpos'][i])
                d.text((18,8),'Fixed front table camera | Right flange-mounted wrist camera' if rig else 'PiperX + SG100 | gripper-form carrot grasp attempt',font=font,fill='white')
                d.text((18,35),f'{i/24:5.1f}s   {phase.replace("_"," ")}',font=small,fill=(120,205,255))
                d.text((18,671),'Actual simulated body poses | static RGB replay | no object attachment',font=small,fill=(180,190,205))
                d.text((18,695),f'J1={q[0]:.1f}   J4={q[3]:.1f}   J9={q[8]:.1f} deg     Hand mode: {trace["hand_mode"][i] if "hand_mode" in trace else "legacy"}',font=small,fill='white')
                if args.preview_frame is not None:
                    if rig:
                        camera_metadata=frame_metadata(i,imgs)
                        atomic_json(output/'camera_rig.json',camera_metadata)
                        Image.fromarray(imgs[0]).save(output/'cam_front.png')
                        Image.fromarray(imgs[1]).save(output/'cam_right_wrist.png')
                    if not args.benchmark_frames or i==indices[0]:
                        stage.Flatten().Export(str(output/'appearance_scene.usdc'))
                    canvas.save(output/'appearance_preview.png')
                    Image.fromarray(imgs[0]).save(output/'scene_preview.png')
                    Image.fromarray(imgs[1]).save(output/'hand_preview.png')
                if args.draft: canvas=canvas.resize(size)
                if writer is not None:writer.stdin.write(np.asarray(canvas).tobytes())
                if phase not in saved:
                    canvas.save(output/(phase+'.jpg')); saved.add(phase)
                timings.append(dict(frame=i,render_pair_seconds=render_seconds,total_frame_seconds=time.monotonic()-frame_started))
                if args.benchmark_frames: print('FRAME_TIMING',json.dumps(timings[-1]),flush=True)
                if i%120==0: print('RENDER',i,'/',len(trace['positions']),phase,flush=True)
        finally:
            if writer is not None:
                writer.stdin.close()
                if writer.wait()!=0: raise RuntimeError('Video encoding failed')
        if args.benchmark_frames:
            (output/'benchmark.json').write_text(json.dumps(dict(frames=timings,resolution=args.resolution,spp=args.samples,views=2),indent=2)+'\n')
        if args.images_only:
            atomic_json(output/f'complete_{all_indices[0]:06d}_{all_indices[-1]:06d}.json',dict(job_hash=job_hash,frames=all_indices,complete=True))
            print('IMAGES_DONE',output,flush=True)
        else:print('VIDEO_DONE',dest,flush=True)
    except Exception:
        exit_code = 1
        import traceback
        traceback.print_exc()
        raise
    finally:
        import inspect
        if 'exit_code' in inspect.signature(app.close).parameters:
            app.close(exit_code=exit_code)
        else:
            app.close()
            if exit_code: raise SystemExit(exit_code)

if __name__=='__main__': main()
