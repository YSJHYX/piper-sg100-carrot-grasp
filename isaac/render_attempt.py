"""Render recorded body transforms without re-running physics or inventing a grasp."""
import argparse
import json
import sys
from pathlib import Path
import numpy as np

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--input',type=Path,default=ROOT/'outputs/review_attempt')
    ap.add_argument('--stride',type=int,default=2)
    ap.add_argument('--preview-frame',type=int,default=None)
    ap.add_argument('--samples',type=int,default=32)
    args=ap.parse_args()
    if args.stride < 1 or args.samples < 1: ap.error('--stride and --samples must be positive')
    trace=np.load(args.input/'trace.npz')
    result=json.loads((args.input/'result.json').read_text())
    from isaacsim import SimulationApp
    import os
    cfg={'headless':True,'fast_shutdown':False}
    if os.environ.get('ISAAC_RTX_BYPASS_DRIVER_CHECK')=='1':
        cfg['extra_args']=['--/rtx/verifyDriverVersion/enabled=false']
    app=SimulationApp(cfg)
    import omni.usd
    import omni.timeline
    import omni.replicator.core as rep
    from pxr import Usd,UsdGeom,Gf,Sdf
    from scipy.spatial.transform import Rotation
    from PIL import Image,ImageDraw,ImageFont
    import imageio.v2 as imageio
    import carb
    settings=carb.settings.get_settings()
    rep.settings.set_render_pathtraced(samples_per_pixel=args.samples)
    settings.set('/rtx/pathtracing/optixDenoiser/enabled',False)
    exit_code = 0
    try:
        ctx=omni.usd.get_context()
        ctx.open_stage(str(args.input/'scene.usdc'))
        stage=ctx.get_stage()
        # Remove all physical APIs and joint prims before any replay update.
        joints=[]
        for p in stage.Traverse():
            if 'Joint' in p.GetTypeName(): joints.append(p.GetPath())
            p.SetMetadata('apiSchemas',Sdf.TokenListOp.CreateExplicit([]))
        for path in joints: stage.RemovePrim(path)
        transforms=[]
        for path in trace['paths']:
            p=stage.GetPrimAtPath(str(path))
            x=UsdGeom.Xformable(p); x.ClearXformOpOrder(); x.SetResetXformStack(True)
            transforms.append((x.AddTranslateOp(opSuffix='replay'),x.AddOrientOp(opSuffix='replay')))
        def camera(path,eye,target):
            cam=UsdGeom.Camera.Define(stage,path)
            m=Gf.Matrix4d().SetLookAt(Gf.Vec3d(*map(float,eye)),Gf.Vec3d(*map(float,target)),Gf.Vec3d(0,0,1)).GetInverse()
            x=UsdGeom.Xformable(cam); x.ClearXformOpOrder(); x.AddTransformOp().Set(m)
            cam.CreateFocalLengthAttr(30. if path.endswith('ReplayHand') else 24.)
            cam.CreateHorizontalApertureAttr(24.)
            cam.CreateClippingRangeAttr(Gf.Vec2f(.01,10))
        camera('/World/ReplayMain',[1.1,1.45,1.4],[0,.05,.87])
        camera('/World/ReplayHand',[.65,.5,1.25],[.2,0,1.0])
        products=[]; annotators=[]
        for name,res in [('ReplayMain',(800,600)),('ReplayHand',(480,600))]:
            rp=rep.create.render_product('/World/'+name,res)
            ann=rep.AnnotatorRegistry.get_annotator('rgb'); ann.attach(rp)
            products.append(rp); annotators.append(ann)
        def set_frame(i):
            for k,(posop,qop) in enumerate(transforms):
                posop.Set(Gf.Vec3d(*map(float,trace['positions'][i,k])))
                q=trace['quaternions'][i,k]
                qop.Set(Gf.Quatf(float(q[0]),Gf.Vec3f(*map(float,q[1:]))))
            ids=[k for k,p in enumerate(trace['paths']) if '/Arm_right/' in str(p) and str(p).endswith(('thumb_link3','index_link3','middle_link2','little_link3'))]
            centre=trace['positions'][i,ids].mean(axis=0)
            camera('/World/ReplayHand',centre+[.25,.31,.20],centre)
        font=ImageFont.truetype('/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf',18)
        small=ImageFont.truetype('/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf',15)
        rep.settings.set_render_pathtraced(samples_per_pixel=args.samples)
        settings.set('/rtx/pathtracing/optixDenoiser/enabled',False)
        settings.set('/rtx/pathtracing/optixDenoiser/temporalMode/enabled',False)
        settings.set('/rtx/pathtracing/optixDenoiser/AOV',False)
        settings.set('/rtx/post/tvNoise/enabled',False)
        settings.set('/rtx/post/filmGrain/enabled',False)
        print('RENDER_SETTINGS',settings.get('/rtx/rendermode'),settings.get('/rtx/pathtracing/totalSpp'),flush=True)
        set_frame(args.preview_frame if args.preview_frame is not None else 0)
        for _ in range(2): rep.orchestrator.step(rt_subframes=1,pause_timeline=True)
        dest=args.input/('preview.mp4' if args.preview_frame is not None else 'gripper_attempt.mp4')
        writer=imageio.get_writer(str(dest),fps=24/args.stride,codec='libx264',quality=8,macro_block_size=16,
                                  ffmpeg_params=['-movflags','+faststart'])
        saved=set()
        try:
            indices=[args.preview_frame] if args.preview_frame is not None else range(0,len(trace['positions']),args.stride)
            for i in indices:
                set_frame(i)
                app.update()
                settings.set('/rtx/pathtracing/optixDenoiser/enabled',False)
                settings.set('/rtx/pathtracing/optixDenoiser/temporalMode/enabled',False)
                settings.set('/rtx/pathtracing/optixDenoiser/AOV',False)
                rep.orchestrator.step(rt_subframes=1,pause_timeline=True)
                imgs=[np.asarray(a.get_data())[...,:3] for a in annotators]
                if any(im.size==0 or im.std()<2 for im in imgs):
                    raise RuntimeError(f'Invalid rendered frame {i}')
                canvas=Image.new('RGB',(1280,720),(18,23,30))
                canvas.paste(Image.fromarray(imgs[0]),(0,64)); canvas.paste(Image.fromarray(imgs[1]),(800,64))
                d=ImageDraw.Draw(canvas)
                phase=str(trace['phases'][i]); q=np.degrees(trace['hand_qpos'][i])
                d.text((18,8),'PiperX + SG100 | gripper-form carrot grasp attempt',font=font,fill='white')
                d.text((18,35),f'{i/24:5.1f}s   {phase.replace("_"," ")}',font=small,fill=(120,205,255))
                d.text((18,671),'Actual simulated body poses | static RGB replay | no object attachment',font=small,fill=(180,190,205))
                d.text((18,695),f'J1={q[0]:.1f}   J4={q[3]:.1f}   J9={q[8]:.1f} deg     Lift: {result["carrot_lift_m"]*1000:.1f} mm',font=small,fill='white')
                writer.append_data(np.asarray(canvas))
                if phase not in saved:
                    canvas.save(args.input/(phase+'.jpg')); saved.add(phase)
                if i%120==0: print('RENDER',i,'/',len(trace['positions']),phase,flush=True)
        finally: writer.close()
        print('VIDEO_DONE',dest,flush=True)
    except Exception:
        exit_code = 1
        import traceback
        traceback.print_exc()
        raise
    finally:
        from isaac.compat import close_sim
        close_sim(app, exit_code=exit_code)

if __name__=='__main__': main()
