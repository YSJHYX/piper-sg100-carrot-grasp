"""Record actual PhysX body poses; rendering is a separate physics-free replay."""
import argparse
import json
import sys
import hashlib
import shutil
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from isaac.gripper import JOINTS, FROZEN, pose

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--output', type=Path, default=ROOT / 'outputs/review_attempt')
    ap.add_argument('--expert',action='store_true')
    ap.add_argument('--episode-index',type=int,default=0)
    ap.add_argument('--carrot-x',type=float,default=None)
    ap.add_argument('--carrot-y',type=float,default=None)
    ap.add_argument('--carrot-yaw-deg',type=float,default=None)
    ap.add_argument('--randomize',action=argparse.BooleanOptionalAction,default=True)
    ap.add_argument('--seed',type=int,default=None)
    ap.add_argument('--scene-config',type=Path,default=None)
    ap.add_argument('--strategy',choices=['baseline','secure_transport_v3'],default='baseline')
    args = ap.parse_args()
    if args.seed is None:args.seed=int(np.random.SeedSequence().generate_state(1)[0])
    if args.expert and (args.output/'trace.npz').exists():
        ap.error('Refusing to overwrite an existing raw episode')
    args.output.mkdir(parents=True, exist_ok=True)
    control_hashes={}
    if args.expert:
        for name in ['isaac/record_attempt.py','isaac/env.py','isaac/secure_grip.py','isaac/episode_capture.py','isaac/gripper.py','isaac/task_geometry.py']:
            src=ROOT/name;dest=args.output/'provenance/source'/name;dest.parent.mkdir(parents=True,exist_ok=True);shutil.copy2(src,dest);control_hashes[name]=hashlib.sha256(src.read_bytes()).hexdigest()
    import isaac.env as env_module
    if args.scene_config is not None:env_module.CFG=json.loads(args.scene_config.read_text())
    from isaac.env import PiperVLAEnv, CFG
    secure=args.strategy=='secure_transport_v3'
    from isaac.secure_grip import smooth_progress,body_transform,relative_grip_transform,grip_error,select_grasp_frame
    values=[args.carrot_x,args.carrot_y,args.carrot_yaw_deg]
    if any(v is not None for v in values) and not all(v is not None for v in values):ap.error('Supply carrot x, y and yaw together')
    override={'carrot_xy_m':values[:2],'carrot_yaw_deg':values[2]} if values[0] is not None else None
    env = PiperVLAEnv(render=False)
    logger=None
    from isaacsim.core.experimental.prims import RigidPrim
    from pxr import UsdPhysics
    from scipy.optimize import least_squares
    exit_code = 0
    try:
        env.reset(randomize=args.randomize,seed=args.seed,pose_override=override)
        from isaacsim.core.simulation_manager import SimulationManager
        engine=SimulationManager.get_active_physics_engine()
        print('PHYSICS_ENGINE',engine,flush=True)
        paths = [str(p.GetPath()) for p in env.stage.Traverse() if p.HasAPI(UsdPhysics.RigidBodyAPI)]
        bodies = RigidPrim(paths)
        carrot_id=paths.index('/World/Carrot')
        flange_id=next(i for i,p in enumerate(paths) if '/Arm_right/' in p and p.endswith('/flange_link'))
        env.stage.Flatten().Export(str(args.output / 'scene.usdc'))
        rows, rotations, angles, phases = [], [], [], []
        logger=None
        if args.expert:
            from isaac.episode_capture import EpisodeCapture
            logger=EpisodeCapture(env,bodies,paths,args.output,args.seed,args.episode_index)
        diagnostics = []
        phase = 'initial'
        grip_level=.98 if secure else .8
        monitor_reference=None;max_hold_slip=0.;max_hold_rotation=0.;tightenings=[];monitor_ticks=0
        def measured_grip():
            p,q=bodies.get_world_poses();p=np.asarray(p.numpy());q=np.asarray(q.numpy())
            return relative_grip_transform(p[carrot_id],q[carrot_id],p[flange_id],q[flange_id])
        def capture():
            p, q = bodies.get_world_poses()
            p, q = np.asarray(p.numpy()), np.asarray(q.numpy())
            h = env.hand_positions()
            if not np.isfinite(p).all() or not np.isfinite(q).all() or not np.isfinite(h).all():
                raise RuntimeError('Non-finite physics state')
            rows.append(p.copy()); rotations.append(q.copy()); angles.append(h.copy()); phases.append(phase)
        def tick(n=1):
            nonlocal grip_level,max_hold_slip,max_hold_rotation,monitor_ticks
            for _ in range(n):
                if logger is not None:
                    logger.tick(phase)
                else:
                    for _ in range(10): env.sim.step(render=False)
                capture()
                if secure and monitor_reference is not None and phase in ('lift_attempt','transfer_to_tray'):
                    slip,angle=grip_error(measured_grip(),monitor_reference);max_hold_slip=max(max_hold_slip,slip);max_hold_rotation=max(max_hold_rotation,angle);monitor_ticks+=1
                    if (slip>.002 or angle>np.deg2rad(3)) and grip_level<1. and monitor_ticks%8==0:
                        grip_level=min(1.,grip_level+.01);env.command_hand(pose(grip_level));tightenings.append(dict(frame=len(rows)-1,closure=grip_level,slip_m=slip,rotation_deg=float(np.rad2deg(angle))))
                    if slip>.010 or angle>np.deg2rad(15):raise RuntimeError(f'Unstable closed-hand grip: {slip:.4f}m, {np.rad2deg(angle):.2f}deg')
        if logger is not None: capture()
        def transition(target, seconds=3.):
            before = dict(zip(JOINTS, env.hand_positions()))
            n = round(seconds * 24)
            for i in range(1, n+1):
                f = float(smooth_progress(i/n)) if secure else (i/n)**2*(3-2*i/n)
                env.command_hand({j: before[j] + (target[j]-before[j])*f for j in JOINTS})
                tick()
            tick(24)
            print(phase, np.round(np.degrees(env.hand_positions()),1).tolist(), flush=True)
        def move_q(qdes, seconds=3.):
            start = env._dof_read('right',env.JNAMES)
            n = round(seconds*24)
            for i in range(1,n+1):
                f=float(smooth_progress(i/n)) if secure else (i/n)**2*(3-2*i/n)
                env._targets('right',q_arm=start+(qdes-start)*f)
                tick()
        def ik(target, rotation, seed=None, probe=False):
            lo = np.array([env.jlim[j][0] for j in env.JNAMES]); hi = np.array([env.jlim[j][1] for j in env.JNAMES])
            if secure:lo=lo+np.deg2rad(2.);hi=hi-np.deg2rad(2.)
            seeds=[env._dof_read('right',env.JNAMES), [0,.6,-1.4,0,.8,0], [0,1.3,-1.8,0,.5,0]]
            if seed is not None: seeds.insert(0,seed)
            def residual(q):
                T=env._fk_flange('right',q)
                return np.r_[T[:3,3]-target, (T[:3,:3]-rotation).ravel()*.16]
            sols=[least_squares(residual,np.clip(q,lo+1e-6,hi-1e-6),bounds=(lo,hi),max_nfev=180) for q in seeds]
            sol=min(sols,key=lambda r: np.linalg.norm(r.fun))
            achieved=env._fk_flange('right',sol.x)
            position_error=float(np.linalg.norm(achieved[:3,3]-target))
            orientation_error=float(env.Rotation.from_matrix(achieved[:3,:3]@rotation.T).magnitude())
            diagnostic={'phase':phase,'ik_error':float(np.linalg.norm(sol.fun)), 'position_error_m':position_error,'orientation_error_rad':orientation_error,'q':sol.x.tolist()}
            if not probe:diagnostics.append(diagnostic)
            if position_error>(.002 if probe else .008) or orientation_error>(.03 if probe else .10):
                raise RuntimeError(f'Unreachable IK in {phase}: {position_error:.4f}m, {orientation_error:.4f}rad')
            if not probe:print('IK',phase,diagnostic,flush=True)
            return sol.x
        tick(24)
        # Lift the arm before changing hand shape; thumb/J9 sweep needs table clearance.
        phase='raise_for_conversion'
        T0=env._fk_flange('right',env._dof_read('right',env.JNAMES))
        qsafe=ik(T0[:3,3]+[0,0,.12],T0[:3,:3])
        move_q(qsafe,2.)
        phase='convert_to_gripper'
        transition(pose(0),4.)
        env.set_claw_mode(True)
        # Verify body transforms against MJCF FK at actual (not target) joint angles.
        from geometry import hand_fk, transform
        hq=dict(zip(JOINTS,env.hand_positions()))
        hq={j:float(np.clip(v,*env.hand_limits['right'][j])) for j,v in hq.items()}
        mount=transform([0,0,.04]); mount[:3,:3]=np.diag([-1.,-1.,1.])
        hp,_=hand_fk(ROOT/'assets/local/sg100/right',hq,env._fk_flange('right',env._dof_read('right',env.JNAMES))@mount)
        fk_errors={name:float(np.linalg.norm(env.tip_position(name)-hp[name][:3,3]))
                   for name in env._hand_views['right']}
        print('HAND_FK_ERRORS',fk_errors,flush=True)
        # Track actual settled carrot yaw while keeping the proven palm-down tilt.
        from isaac.task_geometry import horizontal_carrot_rotation
        _,long_axis=horizontal_carrot_rotation(env._carrot_mesh_local.vertices)
        cq=np.asarray(env._rb['carrot'].get_world_poses()[1].numpy())[0]
        axis_world=env.Rotation.from_quat(cq[[1,2,3,0]]).as_matrix()@long_axis
        grasp_yaw=float(np.arctan2(axis_world[1],axis_world[0]))
        R0=T0[:3,:3].copy();R=env.Rotation.from_euler('z',grasp_yaw).as_matrix()@R0
        env.episode_parameters['expert_grasp_yaw_deg']=float(np.rad2deg(grasp_yaw))
        def pad_offset():
            armq=env._dof_read('right',env.JNAMES)
            _,visuals=hand_fk(ROOT/'assets/local/sg100/right',pose(0),env._fk_flange('right',armq)@mount)
            pads=[m for n,m in visuals if n in ('sg100/index_link3','sg100/thumb_link3')]
            return np.mean([m.centroid for m in pads],axis=0)-env._fk_flange('right',armq)[:3,3]
        current_R=env._fk_flange('right',env._dof_read('right',env.JNAMES))[:3,:3]
        if secure:
            R,yaw_offset,rejected_frames=select_grasp_frame(grasp_yaw,R0,current_R.T@pad_offset(),env.carrot_pos(),lambda target,rotation,seed:ik(target,rotation,seed,probe=True))
            env.episode_parameters.update(expert_object_yaw_deg=float(np.rad2deg(grasp_yaw)),expert_grasp_yaw_deg=float(np.rad2deg(grasp_yaw)+yaw_offset),wrist_yaw_adaptation_deg=yaw_offset,rejected_wrist_frames=rejected_frames)
            print('GRASP_WRIST_FRAME',yaw_offset,rejected_frames,flush=True)
        desired_offset=R@current_R.T@pad_offset()
        phase='orient_gripper'
        move_q(ik(env.carrot_pos()-desired_offset+[0,0,.12],R),3.)
        offset=pad_offset()
        carrot=env.carrot_pos().copy()
        phase='approach_carrot'
        target=carrot-offset+[0,0,.12]
        move_q(ik(target,R),3.)
        phase='descend'
        target=env.carrot_pos()-offset+[0,0,.005]
        qgrasp=ik(target,R)
        # Do not drive the hand through the tabletop to force a grasp. Check the
        # complete closure envelope, since an open finger can curl below its start.
        clearance_adjustment=0.
        for _ in range(5):
            lowest=[]
            for g in ((0.,.5,.8,grip_level,1.) if secure else (0.,.5,.8)):
                _, geometry=hand_fk(ROOT/'assets/local/sg100/right',pose(g),env._fk_flange('right',qgrasp)@mount)
                lowest.extend(float(m.bounds[0,2]) for n,m in geometry if n!='sg100/base_link')
            gap=CFG['table']['top_z_m']+.003-min(lowest)
            if gap<=.001: break
            target[2]+=gap
            clearance_adjustment+=gap
            qgrasp=ik(target,R)
        print('DESCENT_CLEARANCE_ADJUSTMENT',clearance_adjustment,flush=True)
        move_q(qgrasp,3.)
        phase='close_reference_50deg'
        transition(pose(.5),2.)
        phase='close_deeper'
        transition(pose(grip_level),2. if secure else 1.5)
        c0=env.carrot_pos().copy()
        phase='lift_attempt'
        now=env.get_obs(render=False)['flange'].astype(float)
        if secure:
            monitor_reference=measured_grip().copy()
            move_q(ik(now+[0,0,.035],R),1.5);tick(12)
            if env.carrot_pos()[2]-c0[2]<.02:raise RuntimeError('Closed-hand test lift did not retain the carrot')
            now=env.get_obs(render=False)['flange'].astype(float)
            move_q(ik(now+[0,0,.08],R),2.5)
        else:move_q(ik(now+[0,0,.10],R),3.)
        tick(24)
        c1=env.carrot_pos().copy()
        relative=[]
        for _ in range(24):
            tick()
            relative.append(env.carrot_pos()-env.get_obs(render=False)['flange'])
        drift=float(np.linalg.norm(np.ptp(np.asarray(relative),axis=0)))
        lifted=bool(c1[2]-c0[2]>.03 and drift<.015)
        phase='transfer_to_tray'
        tray=env._wpos(env.tray_prim)
        goal=tray+[0,0,.10]
        held_offset=env.carrot_pos()-env.get_obs(render=False)['flange']
        current_R=env._fk_flange('right',env._dof_read('right',env.JNAMES))[:3,:3]
        rotated_offset=R0@current_R.T@held_offset
        move_q(ik(goal-rotated_offset,R0),5. if secure else 3.)
        # Live object feedback corrects any held-object rolling without adding frames.
        held_offset=env.carrot_pos()-env.get_obs(render=False)['flange']
        move_q(ik(goal-held_offset,R0),1.5 if secure else 1.)
        placement={}
        if secure:
            trayT=env._wpos_mat(env.tray_prim)
            cp,cq=env._rb['carrot'].get_world_poses();T=body_transform(np.asarray(cp.numpy())[0],np.asarray(cq.numpy())[0]);v=env._carrot_mesh_local.vertices@T[:3,:3].T+T[:3,3]
            floor=trayT[2,3]-env.tray_size[2]/2+.008
            placement=dict(release_mode='original_height_open',commanded_object_target_above_tray_center_m=.10,actual_release_floor_gap_m=float(v[:,2].min()-floor),closed_hand_lowering=False)
        phase='release'
        monitor_reference=None
        transition(pose(0),2.)
        phase='return_home_with_frozen_J1_J9'
        move_q(qsafe,4.)
        env.set_claw_mode(False)
        phase='restore_original_hand'
        transition(dict.fromkeys(JOINTS,0.),4.)
        phase='return_initial_arm'
        move_q(np.zeros(6),3.)
        tick(24)
        report={'physics_engine':engine,'lifted':lifted,'carrot_lift_m':float(c1[2]-c0[2]),'hold_relative_drift_m':drift,'inside_tray':env.success(),
                'descent_clearance_adjustment_m':float(clearance_adjustment),
                'hand_fk_error_m':fk_errors,'ik':diagnostics,'fps':24,'frames':len(rows),
                'source':'Actual simulated rigid-body poses, physics-only recording; separate static RGB replay'}
        report.update(expert_strategy=args.strategy,control_revision='secure_transport_v3.1' if secure else 'baseline',control_source_sha256=control_hashes,max_closed_hand_object_slip_m=float(max_hold_slip),max_closed_hand_object_rotation_deg=float(np.rad2deg(max_hold_rotation)),adaptive_closure_events=tightenings,placement=placement,grip_policy=dict(initial_closure=.98 if secure else .8,maximum_closure=1.,hand_stiffness=30.,hand_damping=2.,hand_max_force=1.5,physics_parameters_changed=False,ik_joint_margin_deg=2. if secure else 0.))
        np.savez_compressed(args.output/'trace.npz',paths=np.array(paths),positions=np.array(rows),
                            quaternions=np.array(rotations),hand_qpos=np.array(angles),phases=np.array(phases))
        report['episode_parameters']=env.episode_parameters
        if logger is not None:logger.save(report)
        (args.output/'result.json').write_text(json.dumps(report,indent=2))
        print('ATTEMPT_DONE',json.dumps(report),flush=True)
    except Exception as error:
        exit_code = 1
        failure={'task_success':False,'numeric_capture_failed':True,'expert_strategy':args.strategy,'control_source_sha256':control_hashes,'phase':locals().get('phase','initialization'),'error':str(error),'episode_parameters':getattr(env,'episode_parameters',{})}
        if logger is not None and logger.actions:
            try:logger.save(failure,complete=False)
            except Exception as save_error:failure['partial_save_error']=str(save_error)
        (args.output/'result.json').write_text(json.dumps(failure,indent=2))
        import traceback
        traceback.print_exc()
        raise
    finally:
        env.close(exit_code=exit_code)

if __name__=='__main__': main()
