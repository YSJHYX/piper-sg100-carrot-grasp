"""Record actual PhysX body poses; rendering is a separate physics-free replay."""
import argparse
import json
import sys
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
    ap.add_argument('--randomize',action=argparse.BooleanOptionalAction,default=True)
    ap.add_argument('--seed',type=int,default=None)
    args = ap.parse_args()
    if args.seed is None:args.seed=int(np.random.SeedSequence().generate_state(1)[0])
    if args.expert and (args.output/'trace.npz').exists():
        ap.error('Refusing to overwrite an existing raw episode')
    args.output.mkdir(parents=True, exist_ok=True)
    from isaac.env import PiperVLAEnv, CFG
    env = PiperVLAEnv(render=False)
    from isaacsim.core.experimental.prims import RigidPrim
    from pxr import UsdPhysics
    from scipy.optimize import least_squares
    exit_code = 0
    try:
        env.reset(randomize=args.randomize,seed=args.seed)
        from isaacsim.core.simulation_manager import SimulationManager
        engine=SimulationManager.get_active_physics_engine()
        print('PHYSICS_ENGINE',engine,flush=True)
        paths = [str(p.GetPath()) for p in env.stage.Traverse() if p.HasAPI(UsdPhysics.RigidBodyAPI)]
        bodies = RigidPrim(paths)
        env.stage.Flatten().Export(str(args.output / 'scene.usdc'))
        rows, rotations, angles, phases = [], [], [], []
        logger=None
        if args.expert:
            from isaac.episode_capture import EpisodeCapture
            logger=EpisodeCapture(env,bodies,paths,args.output,args.seed,args.episode_index)
        diagnostics = []
        phase = 'initial'
        def capture():
            p, q = bodies.get_world_poses()
            p, q = np.asarray(p.numpy()), np.asarray(q.numpy())
            h = env.hand_positions()
            if not np.isfinite(p).all() or not np.isfinite(q).all() or not np.isfinite(h).all():
                raise RuntimeError('Non-finite physics state')
            rows.append(p.copy()); rotations.append(q.copy()); angles.append(h.copy()); phases.append(phase)
        def tick(n=1):
            for _ in range(n):
                if logger is not None:
                    logger.tick(phase)
                else:
                    for _ in range(10): env.sim.step(render=False)
                capture()
        if logger is not None: capture()
        def transition(target, seconds=3.):
            before = dict(zip(JOINTS, env.hand_positions()))
            n = round(seconds * 24)
            for i in range(1, n+1):
                f = (i/n)**2*(3-2*i/n)
                env.command_hand({j: before[j] + (target[j]-before[j])*f for j in JOINTS})
                tick()
            tick(24)
            print(phase, np.round(np.degrees(env.hand_positions()),1).tolist(), flush=True)
        def move_q(qdes, seconds=3.):
            start = env._dof_read('right',env.JNAMES)
            n = round(seconds*24)
            for i in range(1,n+1):
                f=(i/n)**2*(3-2*i/n)
                env._targets('right',q_arm=start+(qdes-start)*f)
                tick()
        def ik(target, rotation, seed=None):
            lo = np.array([env.jlim[j][0] for j in env.JNAMES]); hi = np.array([env.jlim[j][1] for j in env.JNAMES])
            seeds=[env._dof_read('right',env.JNAMES), [0,.6,-1.4,0,.8,0], [0,1.3,-1.8,0,.5,0]]
            if seed is not None: seeds.insert(0,seed)
            def residual(q):
                T=env._fk_flange('right',q)
                return np.r_[T[:3,3]-target, (T[:3,:3]-rotation).ravel()*.16]
            sols=[least_squares(residual,np.clip(q,lo+1e-6,hi-1e-6),bounds=(lo,hi),max_nfev=180) for q in seeds]
            sol=min(sols,key=lambda r: np.linalg.norm(r.fun))
            diagnostics.append({'phase':phase,'ik_error':float(np.linalg.norm(sol.fun)), 'q':sol.x.tolist()})
            print('IK',phase,diagnostics[-1],flush=True)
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
        # Keep a reachable palm-down orientation for this diagnostic attempt.
        # Do not force an infeasible 90-degree wrist orientation from old probes.
        R=T0[:3,:3].copy()
        phase='orient_gripper'
        move_q(ik(np.asarray(env.get_obs(render=False)['flange']),R),3.)
        # Use geometric contact-pad centres, not link origins, for approach placement.
        from geometry import points
        armq=env._dof_read('right',env.JNAMES)
        hp,visuals=hand_fk(ROOT/'assets/local/sg100/right',pose(0),env._fk_flange('right',armq)@mount)
        pads=[m for n,m in visuals if n in ('sg100/index_link3','sg100/thumb_link3')]
        centre=np.mean([m.centroid for m in pads],axis=0)
        flange=env._fk_flange('right',armq)[:3,3]
        offset=centre-flange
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
            for g in (0.,.5,.8):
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
        transition(pose(.8),1.5)
        c0=env.carrot_pos().copy()
        phase='lift_attempt'
        now=env.get_obs(render=False)['flange'].astype(float)
        move_q(ik(now+[0,0,.10],R),3.)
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
        held_offset=env.carrot_pos()-env.get_obs(render=False)['flange']
        move_q(ik(tray+[0,0,.10]-held_offset,R),4.)
        phase='release'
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
        np.savez_compressed(args.output/'trace.npz',paths=np.array(paths),positions=np.array(rows),
                            quaternions=np.array(rotations),hand_qpos=np.array(angles),phases=np.array(phases))
        report['episode_parameters']=env.episode_parameters
        if logger is not None:logger.save(report)
        (args.output/'result.json').write_text(json.dumps(report,indent=2))
        print('ATTEMPT_DONE',json.dumps(report),flush=True)
    except Exception:
        exit_code = 1
        import traceback
        traceback.print_exc()
        raise
    finally:
        env.close(exit_code=exit_code)

if __name__=='__main__': main()
