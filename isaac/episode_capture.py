"""Lossless numeric capture with observation-before-action timing and 240Hz physics."""
import datetime,json,subprocess,time
from pathlib import Path
import numpy as np
from isaac.gripper import JOINTS,OPEN_DEG,REFERENCE_DEG,CLOSED_DEG

def closure_from_hand(q):
    q=np.asarray(q); active=np.array([1,2,4,5,6,7,9,10])
    best=(float('inf'),0.)
    for start,end,base in [(OPEN_DEG,REFERENCE_DEG,0.),(REFERENCE_DEG,CLOSED_DEG,.5)]:
        a=np.deg2rad(start)[active];d=np.deg2rad(end-start)[active]
        f=float(np.clip(np.dot(q[active]-a,d)/np.dot(d,d),0,1))
        err=float(np.sum((q[active]-a-f*d)**2))
        if err<best[0]:best=(err,base+f*.5)
    return best[1]

class EpisodeCapture:
    def __init__(self,env,bodies,paths,output,seed,episode_index=0):
        self.env,self.bodies,self.paths,self.output=env,bodies,paths,Path(output)
        self.sides=('left','right');self.names={s:list(env._art[s].dof_names) for s in self.sides}
        self.observations=[];self.actions=[];self.micro=[];self.utc=datetime.datetime.now(datetime.timezone.utc).isoformat()
        self.episode_index=episode_index
        self.seed=seed;self.tick_index=0;self.start_wall=time.monotonic_ns()
        self.last_phase='initial'
        self.collision_bounds=self._collision_bounds()
        self.capture('initial')

    @staticmethod
    def arr(v):return np.asarray(v.numpy()).copy()

    def state(self, *, physics_only=False):
        states=[];vel=[];eff=[];targets=[];wrench=[];state14=[];action14=[]
        for side in self.sides:
            art=self.env._art[side];idx=self.env._dof_idx[side]
            q=self.arr(art.get_dof_positions())[0]
            dq=self.arr(art.get_dof_velocities())[0]
            e=self.arr(art.get_dof_efforts())[0]
            f=self.arr(art.get_dof_projected_joint_forces())[0]
            states.append(q);vel.append(dq);eff.append(e);wrench.append(f)
            if physics_only:
                continue
            u=self.arr(art.get_dof_position_targets())[0];targets.append(u)
            arm=[idx[n] for n in self.env.JNAMES];hand=[idx[n] for n in JOINTS]
            state14.extend([*q[arm],closure_from_hand(q[hand]) if side=='right' else 0.])
            action14.extend([*u[arm],closure_from_hand(u[hand]) if side=='right' else 0.])
        state={'qpos':np.concatenate(states),'qvel':np.concatenate(vel),
               'actuator_effort':np.concatenate(eff),'projected_joint_force':np.concatenate(wrench)}
        if not physics_only:
            state.update(command=np.concatenate(targets),state14=np.asarray(state14,dtype=np.float32),
                         action14=np.asarray(action14,dtype=np.float32))
            if hasattr(self.env, '_visionpro_hand_mode'):
                state.update(hand_mode=int(self.env._visionpro_hand_mode),
                             hand_closure_command=float(self.env._grip),
                             teleop_control_valid=bool(getattr(self.env, '_visionpro_control_valid', False)))
        return state

    def capture(self,phase):
        p,q=self.bodies.get_world_poses();state=self.state()
        state.update(positions=self.arr(p),quaternions=self.arr(q),phase=phase,
                     sim_time=self.tick_index/24.,wall_time_ns=time.monotonic_ns()-self.start_wall,
                     claw_mode=bool(self.env._claw_mode),inside_tray=self.env.success())
        self.observations.append(state)

    def tick(self,phase):
        # The last stored observation is s_t. Targets already set by the expert are a_t.
        self.observations[-1]['phase']=phase
        self.observations[-1]['claw_mode']=bool(self.env._claw_mode)
        before=self.state()
        self.actions.append({'command':before['command'],'action14':before['action14'],
                             'phase':phase,'claw_mode':bool(self.env._claw_mode)})
        if 'hand_mode' in before:
            self.actions[-1].update(hand_mode=before['hand_mode'],
                                    hand_closure_command=before['hand_closure_command'],
                                    teleop_control_valid=before['teleop_control_valid'])
        for j in range(10):
            self.env.sim.step(render=False)
            p,q=self.bodies.get_world_poses()
            raw=self.state(physics_only=True)
            raw.update(positions=self.arr(p),quaternions=self.arr(q))
            self.micro.append(raw)
        self.tick_index+=1;self.capture(phase)

    def _collision_bounds(self):
        env=self.env;out={}
        for path in self.paths:
            body=env.stage.GetPrimAtPath(path);bodyT=env._wpos_mat(body);points=[]
            for p in env.Usd.PrimRange(body):
                if not p.IsA(env.UsdGeom.Mesh) or not p.HasAPI(env.UsdPhysics.CollisionAPI):continue
                if p.GetAttribute('physics:collisionEnabled').Get() is False:continue
                owner=p.GetParent()
                while owner and not owner.HasAPI(env.UsdPhysics.RigidBodyAPI):owner=owner.GetParent()
                if owner!=body:continue
                v=np.asarray(env.UsdGeom.Mesh(p).GetPointsAttr().Get())
                T=np.linalg.inv(bodyT)@env._wpos_mat(p)
                points.append(v@T[:3,:3].T+T[:3,3])
            if points:
                v=np.concatenate(points);out[path]=[v.min(0).tolist(),v.max(0).tolist()]
        return out

    def save(self,result,complete=True):
        import h5py
        out=self.output;obs=self.observations;acts=self.actions;n=len(acts)
        if len(obs)!=n+1:raise RuntimeError('Observation/action alignment broken')
        arrays={k:np.stack([r[k] for r in obs]) for k in ['qpos','qvel','command','actuator_effort',
                 'projected_joint_force','state14','positions','quaternions']}
        arrays.update(paths=np.array(self.paths),phases=np.array([r['phase'] for r in obs]),
                      sim_time=np.arange(n+1)/24.,wall_time_ns=np.array([r['wall_time_ns'] for r in obs]),
                      claw_mode=np.array([r['claw_mode'] for r in obs]),inside_tray=np.array([r['inside_tray'] for r in obs]))
        right_offset=len(self.names['left']);idx=self.env._dof_idx['right']
        arrays['hand_qpos']=arrays['qpos'][:,[right_offset+idx[j] for j in JOINTS]]
        arrays['actions14']=np.stack([r['action14'] for r in acts]);arrays['commanded_qpos']=np.stack([r['command'] for r in acts])
        hand_modes = 'hand_mode' in obs[0]
        if hand_modes:
            arrays['hand_mode']=np.array([r['hand_mode'] for r in obs],dtype=np.int32)
            arrays['action_hand_mode']=np.array([r['hand_mode'] for r in acts],dtype=np.int32)
            arrays['hand_closure_command']=np.array([r['hand_closure_command'] for r in acts])
            arrays['teleop_control_valid']=np.array([r['teleop_control_valid'] for r in acts])
        np.savez_compressed(out/'trace.npz',**arrays)
        h5path=out/f'episode_{self.episode_index:06d}.hdf5'
        with h5py.File(h5path,'w') as f:
            f.attrs.update(sim=True,compress=False,fps=24.,episode_index=self.episode_index,complete=False,
                           task='Pick up the carrot with the right gripper and place it inside the basket.')
            f.attrs['numeric_complete']=bool(complete)
            f.attrs['expert_strategy']=result.get('expert_strategy','baseline')
            f.create_dataset('observations/qpos',data=arrays['state14'][:-1])
            f.create_dataset('action',data=arrays['actions14'])
            f.create_dataset('timestamp',data=arrays['sim_time'][:-1])
            f.create_dataset('frame_index',data=np.arange(n,dtype=np.int64))
            f.create_dataset('task_index',data=np.zeros(n,dtype=np.int64))
            f.create_dataset('episode_index',data=np.full(n,self.episode_index,dtype=np.int64))
            f.create_dataset('task_control_valid',data=arrays['teleop_control_valid'] if hand_modes else arrays['claw_mode'][:-1])
            for k in ['qpos','qvel','command','actuator_effort','projected_joint_force','positions','quaternions','sim_time','wall_time_ns']:
                f.create_dataset('raw/observations/'+k,data=arrays[k],compression='lzf')
            f.create_dataset('raw/actions/commanded_qpos',data=arrays['commanded_qpos'])
            f.create_dataset('raw/actions/claw_mode',data=np.array([r['claw_mode'] for r in acts]))
            if hand_modes:
                f.create_dataset('raw/observations/hand_mode',data=arrays['hand_mode'])
                f.create_dataset('raw/actions/hand_mode',data=arrays['action_hand_mode'])
                f.create_dataset('raw/actions/hand_closure_command',data=arrays['hand_closure_command'])
                f.attrs['hand_mode_names']=json.dumps({1:'FREE',2:'HAND',3:'CLAW',5:'PINCH'})
                f.attrs['action14_is_lossy_hand_projection']=True
            f.create_dataset('raw/observations/inside_tray',data=arrays['inside_tray'])
            for k in self.micro[0]:
                f.create_dataset('raw/physics_240hz/'+k,data=np.stack([r[k] for r in self.micro]),compression='lzf')
            f.create_dataset('raw/physics_240hz/timestamp',data=np.arange(1,n*10+1)/240.)
            f.create_dataset('phase',data=np.array([r['phase'].encode() for r in obs[:-1]]))
            f.create_dataset('terminal/state14',data=arrays['state14'][-1])
        try:commit=subprocess.check_output(['git','rev-parse','HEAD'],cwd=Path(__file__).resolve().parent,text=True,stderr=subprocess.DEVNULL).strip()
        except Exception:commit='working-tree'
        from isaac.carrot_appearance import REVISION
        manifest={'appearance_version':REVISION,'episode_index':self.episode_index,'hdf5':h5path.name,'seed':self.seed,'utc_start':self.utc,'control_hz':24,'physics_hz':240,
                  'transitions':n,'observations':n+1,'timing':'observation s_t before action u_t, then 10 physics steps to s_t+1',
                  'task':'Pick up the carrot with the right gripper and place it inside the basket.',
                  'numeric_complete':complete,'sensor_complete':False,'git_commit':commit,
                  'scene_parameters':self.env.episode_parameters,'dof_names_by_side':self.names,
                  'state_action_order':'left 6 arm radians, left closure, right 6 arm radians, right closure',
                  'closure_feedback':'least-squares projection of actual right hand joints onto two-segment gripper manifold; full actual hand qpos retained',
                  'action_semantics':'absolute joint position targets, gripper absolute closure 0=open 1=closed; no ALOHA sign/width adaptation',
                  'full_raw_joint_order':'left articulation dof_names then right articulation dof_names',
                  'effort_semantics':'get_dof_efforts: commanded actuator effort; get_dof_projected_joint_forces: solver feedback',
                  'rgb_provenance':'to be rendered at every recorded state with physics removed, no resimulation',
                  'collision_bounds_local':self.collision_bounds,'result':result}
        if hand_modes:
            manifest.update(hand_mode_names={1:'FREE',2:'HAND',3:'CLAW',5:'PINCH'},
                            full_hand_state='raw/observations/qpos; joint names in dof_names_by_side',
                            full_hand_action='raw/actions/commanded_qpos; model radians',
                            legacy_14d_projection='Lossy projection onto the historical claw manifold; not a complete action/state for modes 1/2/3/5. Use full raw joints and per-action hand_mode.',
                            hand_input='Biyi calibrated finger features; modes 3/5 share index_flexion')
        (out/'manifest.json').write_text(json.dumps(manifest,indent=2))
        (out/'scene_config.json').write_text(json.dumps(__import__('isaac.env',fromlist=['CFG']).CFG,indent=2))
