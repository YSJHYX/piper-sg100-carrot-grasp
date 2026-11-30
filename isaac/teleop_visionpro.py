"""Live PhysX teleoperation through AVP Biyi in its existing Python environment.

--arms left/right/both selects matching headset hands and SG100 grippers.
C anchors/re-anchors; L pauses and returns home; Enter resumes after homing.
1/2/3/5 select Biyi modes; R records; S saves; Q exits. A tracking gap
holds only that hand's robot; short gaps recover without ending the session.
"""
import argparse
from ipaddress import IPv4Address
import json
from pathlib import Path
import select
import sys
import time
from types import SimpleNamespace

import numpy as np
from scipy.spatial.transform import Rotation

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from isaac.avp_client import AVPClient
from isaac.record_visionpro import (latest_wrist, wrist_action, TerminalKeys, PhysicsEpisodes,
                                   prepare_open_gripper)
from isaac.episode_capture import EpisodeCapture
from isaac.raw_writer import check_writer
from isaac.secure_grip import smooth_progress
from isaac.gripper import BIYI_MODES, JOINTS, pose, slew_pose
from isaac.visionpro_preview import DEFAULT_PLACEMENT


def prepare_pinch_gripper(env, side='right'):
    joints = env._dof_read(side, env.JNAMES).astype(float)
    lifted = env._fk_flange(side, joints)
    lifted[2, 3] += 0.12
    for seed in (joints, [0, 0.6, -1.4, 0, 0.8, 0], [0, 1.3, -1.8, 0, 0.5, 0]):
        target = env._solve_flange_ik(lifted, seed, max_nfev=180, rotation_weight=0.16, side=side)
        achieved = env._fk_flange(side, target)
        position_error = np.linalg.norm(achieved[:3, 3] - lifted[:3, 3])
        orientation_error = Rotation.from_matrix(achieved[:3, :3] @ lifted[:3, :3].T).magnitude()
        if position_error <= 0.008 and orientation_error <= 0.10:
            break
    else:
        raise RuntimeError('Could not obtain clearance for gripper conversion')
    for tick in range(1, 481):
        env._targets(side, q_arm=joints + smooth_progress(tick / 480) * (target - joints))
        env.sim.step(render=False)
    env.hold_until(side, target, max_steps=480)
    actual = env._fk_flange(side, env._dof_read(side, env.JNAMES))
    if actual[2, 3] < lifted[2, 3] - 0.02:
        raise RuntimeError(f'Insufficient {side} gripper clearance: actual={actual[:3,3].tolist()}, '
                           f'required={lifted[:3,3].tolist()}, q={env._dof_read(side, env.JNAMES).tolist()}, target={target.tolist()}')
    initial = env.hand_positions(side)
    open_pose = pose(0)
    opened = np.array([open_pose[joint] for joint in JOINTS])
    for tick in range(1, 961):
        hand = initial + smooth_progress(tick / 960) * (opened - initial)
        env.command_hand(dict(zip(JOINTS, hand)), side=side)
        env.sim.step(render=False)
    for _ in range(240):
        env.sim.step(render=False)
    env.set_claw_mode(True, side=side)



def selected_sides(mode):
    return ('left', 'right') if mode == 'both' else (mode,)


def samples(streamer, sides, *, allow_partial=False, timeout_ns=750_000_000):
    # A dual-arm command always uses a single tracking frame for both hands.
    sample = streamer.get_latest()
    snapshot = SimpleNamespace(get_latest=lambda: sample)
    values = {}
    for side in sides:
        frame = latest_wrist(snapshot, side, timeout_ns=timeout_ns)
        pinch = None if frame is None else getattr(frame.hand, 'pinch_distance', None)
        mapped = None if frame is None else getattr(frame.hand, 'model_joints', None)
        valid = mapped is not None or (pinch is not None and np.isfinite(pinch) and 0 <= pinch < .3)
        values[side] = ((frame.sequence, frame.received_ns, frame.wrist, float(pinch or 0), frame.hand)
                       if valid and mapped is not None else
                       (frame.sequence, frame.received_ns, frame.wrist, float(pinch)) if valid else None)
    return values if allow_partial or all(value is not None for value in values.values()) else None


def drive(env, current, anchors, basis, gain):
    # Resolve both commands before applying either; invalid input cannot move half a pair.
    actions = {}
    for side, sample in current.items():
        flange = env._fk_flange(side, env._dof_read(side, env.JNAMES))
        closure = sample[4].closure if len(sample) > 4 else np.clip((.070-sample[3])/.050, 0., 1.)
        actions[side] = wrist_action(sample[2], anchors[side]['wrist'], flange,
                                     anchors[side]['flange'], basis, gain, closure)
    for side, action in actions.items():
        env._apply_cartesian_delta(action, side=side)
    return actions


def hold(env, sides):
    for side in sides:
        env._targets(side, q_arm=env._dof_read(side, env.JNAMES))
        # Hold measured fingers too: do not continue closing after tracking loss.
        env.command_hand(dict(zip(JOINTS, env.hand_positions(side))), side=side)


class HandControl:
    """Per-hand loss recovery; never extrapolate or command an invalid hand."""
    def __init__(self, sides, grace=2.):
        self.sides = sides
        self.grace = grace
        self.active = False
        self.reset()

    def reset(self):
        self.state = {s:dict(anchor=None, sequence=None, lost_since=None, blocked=False, status='paused')
                      for s in self.sides}

    def _anchor(self, env, side, sample):
        self.state[side].update(anchor=dict(wrist=sample[2].copy(),
            flange=env._fk_flange(side, env._dof_read(side, env.JNAMES))),
            sequence=sample[0], lost_since=None, blocked=False, status='tracking')

    def arm(self, env, current, now):
        self.reset()
        self.active = any(current.get(s) is not None for s in self.sides)
        for side in self.sides:
            if current.get(side) is not None:
                self._anchor(env, side, current[side])
            else:
                self.state[side]['status'] = 'waiting_for_hand'
        return self.active

    def pause(self, env):
        hold(env, self.sides)
        self.active = False
        self.reset()

    def update(self, env, current, basis, gain, now):
        if not self.active:
            return {}
        usable, anchors = {}, {}
        for side in self.sides:
            state, sample = self.state[side], current.get(side)
            if sample is None:
                if state['lost_since'] is None:
                    hold(env, (side,))
                    state.update(lost_since=now, status='tracking_hold')
                if now-state['lost_since'] >= self.grace and state['anchor'] is not None:
                    state.update(blocked=True, status='reanchor_required')
                continue
            if state['blocked'] or (state['lost_since'] is not None and
                    state['anchor'] is not None and now-state['lost_since'] >= self.grace):
                state.update(blocked=True, status='reanchor_required')
                continue
            if state['anchor'] is None or state['lost_since'] is not None:
                # Recovery rebases to measured robot and hand poses, avoiding a jump.
                self._anchor(env, side, sample)
                continue
            if sample[0] != state['sequence']:
                usable[side], anchors[side] = sample, state['anchor']
                state.update(sequence=sample[0], status='tracking')
        return drive(env, usable, anchors, basis, gain) if usable else {}


class RemoteHandModes:
    """Biyi targets from the AVP environment, slew-limited in the PhysX loop."""
    def __init__(self, env, configuration, mode):
        self.env, self.configuration, self.mode = env, configuration, mode
        self.metadata = configuration['metadata']
        self.calibration_path = Path(configuration['calibration_path'])
        self.semantics_path = Path(configuration['semantics_path'])
        self.commanded = {s: env.hand_positions(s).astype(float) for s in ('left','right')}
        self.neutral_pending = set()

    def neutral(self, mode, limits):
        side = next(s for s in self.env.hand_limits if self.env.hand_limits[s] is limits)
        return self.configuration['neutral'][str(mode)][side]

    def select(self, mode):
        self.mode = mode
        self.neutral_pending = {'left','right'}
        print(f'HAND_MODE {mode} {BIYI_MODES[mode]}', flush=True)

    def apply(self, current, controller, dt):
        for side in self.commanded:
            sample = current.get(side)
            tracking = controller.active and side in controller.state and controller.state[side]['status'] == 'tracking'
            if controller.active and side in controller.state and not tracking:
                self.commanded[side] = self.env.hand_positions(side).astype(float)
                continue
            if tracking and sample is not None and len(sample) > 4 and sample[4].hand_mode == self.mode:
                goal = sample[4].model_joints
                self.neutral_pending.discard(side)
            elif side in self.neutral_pending:
                goal = self.neutral(self.mode, self.env.hand_limits[side])
            else:
                self.commanded[side] = self.env.hand_positions(side).astype(float)
                continue
            values = slew_pose(self.commanded[side], goal, dt)
            self.env.command_hand(values, side=side)
            self.commanded[side] = np.array([values[j] for j in JOINTS])
            if np.max(np.abs(self.commanded[side]-np.array([goal[j] for j in JOINTS]))) < 1e-6:
                self.neutral_pending.discard(side)


class ReturnHome:
    """Nonblocking position-target return to this session's startup arm pose."""
    def __init__(self, env, sides):
        self.env, self.sides = env, sides
        lower, upper = np.asarray([env.jlim[j] for j in env.JNAMES]).T
        self.arm_goal = {s:np.clip(env._dof_read(s, env.JNAMES).astype(float), lower, upper).copy()
                         for s in sides}
        self.carrot_goal = tuple(value.copy() for value in env.carrot_pose())
        self.carrot_reset = False
        self.active = False
        self.phase = 'paused'
        self.elapsed = self.duration = 0.
        self.errors = {}

    def start(self, mapper):
        if self.active:
            return
        self.arm_start = {s:self.env._dof_read(s,self.env.JNAMES).astype(float).copy() for s in self.sides}
        self.hand_start = {s:self.env.hand_positions(s).astype(float).copy() for s in self.sides}
        self.hand_goal = {s:np.array([mapper.neutral(mapper.mode,self.env.hand_limits[s])[j] for j in JOINTS])
                          for s in self.sides}
        arm_distance = max(np.max(np.abs(self.arm_goal[s]-self.arm_start[s])) for s in self.sides)
        hand_distance = max(np.max(np.abs(self.hand_goal[s]-self.hand_start[s])) for s in self.sides)
        # Quintic interpolation has peak speed 1.875 * distance / duration.
        self.duration = max(2., 1.875*arm_distance/.6, 1.875*hand_distance/1.5)
        self.elapsed, self.errors, self.active, self.phase = 0., {}, True, 'homing'
        self.carrot_reset = False
        print(f'HOMING arms={",".join(self.sides)} duration={self.duration:.2f}s; Enter after completion.', flush=True)

    def update(self, dt):
        if not self.active:
            return
        if not np.isfinite(dt) or dt <= 0:
            raise ValueError('Homing time step must be positive and finite')
        self.elapsed += dt
        fraction = min(1.,self.elapsed/self.duration)
        blend = smooth_progress(fraction)
        for side in self.sides:
            self.env._targets(side,q_arm=self.arm_start[side]+blend*(self.arm_goal[side]-self.arm_start[side]))
            hand = self.hand_start[side]+blend*(self.hand_goal[side]-self.hand_start[side])
            self.env.command_hand(dict(zip(JOINTS,hand)),side=side)
        if fraction == 1.:
            self.errors = {s:dict(arm_rad=float(np.max(np.abs(self.env._dof_read(s,self.env.JNAMES)-self.arm_goal[s]))),
                                 hand_rad=float(np.max(np.abs(self.env.hand_positions(s)-self.hand_goal[s]))))
                           for s in self.sides}
            if all(v['arm_rad'] <= .04 and v['hand_rad'] <= .08 for v in self.errors.values()):
                # Restore only after the arm/hand return. Active capture includes
                # this explicit scene reset, labelled separately from teleoperation.
                self.env.reset_carrot(*self.carrot_goal)
                self.carrot_reset = True
                self.active, self.phase = False, 'ready'
                print('HOME_READY: robot and carrot reset; control paused. Recording continues if active; S saves; Enter re-anchors.', flush=True)
            elif self.elapsed > self.duration+4.:
                hold(self.env,self.sides)
                self.active, self.phase = False, 'blocked'
                print('HOME_BLOCKED: return incomplete; holding measured joints. L retries; Enter re-anchors.', flush=True)

    def status(self):
        return dict(active=self.active,phase=self.phase,remaining_seconds=max(0.,self.duration-self.elapsed),
                    errors=self.errors,carrot_reset=self.carrot_reset)


def pause_and_home(controller, mapper, episodes, home):
    if home.active:
        return
    controller.pause(home.env)
    mapper.neutral_pending.clear()
    home.env._visionpro_control_valid = False
    home.env._visionpro_valid_by_side = dict(left=False,right=False)
    # L changes control state only; retain the same logger until S saves.
    home.start(mapper)


def capture_phase(home, was_homing, actions, controller):
    if was_homing:
        return 'scene_reset' if home.carrot_reset and home.phase == 'ready' else 'return_home'
    if actions:
        return 'teleop'
    return 'tracking_hold' if controller.active else 'paused'


def flange_feedback(env, paths, positions, quaternions):
    """Independent PhysX tensor readback versus the URDF FK used by IK."""
    from isaac.piperx_ik import pose_error
    output = {}
    for side in ('left', 'right'):
        index = paths.index(f'/World/Arm_{side}/flange_link')
        measured = np.eye(4)
        w,x,y,z = quaternions[index]
        measured[:3,:3] = Rotation.from_quat([x,y,z,w]).as_matrix()
        measured[:3,3] = positions[index]
        fk = env._fk_flange(side, env._dof_read(side, env.JNAMES))
        position, angle = pose_error(measured, fk)
        targets = np.asarray(env._art[side].get_dof_position_targets().numpy())[0]
        arm_targets = targets[[env._dof_idx[side][j] for j in env.JNAMES]]
        drive_position, drive_angle = pose_error(measured, env._fk_flange(side, arm_targets))
        output[side] = dict(fk_vs_physx_position_m=position, fk_vs_physx_angle_rad=angle,
                            drive_tracking_position_m=drive_position, drive_tracking_angle_rad=drive_angle,
                            drive_max_joint_error_rad=float(np.max(np.abs(arm_targets-env._dof_read(side,env.JNAMES)))),
                            measured_position=measured[:3,3].tolist(),
                            **getattr(env, '_ik_diagnostics', {}).get(side, {}))
    return output


def smoke(env, sides, output):
    before = {s: env._dof_read(s, env.JNAMES).astype(float) for s in ('left', 'right')}
    expected_hand = {s: np.asarray(env._art[s].get_dof_position_targets().numpy())[0,
                         [env._dof_idx[s][j] for j in JOINTS]].copy() for s in sides}
    for side in sides:
        target = before[side].copy()
        target[0] += .08
        env._targets(side, q_arm=target)
    for _ in range(480):
        env.sim.step(render=False)
    after = {s: env._dof_read(s, env.JNAMES).astype(float) for s in ('left', 'right')}
    hand = {s: env.hand_positions(s).tolist() for s in sides}
    result = dict(arms=list(sides), arm_before={s:q.tolist() for s,q in before.items()},
                  arm_after={s:q.tolist() for s,q in after.items()}, hand_after=hand,
                  hand_targets={s:q.tolist() for s,q in expected_hand.items()})
    result['passed'] = all(np.isfinite(after[s]).all() and abs(after[s][0]-before[s][0])>.04 for s in sides)
    result['hand_passed'] = all(np.max(np.abs(np.array(hand[s])-expected_hand[s])) < .15 for s in sides)
    result['passed'] &= result['hand_passed']
    output.write_text(json.dumps(result, indent=2)+'\n')
    print('PHYSICS_SMOKE ' + json.dumps(result), flush=True)
    if not result['passed']:
        raise RuntimeError('Physical arm/hand target tracking did not pass')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--ip', type=IPv4Address)
    parser.add_argument('--arms', choices=('left', 'right', 'both'), default='right')
    parser.add_argument('--ik', choices=('piperx',), default='piperx', help='Pinned PiperX URDF inverse kinematics')
    parser.add_argument('--pose-transport', choices=('grpc','webrtc'), default='grpc')
    parser.add_argument('--tracking-timeout', type=float, default=.75, help='Maximum tracking packet age in seconds')
    parser.add_argument('--tracking-grace', type=float, default=2., help='Short per-hand gaps recover automatically within this duration')
    parser.add_argument('--avp-python', type=Path, default=Path.home()/'miniconda3/envs/avp_sg100/bin/python')
    parser.add_argument('--avp-root', type=Path, default=ROOT/'assets/local/avp-sg100')
    parser.add_argument('--hand-mode', type=int, choices=(1,2,3,5), default=1)
    parser.add_argument('--hand-calibration', type=Path, help='Biyi schema-v3 calibration YAML')
    parser.add_argument('--dataset', type=Path, default=ROOT/'datasets/piper_sg100_visionpro')
    parser.add_argument('--episode-index', type=int, help='Default: next unused episode number')
    parser.add_argument('--max-seconds', type=float, default=90.,
                        help='Legacy compatibility option; interactive recording ends with S, without a time limit')
    parser.add_argument('--writer-python', type=Path, default=Path.home()/'miniconda3/envs/pi05/bin/python',
                        help='Existing Python with NumPy/h5py, for numeric file writing only')
    parser.add_argument('--joint-step', type=float, default=.08, help='Maximum joint target change per 24 Hz step, radians')
    parser.add_argument('--translation-gain', type=float, default=1.)
    parser.add_argument('--axis-yaw-deg', type=float, default=0.)
    parser.add_argument('--preview-pose', nargs=4, type=float, default=list(DEFAULT_PLACEMENT),
                        help='AVP Z-up placement X Y Z YAW_DEG: +Y is forward, +Z is up (metres)')
    parser.add_argument('--preview-triangles', type=int, default=300)
    parser.add_argument('--headless', action='store_true')
    parser.add_argument('--smoke-test', action='store_true', help='Physical test without connecting a headset')
    parser.add_argument('--output', type=Path, default=ROOT/'outputs/visionpro_live')
    args = parser.parse_args()
    if args.ip is None and not args.smoke_test:
        parser.error('--ip is required for headset control')
    if not (np.isfinite(args.translation_gain) and 0 < args.translation_gain <= 4
            and np.isfinite(args.axis_yaw_deg) and np.isfinite(args.preview_pose).all()
            and 20 <= args.preview_triangles <= 2000 and .1 <= args.tracking_timeout <= 2
            and .1 <= args.tracking_grace <= 10 and .005 <= args.joint_step <= .15
            and 0 < args.max_seconds <= 300 and (args.episode_index is None or args.episode_index >= 0)):
        parser.error('Invalid gain, placement, tracking timeout, joint step or recording length')
    args.seed = 0
    args.dataset = args.dataset.resolve()
    if args.episode_index is None:
        existing = [int(p.name[8:]) for p in (args.dataset/'raw').glob('episode_*') if p.name[8:].isdigit()]
        args.episode_index = max(existing, default=-1)+1
    if (args.dataset/'raw'/f'episode_{args.episode_index:06d}').exists():
        parser.error('Episode already exists; use an unused --episode-index')
    args.output.mkdir(parents=True, exist_ok=True)
    check_writer(args.writer_python)
    from isaac.env import PiperVLAEnv
    env = PiperVLAEnv(render=False, gui=not args.headless, physics_only=args.headless)
    client = episodes = keys = None
    exit_code = 1
    sides = selected_sides(args.arms)
    env._teleop_joint_step = args.joint_step
    env._numeric_writer_python = args.writer_python
    print('IK_BACKEND=piperx_urdf; implementation=project_numeric_SO3; vendor_sdk=false', flush=True)
    try:
        env.reset()
        client = AVPClient(args.ip or '127.0.0.1', args.avp_python, args.avp_root)
        configuration = client.call('hand_config', limits=env.hand_limits,
                                    calibration=None if args.hand_calibration is None else str(args.hand_calibration.resolve()))
        mapper = RemoteHandModes(env, configuration, args.hand_mode)
        # Restore all physical finger limits before applying Biyi mode targets.
        for side in ('left','right'):
            env.set_claw_mode(False, side=side)
        prepare_open_gripper(env, mapper, args.hand_mode)
        mapper.commanded = {s:env.hand_positions(s).astype(float) for s in ('left','right')}
        home = ReturnHome(env,sides)
        client.hand_mode = args.hand_mode
        env._visionpro_hand_mode = args.hand_mode
        env._visionpro_control_valid = False
        env._visionpro_valid_by_side = dict(left=False, right=False)
        (args.output/'session.json').write_text(json.dumps(dict(ip=str(args.ip), arms=args.arms,
            initial_hand_mode=args.hand_mode, ik='project_numeric_SO3', vendor_sdk=False,
            hand_mapping=mapper.metadata, dataset=str(args.dataset), capture_enabled=True,
            joint_step_rad=args.joint_step), indent=2)+'\n')
        from isaacsim.core.experimental.prims import RigidPrim
        from pxr import UsdPhysics
        from isaac.visionpro_preview import VisionProPreview
        paths = [str(p.GetPath()) for p in env.stage.Traverse() if p.HasAPI(UsdPhysics.RigidBodyAPI)]
        bodies = RigidPrim(paths)
        if not bodies.is_physics_tensor_entity_valid():
            raise RuntimeError('Preview and recording require live PhysX poses')
        paths = list(bodies.paths)
        positions, quaternions = (np.asarray(a.numpy()) for a in bodies.get_world_poses())
        feedback = flange_feedback(env, paths, positions, quaternions)
        print('FK_PHYSX_CHECK '+json.dumps(feedback), flush=True)
        if any(v['fk_vs_physx_position_m'] > .005 or v['fk_vs_physx_angle_rad'] > .02 for v in feedback.values()):
            raise RuntimeError('URDF FK does not match measured PhysX flange; control blocked')
        episodes = PhysicsEpisodes(env, bodies, paths, mapper, args)
        if args.smoke_test:
            # This explicitly labelled simulation test does not use headset input.
            args.capture_source = 'simulation_smoke_no_headset'
            smoke(env, sides, args.output/'physics_smoke.json')
            for side in ('left','right'):
                env.set_claw_mode(False, side=side)
            ik_steps = []
            for _ in range(16):
                for side in sides:
                    before = env._dof_read(side,env.JNAMES).astype(float)
                    target = env._apply_cartesian_delta([.001,.001,0,0,0,0,0],side=side)
                    if np.max(np.abs(target-before)) > args.joint_step+1e-5:
                        raise RuntimeError('Live IK exceeded its joint step bound')
                for _ in range(env.PHYS_STEPS_PER_ACTION):
                    env.sim.step(render=False)
                positions, quaternions = (np.asarray(a.numpy()) for a in bodies.get_world_poses())
                ik_steps.append(flange_feedback(env,paths,positions,quaternions))
            (args.output/'ik_physics_steps.json').write_text(json.dumps(ik_steps,indent=2))
            if any(v['drive_tracking_position_m'] > .01 or v['drive_tracking_angle_rad'] > .05
                   for frame in ik_steps for v in frame.values()):
                raise RuntimeError('Live Cartesian IK target tracking failed')
            mode_results = []
            for mode in (1,2,3,5):
                mapper.select(mode)
                controller = HandControl(sides, args.tracking_grace)
                for _ in range(60):
                    mapper.apply({}, controller, 1/env.CTRL_HZ)
                    for _ in range(env.PHYS_STEPS_PER_ACTION):
                        env.sim.step(render=False)
                mode_results.append(dict(mode=mode, sides={s:dict(
                    measured=env.hand_positions(s).tolist(),
                    target=list(mapper.neutral(mode,env.hand_limits[s]).values())) for s in ('left','right')}))
            (args.output/'hand_mode_physics.json').write_text(json.dumps(mode_results,indent=2))
            env._visionpro_hand_mode = 5
            episodes.start()
            for _ in range(3):
                episodes.logger.tick('simulation_smoke_no_headset')
            episodes.save('simulation_smoke')
            # Between-episode disturbance verifies that L restores pose AND motion.
            moved_position, moved_rotation = env.carrot_pose()
            moved_position += np.array([.03,0,.05])
            moved_rotation = np.roll(moved_rotation,1)
            env._rb['carrot'].set_world_poses(moved_position[None],moved_rotation[None])
            env._rb['carrot'].set_velocities(linear_velocities=[[.1,.1,.1]],angular_velocities=[[.1,.2,.3]])
            pause_and_home(controller,mapper,episodes,home)
            for _ in range(int((home.duration+5)*env.CTRL_HZ)):
                home.update(1/env.CTRL_HZ)
                if home.phase == 'ready':
                    restored_position, restored_rotation = env.carrot_pose()
                    velocity = tuple(np.asarray(value.numpy()) for value in env._rb['carrot'].get_velocities())
                    if (not np.allclose(restored_position,home.carrot_goal[0],atol=1e-5)
                            or abs(np.dot(restored_rotation,home.carrot_goal[1])) < 1-1e-5
                            or any(np.max(np.abs(value)) > 1e-5 for value in velocity)):
                        raise RuntimeError('Carrot reset did not restore its pose and clear its velocities')
                for _ in range(env.PHYS_STEPS_PER_ACTION):
                    env.sim.step(render=False)
                if not home.active:
                    break
            (args.output/'home_physics.json').write_text(json.dumps(home.status(),indent=2)+'\n')
            if home.phase != 'ready' or controller.active:
                raise RuntimeError('Physical return home did not reach the paused ready state')
            positions, quaternions = (np.asarray(a.numpy()) for a in bodies.get_world_poses())
            (args.output/'fk_physx_check.json').write_text(json.dumps(flange_feedback(env,paths,positions,quaternions),indent=2))
            exit_code = 0
            return
        preview = VisionProPreview(env.stage, paths, args.preview_triangles)
        package = args.output/'piperx_preview.usdz'
        preview.export_package(package)
        preview.place(positions, quaternions)
        if not args.headless:
            from isaacsim.core.utils.viewports import set_camera_view
            set_camera_view(eye=[1.4,1.6,1.7], target=[0,0,.8])
        print(f'Connecting AVP {args.ip}; arms={args.arms}; triangles={preview.preview_triangles}', flush=True)
        x, y, z, yaw = args.preview_pose
        print(f'PREVIEW_PLACEMENT headset origin xyz=({x:g}, {z:g}, {-y:g}) m; yaw={yaw:g} deg', flush=True)
        client.call('configure', package=str(package.resolve()), placement=args.preview_pose, hz=24,
                    pose_transport=args.pose_transport)
        basis = Rotation.from_euler('z', args.axis_yaw_deg, degrees=True).as_matrix()
        controller = HandControl(sides, args.tracking_grace)
        count = 0
        print('VISIONPRO_READY: 1 FREE | 2 HAND | 3 CLAW | 5 PINCH | C anchor | L pause/home | R record | S save | Q quit', flush=True)
        print('Enter toggles control pause; L homes without stopping recording; S saves even during homing. R records raw physics only.', flush=True)
        deadline = time.monotonic()
        last_status = 0.
        previous_states = None
        keys = TerminalKeys().__enter__()
        while env.app.is_running():
            current = samples(client, sides, allow_partial=True, timeout_ns=int(args.tracking_timeout*1e9))
            now = time.monotonic()
            command = keys.poll(0)
            if 'q' in command:
                break
            for key in command:
                if key == 'l':
                    pause_and_home(controller,mapper,episodes,home)
                elif key == 's':
                    episodes.save('operator_save')
                elif home.active:
                    if key in ('c','r','\n','\r'):
                        print('HOMING: wait for HOME_READY, then Enter to resume.', flush=True)
                elif key in '1235':
                    mode = int(key)
                    client.hand_mode = mode
                    env._visionpro_hand_mode = mode
                    mapper.select(mode)
                    episodes.mode_changed(mode)
                elif key in ('c','r','\n','\r'):
                    if key in ('\n','\r') and controller.active and not any(s['blocked'] for s in controller.state.values()):
                        controller.pause(env)
                        mapper.neutral_pending.clear()
                        print('PAUSED: C to anchor again.', flush=True)
                    elif key != 'r' or not controller.active:
                        if controller.arm(env, current, now):
                            print('ARMED '+args.arms, flush=True)
                        else:
                            print('Fresh selected-hand tracking is required for C/R.', flush=True)
                    if key == 'r' and controller.active:
                        episodes.start()
            ready = client.wait_for_sim_channel(0)
            was_homing = home.active
            if was_homing:
                home.update(1/env.CTRL_HZ)
                actions = {}
                mapper.commanded = {s:env.hand_positions(s).astype(float) for s in ('left','right')}
            else:
                actions = controller.update(env, current, basis, args.translation_gain, now)
            if actions:
                count += 1
            if not was_homing:
                mapper.apply(current, controller, 1/env.CTRL_HZ)
            states = {s:controller.state[s]['status'] for s in sides}
            if home.active:
                states.update(dict.fromkeys(sides,'homing'))
            env._visionpro_control_valid = controller.active and any(s == 'tracking' for s in states.values())
            env._visionpro_valid_by_side = {s:bool(controller.active and states.get(s) == 'tracking')
                                           for s in ('left','right')}
            if states != previous_states:
                print('HAND_STATUS '+json.dumps(states), flush=True)
                previous_states = states
            if episodes.logger is not None:
                phase = capture_phase(home, was_homing, actions, controller)
                episodes.hold_steps += phase == 'tracking_hold'
                episodes.logger.tick(phase)
                episodes.overruns += time.monotonic()-deadline > 1/env.CTRL_HZ
            else:
                for _ in range(env.PHYS_STEPS_PER_ACTION):
                    env.sim.step(render=False)
            positions, quaternions = (np.asarray(a.numpy()) for a in bodies.get_world_poses())
            preview.place(positions, quaternions)
            if ready:
                client.send_poses(preview, positions, quaternions)
            if now-last_status >= 1:
                diagnostic = flange_feedback(env, paths, positions, quaternions)
                status = dict(timestamp_unix=time.time(), ik='project_numeric_SO3', ik_diagnostics=diagnostic, hand_mode=mapper.mode,
                    hands=states, homing=home.status(), control_frames=count, recording=episodes.logger is not None,
                    next_episode=episodes.index, bridge=client.call('status'))
                target = args.output/'live_status.json'
                temporary = target.with_suffix('.tmp')
                temporary.write_text(json.dumps(status, indent=2)+'\n')
                temporary.replace(target)
                with (args.output/'control_diagnostics.jsonl').open('a') as log:
                    log.write(json.dumps(dict(monotonic=now, **status))+'\n')
                last_status = now
            if not args.headless:
                env.sim.render()
            deadline += 1/env.CTRL_HZ
            time.sleep(max(0, deadline-time.monotonic()))
            if time.monotonic()-deadline > 1/env.CTRL_HZ:
                deadline = time.monotonic()
        exit_code = 0
    except KeyboardInterrupt:
        exit_code = 0
    except Exception:
        import traceback
        traceback.print_exc()
        raise
    finally:
        try:
            if keys is not None:
                keys.__exit__(None,None,None)
            if episodes is not None and episodes.logger is not None:
                episodes.save('operator_quit' if exit_code == 0 else 'runtime_error')
        finally:
            try:
                if client is not None:
                    client.cleanup()
            finally:
                env.close(exit_code=exit_code)


if __name__ == '__main__':
    main()
