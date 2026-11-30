"""Interactive Vision Pro teleoperation and physics-only episode recording."""

import argparse
from dataclasses import dataclass
import hashlib
from ipaddress import IPv4Address
import json
import math
import os
from pathlib import Path
import select
import shutil
import sys
import tempfile
import time

import numpy as np
from scipy.spatial.transform import Rotation

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from isaac.episode_capture import EpisodeCapture
from isaac.gripper import BIYI_MODES, BiyiHandMapper, JOINTS, slew_pose
from isaac.secure_grip import smooth_progress
from isaac.visionpro_preview import DEFAULT_PLACEMENT, VisionProPreview

TRACKING_TIMEOUT_NS = 250_000_000


@dataclass
class TrackingFrame:
    sequence: int
    received_ns: int
    wrist: np.ndarray
    hand: object


def latest_wrist(streamer, side='right', *, timeout_ns=TRACKING_TIMEOUT_NS):
    tracking = streamer.get_latest()
    if (tracking is None or not getattr(tracking, side + '_hand_valid', False)
            or getattr(tracking, side, None) is None or tracking.frame_sequence is None):
        return None
    received_ns = tracking.received_monotonic_ns
    if received_ns is None or not 0 <= time.monotonic_ns() - received_ns < timeout_ns:
        return None
    wrist = np.asarray(getattr(tracking, side).wrist, dtype=float)
    if (wrist.shape != (4, 4) or not np.isfinite(wrist).all()
            or not np.allclose(wrist[3], [0, 0, 0, 1], atol=1e-5)):
        return None
    rotation = wrist[:3, :3]
    if not np.allclose(rotation.T @ rotation, np.eye(3), atol=1e-3) or np.linalg.det(rotation) <= 0:
        return None
    return TrackingFrame(tracking.frame_sequence, received_ns, wrist, getattr(tracking, side))


def wrist_action(wrist, wrist_anchor, flange, flange_anchor, basis, gain, closure):
    position = flange_anchor[:3, 3] + gain * (basis @ (wrist[:3, 3] - wrist_anchor[:3, 3]))
    relative_rotation = basis @ wrist[:3, :3] @ wrist_anchor[:3, :3].T @ basis.T
    correction = relative_rotation @ flange_anchor[:3, :3] @ flange[:3, :3].T
    rotvec = Rotation.from_matrix(correction).as_rotvec()
    rotvec *= min(1.0, 0.08 / max(np.linalg.norm(rotvec), 1e-12))
    return np.r_[position - flange[:3, 3], Rotation.from_rotvec(rotvec).as_euler('xyz'), np.clip(closure, 0., 1.)]


def prepare_open_gripper(env, mapper, mode=1):
    """Raise both arms to the same base-relative pose, then slew both hands."""
    env.set_claw_mode(False)
    initial = {s: env._dof_read(s, env.JNAMES).astype(float) for s in ('right', 'left')}
    lifted = env._fk_flange('right', initial['right'])
    lifted[2, 3] += 0.12
    for seed in (initial['right'], [0, 0.6, -1.4, 0, 0.8, 0], [0, 1.3, -1.8, 0, 0.5, 0]):
        target = env._solve_flange_ik(lifted, seed, max_nfev=180, rotation_weight=0.16)
        achieved = env._fk_flange('right', target)
        position_error = np.linalg.norm(achieved[:3, 3] - lifted[:3, 3])
        orientation_error = Rotation.from_matrix(achieved[:3, :3] @ lifted[:3, :3].T).magnitude()
        if position_error <= 0.008 and orientation_error <= 0.10:
            break
    else:
        raise RuntimeError('Could not obtain clearance for hand-mode conversion')
    for tick in range(1, 481):
        for side in initial:
            env._targets(side, q_arm=initial[side] + smooth_progress(tick / 480) * (target-initial[side]))
        env.sim.step(render=False)
    for side in initial:
        if hasattr(env, 'hold_until'):
            env.hold_until(side, target, tol=np.deg2rad(2), max_steps=720)
        actual = env._dof_read(side, env.JNAMES)
        if np.max(np.abs(actual-target)) > np.deg2rad(3):
            raise RuntimeError(side + ' arm did not reach the common startup pose: actual='+
                               str(actual.tolist())+' target='+str(target.tolist()))
    hands = {s: env.hand_positions(s).astype(float) for s in initial}
    opened = {s: np.array(list(mapper.neutral(mode, env.hand_limits[s]).values())) for s in initial}
    for tick in range(1, 961):
        for side in initial:
            hand = hands[side] + smooth_progress(tick / 960) * (opened[side]-hands[side])
            env.command_hand(dict(zip(JOINTS, hand)), side=side)
        env.sim.step(render=False)
    for _ in range(240):
        env.sim.step(render=False)
    for side in initial:
        if np.max(np.abs(env.hand_positions(side)-opened[side])) > np.deg2rad(3):
            raise RuntimeError(side + ' hand did not reach the selected neutral morphology')
    env._visionpro_hand_mode = mode


class TerminalKeys:
    """Single-key terminal input; restore terminal settings even on exceptions."""
    def __enter__(self):
        self.settings = None
        if os.name != 'nt' and sys.stdin.isatty():
            import termios
            import tty
            self.settings = termios.tcgetattr(sys.stdin.fileno())
            tty.setcbreak(sys.stdin.fileno())
        return self

    def __exit__(self, *exc):
        if self.settings is not None:
            import termios
            termios.tcsetattr(sys.stdin.fileno(), termios.TCSADRAIN, self.settings)

    def poll(self, timeout):
        if os.name == 'nt':
            import msvcrt
            until = time.monotonic() + timeout
            while not msvcrt.kbhit():
                remaining = until-time.monotonic()
                if remaining <= 0:
                    return ''
                time.sleep(min(remaining, .005))
            return msvcrt.getwch().lower()
        ready, _, _ = select.select([sys.stdin], [], [], timeout)
        if not ready:
            return ''
        data = os.read(sys.stdin.fileno(), 64)
        if b'\x03' in data:
            raise KeyboardInterrupt
        return data.decode(errors='ignore').lower() if data else 'q'


class PhysicsEpisodes:
    """Publish independent raw episodes; no image acquisition or renderer launch."""
    def __init__(self, env, bodies, paths, mapper, args):
        self.env, self.bodies, self.paths = env, bodies, paths
        self.mapper, self.args = mapper, args
        self.index = args.episode_index
        self.logger = None
        self.saved = []

    def start(self):
        if self.logger is not None:
            print('Already recording; S saves this episode.', flush=True)
            return
        raw = self.args.dataset / 'raw'
        raw.mkdir(parents=True, exist_ok=True)
        self.destination = raw / f'episode_{self.index:06d}'
        if self.destination.exists():
            raise FileExistsError(self.destination)
        self.staging = Path(tempfile.mkdtemp(prefix=f'.episode_{self.index:06d}_', dir=raw))
        if not self.env.stage.Flatten().Export(str(self.staging / 'scene.usdc')):
            raise RuntimeError('Could not save the high-detail replay scene')
        from isaac.replay_io import snapshot_camera_rig
        self.camera_identity = snapshot_camera_rig(self.staging, ROOT)
        config_dir = self.staging / 'control_config'
        config_dir.mkdir()
        for path, name, digest in (
                (self.mapper.calibration_path, 'hand_calibration.yaml', 'calibration_sha256'),
                (self.mapper.semantics_path, 'hand_semantics.yaml', 'semantics_sha256')):
            if hashlib.sha256(path.read_bytes()).hexdigest() != self.mapper.metadata[digest]:
                raise RuntimeError('Hand configuration changed after it was loaded: ' + str(path))
            shutil.copyfile(path, config_dir / name)
        self.logger = EpisodeCapture(self.env, self.bodies, self.paths, self.staging, self.args.seed, self.index)
        self.events = [dict(transition=0, mode=self.env._visionpro_hand_mode)]
        self.hold_steps = 0
        self.overruns = 0
        print(f'RECORDING episode_{self.index:06d}; S saves.', flush=True)

    def mode_changed(self, mode):
        if self.logger is not None:
            self.events.append(dict(transition=len(self.logger.actions), mode=mode))

    def save(self, termination):
        if self.logger is None:
            print('No active recording. R starts a new episode.', flush=True)
            return False
        logger = self.logger
        if not logger.actions:
            if termination == 'operator_save':
                print('No physics transitions yet; keep recording before S.', flush=True)
            else:
                print(f'Empty recording not published; startup files retained at {self.staging}', flush=True)
                self.logger = None
            return False
        hold = 0
        for observation in reversed(logger.observations):
            if not observation['inside_tray']:
                break
            hold += 1
        result = dict(
            termination=termination, task_success=hold >= 12,
            capture_source=getattr(self.args, 'capture_source', 'visionpro'),
            operated_arms=getattr(self.args, 'arms', 'right'),
            replay_camera_preset=self.camera_identity,
            expert_strategy='visionpro_biyi_hand_modes', hand_mode_events=self.events,
            hand_mapping=self.mapper.metadata, initial_hand_mode=self.events[0]['mode'],
            axis_yaw_deg=self.args.axis_yaw_deg, translation_gain=self.args.translation_gain,
            preview_pose=self.args.preview_pose, tracking_hold_steps=self.hold_steps,
            control_deadline_overruns=self.overruns,
            recording_wall_seconds=(logger.observations[-1]['wall_time_ns']-logger.observations[0]['wall_time_ns'])*1e-9,
            control_source_sha256={
                name: hashlib.sha256((ROOT / 'isaac' / name).read_bytes()).hexdigest()
                for name in ('record_visionpro.py', 'visionpro_preview.py', 'env.py', 'episode_capture.py', 'gripper.py',
                             'teleop_visionpro.py', 'avp_bridge.py', 'avp_client.py', 'piperx_ik.py', 'raw_writer.py')
                if (ROOT / 'isaac' / name).is_file()
            })
        logger.save(result)
        (self.staging / 'result.json').write_text(json.dumps(result, indent=2)+'\n')
        self.staging.rename(self.destination)
        print(f'PHYSICS_SAVED {self.destination} ({termination}). R starts the next episode.', flush=True)
        self.saved.append(self.destination)
        self.logger = None
        self.index += 1
        while (self.args.dataset / 'raw' / f'episode_{self.index:06d}').exists():
            self.index += 1
        return True


def run_session(env, bodies, streamer, preview, mapper, episodes, args, keys):
    basis = Rotation.from_euler('z', args.axis_yaw_deg, degrees=True).as_matrix()
    mode = args.hand_mode
    env._visionpro_hand_mode = mode
    env._visionpro_control_valid = False
    anchor = flange_anchor = None
    last_sequence = None
    tracked_ns = None
    period = 1/env.CTRL_HZ
    deadline = time.monotonic()
    targets = {s: mapper.neutral(mode, env.hand_limits[s]) for s in ('right', 'left')}
    commanded = {s: env.hand_positions(s).astype(float) for s in targets}
    tick = 0
    print('1 FREE | 2 HAND | 3 CLAW | 5 PINCH | C anchor | R record | S save | Q quit', flush=True)
    try:
        while True:
            command = keys.poll(max(0., deadline-time.monotonic()))
            deadline = time.monotonic()+period
            sample = latest_wrist(streamer)
            changed = False
            for key in command:
                if key in '1235':
                    if mode == int(key):
                        continue
                    mode = int(key)
                    env._visionpro_hand_mode = mode
                    targets = {s: mapper.neutral(mode, env.hand_limits[s]) for s in targets}
                    mapper.reset()
                    episodes.mode_changed(mode)
                    changed = True
                    print(f'HAND_MODE {mode} {BIYI_MODES[mode]}', flush=True)
                elif key in ('c', 'r'):
                    if sample is None:
                        print('Fresh right-hand tracking is required for C/R.', flush=True)
                        continue
                    if key == 'c' or anchor is None:
                        anchor = sample.wrist.copy()
                        flange_anchor = env._fk_flange('right', env._dof_read('right', env.JNAMES))
                        tracked_ns = sample.received_ns
                        env._visionpro_control_valid = True
                        print('Right wrist anchored to the current measured flange.', flush=True)
                    if key == 'r':
                        episodes.start()
                elif key == 's':
                    episodes.save('operator_save')
                elif key == 'q':
                    if episodes.logger is not None:
                        episodes.save('operator_quit')
                    return
            if not streamer.wait_for_sim_channel(timeout=0):
                if episodes.logger is not None:
                    episodes.save('preview_disconnected')
                return
            phase = 'unanchored'
            if sample is not None and (sample.sequence != last_sequence or changed):
                try:
                    targets['right'], closure = mapper.update(sample.hand, mode, env.hand_limits['right'])
                except ValueError as exc:
                    anchor = flange_anchor = None
                    env._visionpro_control_valid = False
                    last_sequence = sample.sequence
                    mapper.reset()
                    if episodes.logger is not None:
                        episodes.save('hand_tracking_invalid')
                    print(f'Hand features invalid; holding arm targets. C/R re-anchors: {exc}', flush=True)
                else:
                    last_sequence, tracked_ns = sample.sequence, sample.received_ns
                    env._grip = closure
                    if anchor is not None:
                        flange = env._fk_flange('right', env._dof_read('right', env.JNAMES))
                        action = wrist_action(sample.wrist, anchor, flange, flange_anchor, basis, args.translation_gain, closure)
                        env._apply_cartesian_delta(action, flange=flange)
                        phase = 'teleop'
            elif anchor is not None:
                phase = 'tracking_hold'
            if tracked_ns is not None and time.monotonic_ns()-tracked_ns >= TRACKING_TIMEOUT_NS:
                anchor = flange_anchor = None
                env._visionpro_control_valid = False
                tracked_ns = None
                mapper.reset()
                if episodes.logger is not None:
                    episodes.save('tracking_lost')
                print('Tracking lost; arm targets held. C/R re-anchors after recovery.', flush=True)
            for side in targets:
                values = slew_pose(commanded[side], targets[side], period)
                env.command_hand(values, side=side)
                commanded[side] = np.array(list(values.values()))
            if episodes.logger is not None:
                episodes.hold_steps += phase == 'tracking_hold'
                episodes.logger.tick(phase)
                observation = episodes.logger.observations[-1]
                positions, quaternions = observation['positions'], observation['quaternions']
                episodes.overruns += time.monotonic() > deadline
                if len(episodes.logger.actions) >= math.ceil(args.max_seconds*env.CTRL_HZ):
                    episodes.save('time_limit')
            else:
                for _ in range(env.PHYS_STEPS_PER_ACTION):
                    env.sim.step(render=False)
                positions, quaternions = (EpisodeCapture.arr(v) for v in bodies.get_world_poses())
            preview.place(positions, quaternions)
            streamer.update_sim()
            tick += 1
            if tick % int(env.CTRL_HZ) == 0:
                flange = env._fk_flange('right', env._dof_read('right', env.JNAMES))
                state = 'RECORDING' if episodes.logger is not None else 'READY'
                print(f'{state} mode={mode} flange={np.round(flange[:3, 3], 3)}', flush=True)
    except KeyboardInterrupt:
        if episodes.logger is not None:
            episodes.save('keyboard_interrupt')
    except Exception:
        if episodes.logger is not None:
            try:
                episodes.save('runtime_error')
            except Exception as save_error:
                print(f'Partial episode retained at {episodes.staging}: {save_error}', file=sys.stderr, flush=True)
        raise


def capture(args):
    # Validate hand dependencies/configuration before starting the simulator.
    mapper = BiyiHandMapper(args.avp_sg100_root, args.hand_calibration)
    from avp_stream import VisionProStreamer
    import isaac.env as env_module

    if args.scene_config is not None:
        env_module.CFG = json.loads(args.scene_config.read_text())
    env = env_module.PiperVLAEnv(render=False, physics_only=True)
    streamer = None
    exit_code = 1
    try:
        from isaacsim.core.experimental.prims import RigidPrim
        from pxr import UsdPhysics

        env.reset(randomize=args.randomize, seed=args.seed)
        prepare_open_gripper(env, mapper, args.hand_mode)
        paths = [str(p.GetPath()) for p in env.stage.Traverse() if p.HasAPI(UsdPhysics.RigidBodyAPI)]
        bodies = RigidPrim(paths)
        preview = VisionProPreview(env.stage, paths, args.preview_triangles)
        preview.place(*(EpisodeCapture.arr(value) for value in bodies.get_world_poses()))
        print(f'Preview triangles: {preview.source_triangles:,} -> {preview.preview_triangles:,}', flush=True)
        streamer = VisionProStreamer(ip=str(args.ip), ht_backend='grpc', record=False)
        streamer.configure_isaac(scene=None, stage=preview.stage, relative_to=list(args.preview_pose),
                                 env_indices=[0], streaming_hz=int(env.CTRL_HZ), force_reload=True)
        streamer.start_webrtc()
        if not streamer.wait_for_sim_channel():
            raise RuntimeError('Vision Pro did not open the pose preview channel')
        streamer.update_sim()
        episodes = PhysicsEpisodes(env, bodies, paths, mapper, args)
        with TerminalKeys() as keys:
            run_session(env, bodies, streamer, preview, mapper, episodes, args, keys)
        exit_code = 0
    finally:
        try:
            if streamer is not None:
                streamer.cleanup()
        finally:
            env.close(exit_code=exit_code)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--ip', type=IPv4Address, required=True, help='Vision Pro IP on the local network')
    parser.add_argument('--dataset', type=Path, default=ROOT / 'datasets/piper_sg100_visionpro')
    parser.add_argument('--episode-index', type=int, required=True, help='First episode; S saves and advances the index')
    parser.add_argument('--scene-config', type=Path)
    parser.add_argument('--seed', type=int, default=0)
    parser.add_argument('--randomize', action='store_true')
    parser.add_argument('--hand-mode', type=int, choices=tuple(BIYI_MODES), default=1)
    parser.add_argument('--avp-sg100-root', type=Path, help='AVP-SG100 Biyi source checkout (supplies hand code and YAML)')
    parser.add_argument('--hand-calibration', type=Path, help='Your Biyi schema-v3 hand calibration YAML')
    parser.add_argument('--translation-gain', type=float, default=1.0)
    parser.add_argument('--axis-yaw-deg', type=float, default=0.0)
    parser.add_argument('--preview-pose', nargs=4, type=float, default=list(DEFAULT_PLACEMENT),
                        metavar=('X', 'Y', 'Z', 'YAW_DEG'))
    parser.add_argument('--preview-triangles', type=int, default=300)
    parser.add_argument('--max-seconds', type=float, default=90., help='Maximum simulated seconds per episode, then save')
    args = parser.parse_args()
    if args.episode_index < 0 or args.seed < 0:
        parser.error('Episode index and seed must be nonnegative')
    if not math.isfinite(args.axis_yaw_deg) or not 0 < args.translation_gain <= 4 or not 0 < args.max_seconds <= 300:
        parser.error('Choose a finite basis yaw, gain in (0, 4] and duration in (0, 300] seconds')
    if not 20 <= args.preview_triangles <= 2000 or not all(map(math.isfinite, args.preview_pose)):
        parser.error('Choose a finite preview pose and a triangle budget in [20, 2000]')
    args.dataset = args.dataset.resolve()
    if (args.dataset / 'registry.json').exists():
        parser.error('Use a separate dataset directory for Vision Pro captures')
    destination = args.dataset / 'raw' / f'episode_{args.episode_index:06d}'
    if destination.exists():
        parser.error(f'Episode already exists: {destination}')
    capture(args)


if __name__ == '__main__':
    main()
