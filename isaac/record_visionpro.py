"""Record one Vision Pro demonstration in the PiperX + SG100 simulator."""

import argparse
import hashlib
from ipaddress import IPv4Address
import json
import math
from pathlib import Path
import select
import subprocess
import sys
import tempfile
import time

import numpy as np
from scipy.spatial.transform import Rotation

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from isaac.episode_capture import EpisodeCapture
from isaac.gripper import JOINTS, pose
from isaac.secure_grip import smooth_progress
from isaac.visionpro_preview import VisionProPreview

TRACKING_TIMEOUT_NS = 250_000_000
PINCH_CLOSED_M = 0.020
PINCH_OPEN_M = 0.070


def latest_wrist(streamer):
    tracking = streamer.get_latest()
    if tracking is None or not tracking.right_hand_valid or tracking.right is None:
        return None
    received_ns = tracking.received_monotonic_ns
    if received_ns is None or not 0 <= time.monotonic_ns() - received_ns < TRACKING_TIMEOUT_NS:
        return None
    hand = tracking.right
    wrist = np.asarray(hand.wrist, dtype=float)
    pinch = float(hand.pinch_distance)
    if (wrist.shape != (4, 4) or not np.isfinite(wrist).all()
            or not np.allclose(wrist[3], [0, 0, 0, 1], atol=1e-5)
            or not np.isfinite(pinch) or not 0 < pinch < 0.3):
        return None
    rotation = wrist[:3, :3]
    if not np.allclose(rotation.T @ rotation, np.eye(3), atol=1e-3) or np.linalg.det(rotation) <= 0:
        return None
    return tracking.frame_sequence, received_ns, wrist, pinch


def wrist_action(wrist, wrist_anchor, flange, flange_anchor, basis, gain, pinch):
    position = flange_anchor[:3, 3] + gain * (basis @ (wrist[:3, 3] - wrist_anchor[:3, 3]))
    relative_rotation = basis @ wrist[:3, :3] @ wrist_anchor[:3, :3].T @ basis.T
    correction = relative_rotation @ flange_anchor[:3, :3] @ flange[:3, :3].T
    # Bound the rotation before converting to the environment's Euler-delta convention.
    rotvec = Rotation.from_matrix(correction).as_rotvec()
    rotvec *= min(1.0, 0.08 / max(np.linalg.norm(rotvec), 1e-12))
    closure = np.clip((PINCH_OPEN_M - pinch) / (PINCH_OPEN_M - PINCH_CLOSED_M), 0.0, 1.0)
    return np.r_[position - flange[:3, 3], Rotation.from_rotvec(rotvec).as_euler('xyz'), closure]


def prepare_open_gripper(env):
    joints = env._dof_read('right', env.JNAMES).astype(float)
    lifted = env._fk_flange('right', joints)
    lifted[2, 3] += 0.12
    for seed in (joints, [0, 0.6, -1.4, 0, 0.8, 0], [0, 1.3, -1.8, 0, 0.5, 0]):
        target = env._solve_flange_ik(lifted, seed, max_nfev=180, rotation_weight=0.16)
        achieved = env._fk_flange('right', target)
        position_error = np.linalg.norm(achieved[:3, 3] - lifted[:3, 3])
        orientation_error = Rotation.from_matrix(achieved[:3, :3] @ lifted[:3, :3].T).magnitude()
        if position_error <= 0.008 and orientation_error <= 0.10:
            break
    else:
        raise RuntimeError('Could not obtain clearance for gripper conversion')
    for tick in range(1, 481):
        env._targets('right', q_arm=joints + smooth_progress(tick / 480) * (target - joints))
        env.sim.step(render=False)
    actual = env._fk_flange('right', env._dof_read('right', env.JNAMES))
    if actual[2, 3] < lifted[2, 3] - 0.02:
        raise RuntimeError('Insufficient gripper clearance after the initial lift')
    initial = env.hand_positions()
    open_pose = pose(0)
    opened = np.array([open_pose[joint] for joint in JOINTS])
    for tick in range(1, 961):
        hand = initial + smooth_progress(tick / 960) * (opened - initial)
        env.command_hand(dict(zip(JOINTS, hand)))
        env.sim.step(render=False)
    for _ in range(240):
        env.sim.step(render=False)
    env.set_claw_mode(True)


def operator_stopped(wait_seconds):
    ready, _, _ = select.select([sys.stdin], [], [], wait_seconds)
    if not ready:
        return False
    sys.stdin.readline()
    return True


def record(env, logger, streamer, preview, anchor, args, stop=operator_stopped):
    basis = Rotation.from_euler('z', args.axis_yaw_deg, degrees=True).as_matrix()
    flange_anchor = env._fk_flange('right', env._dof_read('right', env.JNAMES))
    last_sequence, tracked_ns, wrist_anchor, _ = anchor
    # Allow the anchored frame to remain valid for a brief gap before the first update.
    period = 1 / env.CTRL_HZ
    deadline = time.monotonic()
    hold = 0
    tracking_hold_steps = 0
    overruns = 0
    termination = 'time_limit'
    for tick in range(math.ceil(args.max_seconds * env.CTRL_HZ)):
        if stop(max(0.0, deadline - time.monotonic())):
            termination = 'operator_stop'
            break
        if not streamer.wait_for_sim_channel(timeout=0):
            termination = 'preview_disconnected'
            break
        deadline = time.monotonic() + period
        sample = latest_wrist(streamer)
        if sample is not None and sample[0] != last_sequence:
            last_sequence, tracked_ns, wrist, pinch = sample
            flange = env._fk_flange('right', env._dof_read('right', env.JNAMES))
            action = wrist_action(wrist, wrist_anchor, flange, flange_anchor, basis, args.translation_gain, pinch)
            env._apply_cartesian_delta(action, flange=flange)
            phase = 'teleop'
        else:
            if time.monotonic_ns() - tracked_ns >= TRACKING_TIMEOUT_NS:
                termination = 'tracking_lost'
                break
            phase = 'tracking_hold'
            tracking_hold_steps += 1
        logger.tick(phase)
        observation = logger.observations[-1]
        preview.place(observation['positions'], observation['quaternions'])
        streamer.update_sim()
        overruns += time.monotonic() > deadline
        inside = observation['inside_tray']
        hold = hold + 1 if inside else 0
        if (tick + 1) % int(env.CTRL_HZ) == 0:
            flange = env._fk_flange('right', env._dof_read('right', env.JNAMES))
            print(f'{(tick + 1) * period:.1f}s  flange={np.round(flange[:3, 3], 3)}  in_tray={inside}', flush=True)
    return dict(termination=termination, task_success=hold >= 12, tracking_hold_steps=tracking_hold_steps,
                control_deadline_overruns=overruns)


def capture(args, destination):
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
        prepare_open_gripper(env)
        paths = [str(prim.GetPath()) for prim in env.stage.Traverse() if prim.HasAPI(UsdPhysics.RigidBodyAPI)]
        bodies = RigidPrim(paths)
        preview = VisionProPreview(env.stage, paths, args.preview_triangles)
        preview.place(*(EpisodeCapture.arr(value) for value in bodies.get_world_poses()))
        print(f'Preview triangles: {preview.source_triangles:,} → {preview.preview_triangles:,}', flush=True)
        streamer = VisionProStreamer(ip=str(args.ip), ht_backend='grpc', record=False)
        streamer.configure_isaac(scene=None, stage=preview.stage, relative_to=list(args.preview_pose),
                                 env_indices=[0], streaming_hz=int(env.CTRL_HZ), force_reload=True)
        streamer.start_webrtc()
        if not streamer.wait_for_sim_channel():
            raise RuntimeError('Vision Pro did not open the pose preview channel')
        streamer.update_sim()
        print(f'Carrot xyz={np.round(env.carrot_pos(), 3)} m. Keep your right hand open in its neutral pose.')
        with tempfile.TemporaryDirectory(prefix=f'.{destination.name}_', dir=destination.parent) as directory:
            staging = Path(directory)
            if not env.stage.Flatten().Export(str(staging / 'scene.usdc')):
                raise RuntimeError('Could not save the replay scene')
            while True:
                input('Confirm the preview is visible, then press Enter to anchor and start recording. ')
                anchor = latest_wrist(streamer)
                if anchor is not None:
                    break
                print('Right-hand tracking is unavailable. Bring your hand into view and try again.', flush=True)
            logger = EpisodeCapture(env, bodies, paths, staging, args.seed, args.episode_index)
            print('Recording physics. Press Enter to stop and save.', flush=True)
            result = record(env, logger, streamer, preview, anchor, args)
            if not logger.actions:
                raise RuntimeError('No control transitions were recorded')
            result.update(capture_source='visionpro', axis_yaw_deg=args.axis_yaw_deg,
                          translation_gain=args.translation_gain, pinch_closed_m=PINCH_CLOSED_M,
                          pinch_open_m=PINCH_OPEN_M, expert_strategy='visionpro_teleop',
                          preview_pose=args.preview_pose, source_triangles=preview.source_triangles,
                          preview_triangles=preview.preview_triangles,
                          recording_wall_seconds=(logger.observations[-1]['wall_time_ns']
                                                  - logger.observations[0]['wall_time_ns']) * 1e-9,
                          control_source_sha256={
                              name: hashlib.sha256((ROOT / 'isaac' / name).read_bytes()).hexdigest()
                              for name in ('record_visionpro.py', 'visionpro_preview.py', 'env.py',
                                           'episode_capture.py', 'gripper.py')
                          })
            logger.save(result)
            (staging / 'result.json').write_text(json.dumps(result, indent=2) + '\n')
            staging.rename(destination)
        print(f'PHYSICS_SAVED {destination} ({result["termination"]})', flush=True)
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
    parser.add_argument('--episode-index', type=int, required=True)
    parser.add_argument('--scene-config', type=Path)
    parser.add_argument('--seed', type=int, default=0)
    parser.add_argument('--randomize', action='store_true')
    parser.add_argument('--translation-gain', type=float, default=1.0)
    parser.add_argument('--axis-yaw-deg', type=float, default=0.0)
    parser.add_argument('--preview-pose', nargs=4, type=float, default=[0.0, 0.65, -1.15, 0.0],
                        metavar=('X', 'Y', 'Z', 'YAW_DEG'), help='Placement in the headset tracking space')
    parser.add_argument('--preview-triangles', type=int, default=300, help='Max triangles per source mesh in the live preview')
    parser.add_argument('--max-seconds', type=float, default=90.0)
    parser.add_argument('--render-output', type=Path, help='Start offline RGB replay after the capture process exits')
    parser.add_argument('--capture-worker', action='store_true', help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.episode_index < 0 or args.seed < 0:
        parser.error('Episode index and seed must be nonnegative')
    if (not math.isfinite(args.axis_yaw_deg) or not 0 < args.translation_gain <= 4
            or not 0 < args.max_seconds <= 300):
        parser.error('Choose a finite basis yaw, gain in (0, 4] and duration in (0, 300] seconds')
    if not 20 <= args.preview_triangles <= 2000 or not all(map(math.isfinite, args.preview_pose)):
        parser.error('Choose a finite preview pose and a triangle budget in [20, 2000]')
    args.dataset = args.dataset.resolve()
    if (args.dataset / 'registry.json').exists():
        parser.error('Use a separate dataset directory for Vision Pro captures')
    destination = args.dataset / 'raw' / f'episode_{args.episode_index:06d}'
    if destination.exists():
        parser.error(f'Episode already exists: {destination}')
    destination.parent.mkdir(parents=True, exist_ok=True)
    if args.render_output is None or args.capture_worker:
        capture(args, destination)
        return
    subprocess.run([sys.executable, '-u', str(Path(__file__).resolve()), *sys.argv[1:], '--capture-worker'], check=True)
    if not (destination / 'manifest.json').is_file():
        raise RuntimeError('Capture exited before publishing an episode')
    subprocess.run([sys.executable, '-u', str(ROOT / 'isaac/render_offline20.py'),
                    '--visionpro', '--input', str(args.dataset), '--output', str(args.render_output),
                    '--start', str(args.episode_index), '--stop', str(args.episode_index + 1),
                    '--workers', '1', '--resume'], check=True)


if __name__ == '__main__':
    main()
