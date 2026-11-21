"""Interactive right PiperX IK + existing Linux natural Manus hand targets.

Started by teleop_launch.py. No scripted grasp, scalar closure, forced joint locks,
object attachment, zero-gravity override or state teleportation during control.
"""
import argparse
import importlib.util
import json
import os
from pathlib import Path
import signal
import sys
import time
import numpy as np
from scipy.spatial.transform import Rotation

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from isaac.teleop_control import ArmControl, HandAdmission, checked_pose, pose_matrix, check_hand_model


def load_commands(manus_root):
    folder = Path(manus_root)/'simulation/isaac/live'
    sys.path.insert(0, str(folder))
    # Import the existing receiver, including session/sequence/name/range checks.
    from commands import Commands
    return Commands


class Panel:
    def __init__(self, env, arm, hand):
        import omni.ui as ui
        self.ui, self.env, self.arm, self.hand = ui, env, arm, hand
        self.marker = env.UsdGeom.Xform.Define(env.stage, '/World/TeleopTarget').GetPrim()
        sphere = env.UsdGeom.Sphere.Define(env.stage, '/World/TeleopTarget/Marker')
        sphere.CreateRadiusAttr(.012)
        sphere.CreateDisplayColorAttr([env.Gf.Vec3f(.0, .8, .9)])
        self.marker_path = str(self.marker.GetPath())
        self.fields = [ui.SimpleFloatModel(0.) for _ in range(6)]
        for field in self.fields:
            field.add_value_changed_fn(lambda _: setattr(self.arm, 'preview', None))
        self.quit = False
        self.window = ui.Window('PiperX + Manus | Natural Hand', width=470, height=590)
        with self.window.frame:
            with ui.VStack(spacing=7):
                ui.Label('Natural SG100: Linux Manus mapping; all 11 joints unlocked', word_wrap=True)
                self.input_status = ui.Label('Glove: WAITING (hand control disabled)', word_wrap=True)
                with ui.HStack(height=28):
                    ui.Button('Enable hand', clicked_fn=self.enable_hand)
                    ui.Button('Hold hand + arm', clicked_fn=self.disable_hand)
                ui.Separator(height=8)
                ui.Label('Right flange target | world XYZ (m), XYZ Euler RPY (deg)', word_wrap=True)
                for i, name in enumerate(('X', 'Y', 'Z', 'Roll', 'Pitch', 'Yaw')):
                    with ui.HStack(height=24):
                        ui.Label(name, width=65)
                        ui.FloatDrag(model=self.fields[i], min=-2. if i < 3 else -360., max=2. if i < 3 else 360.,
                                     step=.002 if i < 3 else .5, format='%.4f' if i < 3 else '%.2f')
                with ui.HStack(height=28):
                    ui.Button('Current pose', clicked_fn=self.sync)
                    ui.Button('Fields -> marker', clicked_fn=lambda: self.guard(self.fields_to_marker))
                    ui.Button('Select marker', clicked_fn=self.select_marker)
                ui.Label('Drag the selected marker with the viewport transform tool. Preview does not move the arm.', word_wrap=True)
                with ui.HStack(height=30):
                    ui.Button('1. Preview IK', clicked_fn=lambda: self.guard(self.preview))
                    ui.Button('2. Move arm', clicked_fn=lambda: self.guard(self.move))
                ui.Button('STOP ARM / hold current position', height=32, clicked_fn=self.stop)
                self.arm_status = ui.Label(arm.message, word_wrap=True)
                self.actual = ui.Label('', word_wrap=True)
                self.tracking = ui.Label('', word_wrap=True)
                ui.Label('Physical contacts enabled. IK does not plan a collision-free path. Use small target changes near objects.', word_wrap=True)
                ui.Button('Close session', height=27, clicked_fn=self.close)
        self.sync()

    def measured(self):
        return self.env._dof_read('right', self.env.JNAMES)

    def marker_pose(self):
        return checked_pose(self.env._wpos_mat(self.marker))

    def set_marker(self, T):
        x = self.env.UsdGeom.Xformable(self.marker)
        x.MakeMatrixXform().Set(self.env.Gf.Matrix4d(T.T.tolist()))
        rpy = Rotation.from_matrix(T[:3, :3]).as_euler('xyz', degrees=True)
        for field, value in zip(self.fields, [*T[:3, 3], *rpy]):
            field.set_value(float(value))
        self.arm.preview = None

    def guard(self, action):
        try:
            action()
        except (ValueError, RuntimeError) as exc:
            self.arm.message = str(exc)
            print('TELEOP_REQUEST_REJECTED', exc, flush=True)

    def sync(self):
        self.set_marker(self.env._fk_flange('right', self.measured()))

    def fields_to_marker(self):
        self.set_marker(pose_matrix([v.as_float for v in self.fields[:3]], [v.as_float for v in self.fields[3:]]))

    def select_marker(self):
        self.env.ctx.get_selection().set_selected_prim_paths([self.marker_path], True)

    def preview(self):
        if self.arm.moving:
            raise ValueError('Stop the arm before previewing another target')
        self.arm.preview_pose(self.marker_pose(), self.measured())

    def move(self):
        self.arm.commit(self.marker_pose(), self.measured())

    def stop(self):
        self.env._targets('right', q_arm=self.arm.hold(self.measured(), 'HOLD: operator stop'))

    def enable_hand(self):
        self.hand.enabled = True

    def disable_hand(self):
        self.hand.enabled = False
        self.hand.status = 'DISABLED'
        self.env.command_hand(dict(zip(self.env_hand_names(), self.env.hand_positions())))
        self.stop()

    def env_hand_names(self):
        from isaac.env import HAND_JOINTS
        return HAND_JOINTS

    def close(self):
        self.quit = True

    def refresh(self, packet):
        incoming = packet['hands']['right']['status'] if packet else 'WAITING'
        if packet and (time.monotonic_ns()-packet['created_monotonic_ns'])/1e9 >= .5:
            incoming = 'STALE'
        self.input_status.text = f'Glove input: {incoming} | hand enabled={self.hand.enabled} | {self.hand.status}'
        self.arm_status.text = self.arm.message
        T = self.env._fk_flange('right', self.measured())
        self.actual.text = 'Actual flange XYZ: ' + ', '.join(f'{v:.4f}' for v in T[:3, 3]) + ' m'
        target = np.asarray(self.env._art['right'].get_dof_position_targets().numpy())[0]
        ids = [self.env._dof_idx['right'][n] for n in self.env_hand_names()]
        error = np.rad2deg(np.max(np.abs(target[ids]-self.env.hand_positions())))
        self.tracking.text = f'Hand max target / actual error: {error:.1f} deg | packet seq={packet["seq"] if packet else "none"}'


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--manus-root', type=Path, required=True)
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--command-port', type=int, default=5010)
    p.add_argument('--headless', action='store_true')
    p.add_argument('--seconds', type=float, default=0.)
    a = p.parse_args(argv)
    if not np.isfinite(a.seconds) or a.seconds < 0:
        p.error('seconds must be finite and nonnegative')
    os.environ['PIPER_GUI'] = '0' if a.headless else '1'
    check_hand_model(a.manus_root, ROOT/'assets/local/sg100/right')
    Commands = load_commands(a.manus_root)
    env = receiver = log = panel = None
    exit_code = 0
    try:
        from isaac.env import PiperVLAEnv, HAND_JOINTS
        env = PiperVLAEnv(render=False, hand_control='natural')
        # Kit may install its own signal handlers; restore ours after boot.
        def interrupted(*unused):
            raise KeyboardInterrupt
        signal.signal(signal.SIGINT, interrupted)
        signal.signal(signal.SIGTERM, interrupted)
        env.reset(randomize=False)
        env.set_claw_mode(False)  # restore finite source limits; never freezes joints
        q0 = env._dof_read('right', env.JNAMES)
        arm = ArmControl(lambda q: env._fk_flange('right', q), [env.jlim[n] for n in env.JNAMES], q0)
        hand = HandAdmission()
        env.command_hand(dict(zip(HAND_JOINTS, env.hand_positions())))
        receiver = Commands(a.command_port, 'right')
        if not a.headless:
            panel = Panel(env, arm, hand)
        a.output.mkdir(parents=True, exist_ok=True)
        log = (a.output/'teleop_numeric.jsonl').open('x')
        start = next_step = next_log = next_ui = time.monotonic()
        dt = 1/240
        steps = skipped = 0
        last_applied_seq = None
        print('TELEOP_READY: natural hand; no automated trajectory; waiting for explicit input', flush=True)
        while env.app.is_running() and not (panel and panel.quit):
            now = time.monotonic()
            if a.seconds and now-start >= a.seconds:
                break
            if not env.sim.is_playing():
                hand.enabled = False
                arm.hold(env._dof_read('right', env.JNAMES), 'HOLD: timeline paused')
                env._targets('right', q_arm=arm.target)
                env.command_hand(dict(zip(HAND_JOINTS, env.hand_positions())))
                env.app.update()
                next_step = time.monotonic()
                time.sleep(.01)
                continue
            if now < next_step:
                time.sleep(min(next_step-now, dt))
                continue
            if now-next_step > .1:
                skipped += int((now-next_step)/dt)
                next_step = now
            next_step += dt
            packet = receiver.poll()
            was_enabled = hand.enabled
            qhand = hand.command(packet, time.monotonic_ns())
            if was_enabled and not hand.enabled:
                arm.hold(env._dof_read('right', env.JNAMES), 'HOLD: glove unavailable; enable again')
                # Preserve the previous hand target on input loss, matching upstream.
            if qhand is not None:
                env.command_hand(dict(zip(HAND_JOINTS, qhand)))
                last_applied_seq = packet['seq']
            qarm = env._dof_read('right', env.JNAMES)
            env._targets('right', q_arm=arm.tick(dt, qarm))
            env.sim.step(render=False)
            steps += 1
            if panel and now >= next_ui:
                panel.refresh(packet)
                next_ui = now+.1
            if now >= next_log:
                actual = env._dof_read('right', env.JNAMES+HAND_JOINTS)
                indices = [env._dof_idx['right'][n] for n in env.JNAMES+HAND_JOINTS]
                targets = np.asarray(env._art['right'].get_dof_position_targets().numpy())[0][indices]
                row = dict(wall_s=now-start, simulation_s=steps*dt, hand_status=hand.status,
                           hand_enabled=hand.enabled, arm_status=arm.message,
                           packet_seq=packet['seq'] if packet else None,
                           last_applied_packet_seq=last_applied_seq,
                           manus_target_rad=packet['hands']['right']['positions_rad'] if packet else None,
                           packet_age_s=(time.monotonic_ns()-packet['created_monotonic_ns'])/1e9 if packet else None,
                           joint_names=env.JNAMES+HAND_JOINTS, target_rad=targets.tolist(), actual_rad=actual.tolist(),
                           bad_packets=receiver.bad, skipped_wall_slots=skipped)
                log.write(json.dumps(row, allow_nan=False)+'\n'); log.flush()
                next_log = now+.05
        (a.output/'complete.json').write_text(json.dumps(dict(mode='natural_teleop', physical_grasp_accepted=False,
            steps=steps, wall_s=time.monotonic()-start, numeric_log='teleop_numeric.jsonl')))
    except KeyboardInterrupt:
        pass
    except Exception:
        exit_code = 1
        raise
    finally:
        if receiver:
            receiver.close()
        if log:
            log.close()
        if panel:
            panel.window.destroy()
        if env:
            env.close(exit_code=exit_code)
    return exit_code


if __name__ == '__main__':
    raise SystemExit(main())
