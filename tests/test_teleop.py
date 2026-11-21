"""Natural-hand separation, IK admission, trajectory bounds and original worker reuse."""
from pathlib import Path
import json
import sys
import tempfile
from types import SimpleNamespace
import unittest
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from isaac.env import PiperVLAEnv, HAND_JOINTS
from isaac.teleop_control import ArmControl, HandAdmission, check_hand_model, pose_matrix


class Array:
    def __init__(self, value): self.value = np.asarray(value)
    def numpy(self): return self.value


class Art:
    def __init__(self): self.target = np.linspace(-.3, .3, 17, dtype=np.float32)[None]
    def get_dof_position_targets(self): return Array(self.target)
    def set_dof_position_targets(self, target): self.target = np.asarray(target)


class TeleopTests(unittest.TestCase):
    def env(self):
        env = object.__new__(PiperVLAEnv)
        env.hand_control = 'natural'; env._claw_mode = False
        env._art = {'right': Art()}
        env._dof_idx = {'right': dict(zip(env.JNAMES+HAND_JOINTS, range(17)))}
        env.hand_limits = {'right': dict.fromkeys(HAND_JOINTS, (-3., 3.2))}
        return env

    def test_arm_commands_preserve_all_eleven_natural_targets(self):
        env = self.env(); before = env._art['right'].target.copy()
        env._targets('right', q_arm=np.ones(6)*.2)
        np.testing.assert_array_equal(env._art['right'].target[0,6:], before[0,6:])

    def test_natural_hand_can_move_previously_frozen_joints_and_preserves_arm(self):
        env = self.env(); before = env._art['right'].target.copy()
        command = dict(zip(HAND_JOINTS, np.linspace(.1, 1.1, 11)))
        env.command_hand(command)
        np.testing.assert_allclose(env._art['right'].target[0,6:], list(command.values()))
        np.testing.assert_array_equal(env._art['right'].target[0,:6], before[0,:6])

    def test_natural_mode_rejects_all_legacy_gripper_entry_paths(self):
        env = self.env()
        with self.assertRaises(RuntimeError): env._targets('right', grip=.5)
        with self.assertRaises(RuntimeError): env.set_claw_mode(True)
        with self.assertRaises(RuntimeError): env.step(np.zeros(7))

    def packet(self, status='LIVE', stamp=1_000_000_000):
        return dict(created_monotonic_ns=stamp, hands={'right':dict(status=status, positions_rad=list(np.linspace(0,1,11)))})

    def test_hand_requires_explicit_enable_and_never_retargets_upstream_values(self):
        hand = HandAdmission(); packet = self.packet()
        self.assertIsNone(hand.command(packet, 1_100_000_000))
        hand.enabled = True
        np.testing.assert_array_equal(hand.command(packet, 1_100_000_000),packet['hands']['right']['positions_rad'])

    def test_input_loss_disarms_and_recovery_does_not_resume(self):
        for state in ('STALE', 'UNSYNCED', 'WAITING'):
            hand = HandAdmission(); hand.enabled = True
            self.assertIsNone(hand.command(self.packet(state),1_100_000_000))
            self.assertFalse(hand.enabled)
            self.assertIsNone(hand.command(self.packet(),1_100_000_000))
        hand = HandAdmission();hand.enabled = True
        self.assertIsNone(hand.command(self.packet(), 1_600_000_000))
        self.assertEqual(hand.status,'STALE')
        self.assertFalse(hand.enabled)

    def controller(self):
        # Test IK/control admission independently of robot meshes and dynamics.
        fk = lambda q: pose_matrix([q[0],q[1],1+q[2]],np.rad2deg(q[3:]))
        return ArmControl(fk,[[-2.,2.]]*6,np.zeros(6)), fk

    def test_startup_and_preview_do_not_start_motion(self):
        arm,fk=self.controller();target=fk(np.array([.1,.1,.1,0,0,0]))
        self.assertFalse(arm.moving)
        np.testing.assert_array_equal(arm.tick(.01,np.zeros(6)),np.zeros(6))
        arm.preview_pose(target,np.zeros(6))
        self.assertFalse(arm.moving)
        np.testing.assert_array_equal(arm.target,np.zeros(6))

    def test_changed_target_and_failed_ik_cannot_use_old_preview(self):
        arm,fk=self.controller();T=fk(np.array([.1,0,0,0,0,0]))
        arm.preview_pose(T,np.zeros(6));changed=T.copy();changed[0,3]+=.01
        with self.assertRaises(ValueError):arm.commit(changed,np.zeros(6))
        self.assertIsNone(arm.preview)
        arm.preview_pose(T,np.zeros(6));bad=T.copy();bad[2,3]=3
        with self.assertRaises(ValueError):arm.preview_pose(bad,np.zeros(6))
        with self.assertRaises(ValueError):arm.commit(T,np.zeros(6))

    def test_joint_trajectory_speed_and_limits(self):
        arm,fk=self.controller();T=fk(np.array([.2,.1,.05,0,0,0]))
        arm.preview_pose(T,np.zeros(6));arm.commit(T,np.zeros(6))
        q=np.zeros(6);dt=1/240
        for _ in range(600):
            next_q=arm.tick(dt,q)
            self.assertLessEqual(float(np.max(np.abs(next_q-q))/dt),.3501)
            self.assertTrue(np.all(next_q>=arm.limits[:,0]))
            self.assertTrue(np.all(next_q<=arm.limits[:,1]))
            q=next_q
        np.testing.assert_allclose(q,arm.goal,atol=1e-8)

    def test_tracking_failure_stops_instead_of_pushing_to_target(self):
        arm,fk=self.controller();T=fk(np.array([.8,0,0,0,0,0]))
        arm.preview_pose(T,np.zeros(6));arm.commit(T,np.zeros(6))
        for _ in range(1500):arm.tick(1/240,np.zeros(6))
        self.assertFalse(arm.moving)
        self.assertIn('tracking',arm.message)
        np.testing.assert_array_equal(arm.target,np.zeros(6))

    def test_real_piper_fk_can_reach_small_increment_and_stay_in_limits(self):
        sys.path.insert(0,str(ROOT/'scripts'))
        from geometry_dual import piperx_fk_poses
        from geometry import transform
        import xml.etree.ElementTree as ET
        directory=ROOT/'assets/local/piperx/src/piper_mjlab/assets/agilex_piper_x'
        tree=ET.parse(directory/'piper_x.urdf').getroot()
        names=[f'joint{i}' for i in range(1,7)]
        specs={j.get('name'):j.find('limit') for j in tree.findall('joint')}
        limits=[(float(specs[n].get('lower')),float(specs[n].get('upper'))) for n in names]
        cfg=json.loads((ROOT/'config/scene_dual.json').read_text())['arms']['right']
        def fk(q):
            js=dict(zip(names,q));js.update(gripper_joint1=0.,gripper_joint2=0.)
            return piperx_fk_poses(directory,js,transform(cfg['base_xyz_m'],cfg['base_rpy_rad']))['flange_link']
        arm=ArmControl(fk,limits,np.zeros(6));T=fk(np.zeros(6));T[2,3]+=.01
        result=arm.preview_pose(T,np.zeros(6))
        self.assertLess(result['position_error_m'],.003)
        self.assertLess(result['rotation_error_rad'],np.deg2rad(2))

    def test_existing_manus_model_frames_are_compatible(self):
        manus=Path.home()/'manus-sg100-teleop'
        if not manus.is_dir():self.skipTest('Existing Manus project required')
        self.assertEqual(set(check_hand_model(manus,ROOT/'assets/local/sg100/right')),set(HAND_JOINTS))

    def test_launcher_uses_original_worker_sender_and_new_scene_runtime(self):
        manus=Path.home()/'manus-sg100-teleop'
        if not manus.is_dir():self.skipTest('Existing Manus project required')
        from isaac.teleop_launch import prepare_plan
        from isaac.local import python_executable
        args=SimpleNamespace(manus_root=manus,pinch_mode='coordinated',angle_port=5005,skeleton_port=5006,
            command_port=5010,seconds=0.,sim_only=True,ik_python=None,sdk_root=None,right_id=None,headless=False)
        with tempfile.TemporaryDirectory() as folder:
            upstream,a,plan=prepare_plan(args,python_executable(),Path(folder))
            expected=upstream.commands(a,Path(folder))
            self.assertEqual(plan['worker'],expected['worker'])
            self.assertEqual(plan['sender'],expected['sender'])
            self.assertTrue(any(v.endswith('/isaac/teleop.py') for v in plan['simulation']))
            self.assertNotIn('--demo',plan['simulation'])
            self.assertFalse(any('record_attempt' in v for v in plan['simulation']))


if __name__=='__main__':unittest.main()
