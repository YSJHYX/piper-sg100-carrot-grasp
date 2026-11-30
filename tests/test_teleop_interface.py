import time
from types import SimpleNamespace as NS
import unittest
from unittest.mock import patch
import numpy as np
from isaac.teleop_visionpro import samples, drive, selected_sides, hold, HandControl
from isaac.avp_bridge import encode_tracking, remote_streamer_class
from isaac.env import PiperVLAEnv
from isaac.gripper import JOINTS, pose
from isaac.visionpro_preview import simplify_mesh
from isaac.record_visionpro import latest_wrist


class TeleopInterfaceTests(unittest.TestCase):
    def tracking(self):
        return NS(frame_sequence=5, received_monotonic_ns=time.monotonic_ns(),
                  left_hand_valid=True, right_hand_valid=True,
                  left=NS(wrist=np.eye(4),pinch_distance=.02),
                  right=NS(wrist=np.eye(4),pinch_distance=.07))

    def test_modes_and_atomic_tracking_snapshot(self):
        self.assertEqual(selected_sides('left'),('left',))
        self.assertEqual(selected_sides('right'),('right',))
        self.assertEqual(selected_sides('both'),('left','right'))
        packet=self.tracking(); calls=[]
        client=NS(get_latest=lambda:(calls.append(1) or packet))
        value=samples(client,selected_sides('both'))
        self.assertEqual(len(calls),1)
        self.assertEqual(value['left'][0],value['right'][0])
        packet.left_hand_valid=False
        self.assertIsNone(samples(client,('left','right')))
        self.assertIsNotNone(samples(client,('right',)))
        packet.received_monotonic_ns=0
        self.assertIsNone(samples(client,('right',)))

    def test_dual_hands_route_to_matching_arms_and_pinches(self):
        packet=self.tracking(); value=samples(NS(get_latest=lambda:packet),('left','right'))
        value['left'][2][0,3]=.01
        value['right'][2][1,3]=-.01
        commands={}
        env=NS(JNAMES=(),_dof_read=lambda *a:(),_fk_flange=lambda *a:np.eye(4),
               _apply_cartesian_delta=lambda action,side:commands.update({side:action}))
        anchor={s:dict(wrist=np.eye(4),flange=np.eye(4)) for s in value}
        drive(env,value,anchor,np.eye(3),1)
        np.testing.assert_allclose(commands['left'],[.01,0,0,0,0,0,1])
        np.testing.assert_allclose(commands['right'],[0,-.01,0,0,0,0,0])

    def test_hold_targets_actual_arm_and_finger_positions(self):
        calls=[]
        env=NS(JNAMES=(),_dof_read=lambda *a:np.arange(6),hand_positions=lambda s:np.arange(11),
               _targets=lambda side,q_arm:calls.append((side,q_arm)),
               command_hand=lambda hand,side:calls.append((side,list(hand.values()))))
        hold(env,('left',))
        self.assertEqual([c[0] for c in calls],['left','left'])
        np.testing.assert_array_equal(calls[1][1],np.arange(11))

    def test_left_gripper_mapping_and_limits_are_independent(self):
        class Art:
            def get_dof_position_targets(self):return NS(numpy=lambda:np.zeros((1,17)))
            def set_dof_position_targets(self,v):self.targets=v
        env=object.__new__(PiperVLAEnv)
        env._claw_mode=False;env._left_claw_mode=True
        env._art={s:Art() for s in ('left','right')}
        env._dof_idx={s:dict(zip(env.JNAMES+list(JOINTS),range(17))) for s in env._art}
        env._targets('left',grip=.5)
        np.testing.assert_allclose(env._art['left'].targets[0,6:],list(pose(.5).values()))
        self.assertFalse(hasattr(env._art['right'],'targets'))

    def test_bridge_serializes_both_hands_and_uses_prebuilt_scene(self):
        data=encode_tracking(self.tracking())
        self.assertEqual(data['left']['pinch_distance'],.02)
        class Base:
            def _validate_prebuilt_usdz(self,p):return p
            def set_origin(self,v):self.origin=v
            def _send_usdz_data(self,*args):self.sent=args;return True
        streamer=remote_streamer_class(Base)()
        streamer.configure_remote('scene.usdz',[0,.65,-1.15,0],24)
        self.assertEqual(streamer.origin,'sim')
        self.assertTrue(streamer._load_and_send_isaac_scene([1],50051))
        self.assertEqual(streamer.sent,('scene.usdz',[1],50051))

    def test_numpy_preview_without_optional_decimator(self):
        from trimesh import Trimesh
        from trimesh.creation import icosphere
        original=icosphere(subdivisions=3)
        with patch.object(Trimesh,'simplify_quadric_decimation',
                          side_effect=ModuleNotFoundError(name='fast_simplification')):
            preview=simplify_mesh(original,100)
        self.assertGreater(len(preview.faces),0)
        self.assertLessEqual(len(preview.faces),100)
        self.assertTrue(np.isfinite(preview.vertices).all())

    def control_env(self):
        commands=[];held=[]
        env=NS(JNAMES=(),_dof_read=lambda *a:np.zeros(6),
               _fk_flange=lambda *a:np.eye(4),hand_positions=lambda s:np.zeros(11),
               _targets=lambda side,q_arm:held.append(side),command_hand=lambda *a,**k:None,
               _apply_cartesian_delta=lambda action,side:commands.append((side,action)))
        return env,commands,held

    def packet(self,sequence,x=0.,pinch=.07):
        wrist=np.eye(4);wrist[0,3]=x
        return sequence,1,wrist,pinch

    def test_short_occlusion_holds_one_side_and_resumes_without_jump(self):
        env,commands,held=self.control_env();control=HandControl(('left','right'),2.)
        control.arm(env,dict(left=self.packet(1),right=self.packet(1)),0.)
        actions=control.update(env,dict(left=None,right=self.packet(2,.01)),np.eye(3),1.,.1)
        self.assertEqual(set(actions),{'right'});self.assertEqual(held,['left'])
        self.assertTrue(control.active)
        control.update(env,dict(left=self.packet(3,.3),right=self.packet(3,.02)),np.eye(3),1.,.2)
        self.assertEqual([s for s,a in commands],['right','right'])
        actions=control.update(env,dict(left=self.packet(4,.31),right=self.packet(4,.03)),np.eye(3),1.,.3)
        self.assertAlmostEqual(actions['left'][0],.01)

    def test_long_loss_requires_only_affected_hand_to_reanchor(self):
        env,commands,held=self.control_env();control=HandControl(('left','right'),2.)
        control.arm(env,dict(left=self.packet(1),right=self.packet(1)),0.)
        control.update(env,dict(left=None,right=self.packet(2)),np.eye(3),1.,.1)
        actions=control.update(env,dict(left=self.packet(3,.4),right=self.packet(3,.01)),np.eye(3),1.,2.2)
        self.assertEqual(set(actions),{'right'})
        self.assertTrue(control.state['left']['blocked'])
        self.assertFalse(control.state['right']['blocked'])
        self.assertTrue(control.active)

    def test_unseen_hand_does_not_block_initial_other_hand_control(self):
        env,commands,held=self.control_env();control=HandControl(('left','right'))
        self.assertTrue(control.arm(env,dict(left=None,right=self.packet(1)),0.))
        actions=control.update(env,dict(left=None,right=self.packet(2,.02)),np.eye(3),1.,.1)
        self.assertEqual(set(actions),{'right'})

    def test_closed_pinch_and_packet_jitter_are_not_tracking_loss(self):
        packet=self.tracking();packet.right.pinch_distance=0.
        packet.received_monotonic_ns=time.monotonic_ns()-400_000_000
        source=NS(get_latest=lambda:packet)
        self.assertIsNotNone(latest_wrist(source,'right',timeout_ns=750_000_000))
        self.assertIsNone(latest_wrist(source,'right',timeout_ns=250_000_000))
        packet.right_hand_valid=False
        self.assertIsNone(latest_wrist(source,'right',timeout_ns=750_000_000))


if __name__=='__main__':unittest.main()
