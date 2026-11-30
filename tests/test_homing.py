import unittest
from types import SimpleNamespace as NS
import numpy as np
from isaac.gripper import JOINTS
from isaac.teleop_visionpro import HandControl, ReturnHome, pause_and_home, capture_phase


class HomingTests(unittest.TestCase):
    def setup_robot(self, follow=True):
        arms = {s:np.zeros(6) for s in ('left','right')}
        hands = {s:np.zeros(11) for s in arms}
        commands, actions, saves = [], [], []
        def target(side,q_arm):
            commands.append((side,np.array(q_arm).copy()))
            if follow:arms[side]=np.array(q_arm).copy()
        def hand(values,side):
            if follow:hands[side]=np.array([values[j] for j in JOINTS])
        def fk(side,q):
            pose=np.eye(4);pose[:3,3]=q[:3];return pose
        env=NS(JNAMES=[f'joint{i}' for i in range(6)],jlim={f'joint{i}':(-2.,2.) for i in range(6)},
               _dof_read=lambda s,n:arms[s].copy(),hand_positions=lambda s:hands[s].copy(),
               hand_limits={s:dict.fromkeys(JOINTS,(-3.,3.)) for s in arms},
               _targets=target,command_hand=hand,_fk_flange=fk,
               _apply_cartesian_delta=lambda action,side:actions.append(action))
        env.carrot_resets=[]
        env.carrot_pose=lambda:(np.array([.2,.25,.75]),np.array([1.,0.,0.,0.]))
        env.reset_carrot=lambda position,orientation:env.carrot_resets.append((position.copy(),orientation.copy()))
        mapper=NS(mode=3,neutral_pending={'right'},neutral=lambda *a:dict.fromkeys(JOINTS,0.))
        episodes=NS(logger=object())
        def save(reason):
            saves.append((reason,arms['right'].copy()));episodes.logger=None
        episodes.save=save
        return env,mapper,episodes,arms,hands,commands,actions,saves

    def test_home_keeps_recording_and_stays_paused_until_reanchored(self):
        env,mapper,episodes,arms,hands,commands,actions,saves=self.setup_robot()
        home=ReturnHome(env,('right',))
        arms['right'][0]=1.2;hands['right'][:]=.8;arms['left'][:]=.3
        control=HandControl(('right',));control.active=True
        logger=episodes.logger
        pause_and_home(control,mapper,episodes,home)
        self.assertFalse(control.active)
        self.assertEqual(saves,[])
        self.assertIs(episodes.logger,logger)
        self.assertFalse(mapper.neutral_pending)
        self.assertFalse(env.carrot_resets)
        previous=arms['right'].copy()
        while home.active:
            home.update(1/24)
            self.assertLessEqual(np.max(np.abs(arms['right']-previous)),.6/24+1e-8)
            previous=arms['right'].copy()
        self.assertIs(episodes.logger,logger)
        self.assertEqual(saves,[])
        self.assertEqual(home.phase,'ready')
        self.assertTrue(home.carrot_reset)
        self.assertEqual(len(env.carrot_resets),1)
        np.testing.assert_array_equal(env.carrot_resets[0][0],[.2,.25,.75])
        np.testing.assert_array_equal(env.carrot_resets[0][1],[1.,0.,0.,0.])
        np.testing.assert_allclose(arms['right'],0.)
        np.testing.assert_allclose(arms['left'],.3)
        self.assertFalse(control.active)
        wrist=np.eye(4);wrist[0,3]=5.
        packet=(10,1,wrist,.07)
        self.assertEqual(control.update(env,{'right':packet},np.eye(3),1.,0.),{})
        # Enter uses the normal arm/reanchor path and anchors the CURRENT wrist.
        control.arm(env,{'right':packet},0.)
        moved=wrist.copy();moved[0,3]+=.001
        control.update(env,{'right':(11,1,moved,.07)},np.eye(3),1.,.1)
        self.assertAlmostEqual(actions[-1][0],.001)

    def test_blocked_return_holds_measured_positions_and_does_not_auto_resume(self):
        env,mapper,episodes,arms,_,commands,_,_=self.setup_robot(follow=False)
        home=ReturnHome(env,('right',));arms['right'][0]=.8
        control=HandControl(('right',));control.active=True
        pause_and_home(control,mapper,episodes,home)
        for _ in range(240):
            home.update(1/24)
        self.assertFalse(home.active)
        self.assertEqual(home.phase,'blocked')
        self.assertFalse(env.carrot_resets)
        self.assertFalse(control.active)
        np.testing.assert_array_equal(commands[-1][1],arms['right'])

    def test_repeated_l_during_return_does_not_restart_the_trajectory(self):
        env,mapper,episodes,arms,_,_,_,saves=self.setup_robot()
        home=ReturnHome(env,('right',));arms['right'][0]=1.
        control=HandControl(('right',))
        pause_and_home(control,mapper,episodes,home);home.update(.5)
        pause_and_home(control,mapper,episodes,home)
        self.assertEqual(home.elapsed,.5)
        self.assertEqual(len(saves),0)

    def test_capture_labels_home_reset_and_paused_wait(self):
        control=NS(active=False)
        home=NS(carrot_reset=False,phase='moving')
        self.assertEqual(capture_phase(home,True,{},control),'return_home')
        home.carrot_reset=True;home.phase='ready'
        self.assertEqual(capture_phase(home,True,{},control),'scene_reset')
        self.assertEqual(capture_phase(home,False,{},control),'paused')
        control.active=True
        self.assertEqual(capture_phase(home,False,{},control),'tracking_hold')
        self.assertEqual(capture_phase(home,False,{'right':True},control),'teleop')

    def test_s_can_save_while_home_is_active(self):
        env,mapper,episodes,arms,_,_,_,saves=self.setup_robot()
        home=ReturnHome(env,('right',));arms['right'][0]=1.
        pause_and_home(HandControl(('right',)),mapper,episodes,home)
        episodes.save('operator_save')
        self.assertIsNone(episodes.logger)
        self.assertTrue(home.active)
        self.assertEqual(saves[0][0],'operator_save')
        home.update(1/24)
        self.assertTrue(home.active)

    def test_carrot_reset_clears_linear_and_angular_velocity(self):
        from isaac.env import PiperVLAEnv
        env=object.__new__(PiperVLAEnv)
        saved={}
        body=NS(set_world_poses=lambda p,q:saved.update(position=p.copy(),orientation=q.copy()),
                set_velocities=lambda **values:saved.update(values))
        env._rb={'carrot':body};env._success_hold=12
        env.reset_carrot([.2,.25,.75],[2.,0.,0.,0.])
        np.testing.assert_array_equal(saved['position'],[[.2,.25,.75]])
        np.testing.assert_array_equal(saved['orientation'],[[1.,0.,0.,0.]])
        np.testing.assert_array_equal(saved['linear_velocities'],[[0.,0.,0.]])
        np.testing.assert_array_equal(saved['angular_velocities'],[[0.,0.,0.]])
        self.assertEqual(env._success_hold,0)
