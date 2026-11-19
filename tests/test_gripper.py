import sys
import unittest
from pathlib import Path
import numpy as np
from scipy.spatial.transform import Rotation

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from isaac.gripper import JOINTS, OPEN_DEG, REFERENCE_DEG, FROZEN, pose, axis_frame
from isaac.env import PiperVLAEnv

class Array:
    def __init__(self,x): self.x=np.array(x)
    def numpy(self): return self.x

class GripperTests(unittest.TestCase):
    def test_user_open_and_reference(self):
        np.testing.assert_allclose(np.degrees(list(pose(0).values())),OPEN_DEG)
        np.testing.assert_allclose(np.degrees(list(pose(.5).values())),REFERENCE_DEG)

    def test_frozen_joints_across_full_closure(self):
        for g in np.linspace(0,1,31):
            for joint,value in FROZEN.items(): self.assertAlmostEqual(pose(g)[joint],value)

    def test_closure_continues_past_fifty(self):
        self.assertGreater(pose(1)['index_j2'],pose(.5)['index_j2'])
        self.assertLess(pose(1)['index_j2'],2.18)

    def test_negative_axis_motion_matches_mjcf(self):
        # Previous Rz(pi) frame left +Z unchanged and rotated J1 the wrong way.
        for axis in ([0,0,-1],[0,0,1],[1,0,0]):
            M=axis_frame(axis)
            np.testing.assert_allclose(M@[0,0,1],axis,atol=1e-10)
            for angle in (.3,np.pi/2):
                usd=M@Rotation.from_rotvec([0,0,angle]).as_matrix()@M.T
                xml=Rotation.from_rotvec(np.array(axis)*angle).as_matrix()
                np.testing.assert_allclose(usd,xml,atol=1e-10)

    def test_nan_command_rejected(self):
        with self.assertRaises(ValueError): pose(float('nan'))

    def test_arm_step_preserves_claw_mapping(self):
        class Art:
            def get_dof_position_targets(self): return Array([np.zeros(17)])
            def set_dof_position_targets(self,x): self.target=x
        env=object.__new__(PiperVLAEnv)
        env._claw_mode=True; env._art={'right':Art()}
        env._dof_idx={'right':dict(zip(env.JNAMES+list(JOINTS),range(17)))}
        env._targets('right',q_arm=np.ones(6),grip=0)
        np.testing.assert_allclose(env._art['right'].target[0,6:],list(pose(0).values()))

    def test_success_uses_actual_tray_and_rejects_below_floor(self):
        class RB:
            xyz=[.5,.6,.77]
            def get_world_poses(self): return Array([self.xyz]), Array([[1,0,0,0]])
        class Mesh: vertices=np.array([[-.01,-.03,-.01],[.01,.03,.01]])
        env=object.__new__(PiperVLAEnv)
        rb=RB(); env._rb={'carrot':rb}; env._carrot_mesh_local=Mesh()
        env.Rotation=Rotation; env.tray_prim=None; env.tray_size=[.26,.3,.09]
        T=np.eye(4);T[:3,3]=[.5,.6,.77]
        env._wpos_mat=lambda _:T
        self.assertTrue(env.success())
        rb.xyz=[.5,.6,.4]; self.assertFalse(env.success())
        rb.xyz=[.8,.6,.77]; self.assertFalse(env.success())

    def test_physical_freeze_and_restore_limits(self):
        class Art:
            def set_dof_limits(self,**kwargs): self.limits=kwargs
        env=object.__new__(PiperVLAEnv)
        env._art={'right':Art()}
        env._dof_idx={'right':dict(zip(JOINTS,range(11)))}
        env._dof_read=lambda side,names:np.array([FROZEN[n] for n in names])
        env.hand_limits={'right':{n:(-3.,3.2) for n in JOINTS}}
        env.set_claw_mode(True)
        np.testing.assert_allclose(env._art['right'].limits['lower'],env._art['right'].limits['upper'])
        self.assertTrue(env._claw_mode)
        env.set_claw_mode(False)
        self.assertFalse(env._claw_mode)
        self.assertNotEqual(env._art['right'].limits['lower'],env._art['right'].limits['upper'])

    def test_failed_conversion_does_not_lock_wrong_pose(self):
        env=object.__new__(PiperVLAEnv)
        env._art={'right':object()}
        env._dof_idx={'right':dict(zip(JOINTS,range(11)))}
        env._dof_read=lambda side,names:np.zeros(len(names))
        with self.assertRaises(RuntimeError):env.set_claw_mode(True)

if __name__=='__main__': unittest.main()
