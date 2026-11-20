import sys
from pathlib import Path
import unittest
import numpy as np
from scipy.spatial.transform import Rotation
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from isaac.secure_grip import relative_grip_transform,grip_error


class SecureGripTests(unittest.TestCase):
    def test_common_rigid_motion_is_not_slip_or_roll(self):
        ref=np.eye(4);ref[:3,3]=[.03,.04,-.05];ref[:3,:3]=Rotation.from_euler('x',.2).as_matrix()
        for yaw in [0,.7,-1.2]:
            F=np.eye(4);F[:3,:3]=Rotation.from_euler('z',yaw).as_matrix();F[:3,3]=[.2,-.1,.9];C=F@ref
            def q(T):return Rotation.from_matrix(T[:3,:3]).as_quat()[[3,0,1,2]]
            cur=relative_grip_transform(C[:3,3],q(C),F[:3,3],q(F))
            slip,roll=grip_error(cur,ref);self.assertLess(slip,1e-12);self.assertLess(roll,1e-12)

    def test_spin_without_translation_is_detected(self):
        ref=np.eye(4);cur=ref.copy();cur[:3,:3]=Rotation.from_euler('y',8,degrees=True).as_matrix()
        slip,roll=grip_error(cur,ref);self.assertEqual(slip,0);self.assertAlmostEqual(np.rad2deg(roll),8)

    def test_translation_is_measured_in_metres(self):
        ref=np.eye(4);cur=ref.copy();cur[:3,3]=[.003,.004,0]
        slip,roll=grip_error(cur,ref);self.assertAlmostEqual(slip,.005);self.assertAlmostEqual(roll,0)


if __name__=='__main__':unittest.main()
