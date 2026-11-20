import sys
from pathlib import Path
import unittest
import numpy as np
from scipy.spatial.transform import Rotation
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from isaac.secure_place import smooth_progress,local_object_offset,safe_lowering,select_grasp_frame


class SecurePlaceTests(unittest.TestCase):
    def test_quintic_is_monotonic_and_has_stationary_endpoints(self):
        x=np.linspace(0,1,1001);y=smooth_progress(x)
        self.assertEqual(y[0],0);self.assertEqual(y[-1],1)
        self.assertTrue(np.all(np.diff(y)>=0));self.assertLess(y[1],1e-7);self.assertLess(1-y[-2],1e-7)

    def test_relative_grip_does_not_report_rigid_wrist_rotation_as_slip(self):
        point=np.array([.02,.1,-.03]);pos=np.array([.2,.25,.9])
        for yaw in (0,.7,-.7):
            r=Rotation.from_euler('z',yaw);q=r.as_quat();value=local_object_offset(pos+r.apply(point),pos,q[[3,0,1,2]])
            np.testing.assert_allclose(value,point,atol=1e-12)

    def test_release_lowers_to_requested_floor_gap(self):
        carrot=np.array([[0,0,.06],[.05,0,.09]])
        hand={'finger':np.array([[0,0,.07],[.03,.03,.11]])}
        delta,result=safe_lowering(carrot,hand,np.eye(4),[.26,.30,.09])
        self.assertLess(delta[2],0);self.assertAlmostEqual(result['planned_object_floor_gap_m'],.006)

    def test_rim_blocks_unsafe_lowering(self):
        carrot=np.array([[0,0,.06],[.05,0,.09]])
        hand={'palm':np.array([[-.13,0,.08],[-.12,.04,.12]])}
        delta,result=safe_lowering(carrot,hand,np.eye(4),[.26,.30,.09])
        self.assertGreater(result['planned_object_floor_gap_m'],.006)
        self.assertTrue(any(c['obstacle']=='rim' for c in result['limiting_contacts']))

    def test_grasp_frame_keeps_nominal_when_reachable(self):
        r,offset,rejected=select_grasp_frame(0,np.eye(3),np.zeros(3),[.255,.25,.74],lambda p,r,s:np.zeros(6))
        self.assertEqual(offset,0);self.assertEqual(rejected,[]);np.testing.assert_allclose(r,np.eye(3))

    def test_grasp_frame_changes_wrist_without_changing_object_position(self):
        object_position=np.array([.355,.15,.74]);before=object_position.copy()
        def solve(p,r,s):
            yaw=np.rad2deg(np.arctan2(r[1,0],r[0,0]))
            if yaw>35.1:raise RuntimeError('joint limit')
            return np.zeros(6)
        r,offset,rejected=select_grasp_frame(np.pi/4,np.eye(3),np.zeros(3),object_position,solve)
        self.assertEqual(offset,-10);self.assertGreater(len(rejected),0);np.testing.assert_array_equal(object_position,before)


if __name__=='__main__':unittest.main()
