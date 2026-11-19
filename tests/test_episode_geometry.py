import sys,unittest
from pathlib import Path
import numpy as np
from scipy.spatial.transform import Rotation
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from isaac.task_geometry import sample_layout,horizontal_carrot_rotation,tray_containment
from isaac.episode_capture import closure_from_hand
from isaac.gripper import pose

class EpisodeGeometryTests(unittest.TestCase):
    def test_seeded_position_only_randomization(self):
        cfg={'carrot':{'center_xy_m':[.18,.25],'position_jitter_m':.015},'box':{'center_xy_m':[-.1,.25]}}
        self.assertEqual(sample_layout(cfg,True,5),sample_layout(cfg,True,5))
        xy=[]
        for seed in range(10):
            row=sample_layout(cfg,True,seed);xy.append(row['carrot_xy_m'])
            self.assertEqual(row['tray_xy_m'],[-.1,.25]);self.assertEqual(row['carrot_axis_world'],[1,0,0])
            self.assertTrue((np.abs(np.array(row['carrot_xy_m'])-[.18,.25])<=.015).all())
        self.assertGreater(np.ptp(xy,axis=0).min(),0)

    def test_principal_axis_is_horizontal_world_x(self):
        v=np.array([[0,-2,0],[0,2,0],[.01,-1,.01],[-.01,1,-.01]])
        R,axis=horizontal_carrot_rotation(v)
        np.testing.assert_allclose(R@axis,[1,0,0],atol=1e-10)

    def test_bounded_yaw_and_explicit_pose(self):
        cfg={'carrot':{'center_xy_m':[.18,.25],'position_jitter_m':[.025,.025],'yaw_range_deg':[-45,45],'centre_bounds_xy_m':[[.155,.205],[.225,.275]]},'box':{'center_xy_m':[-.1,.25]}}
        v=np.array([[0,-2,0],[0,2,0],[.01,-1,.01],[-.01,1,-.01]])
        for yaw in [-45,-18,0,18,45]:
            row=sample_layout(cfg,True,7,{'carrot_xy_m':[.18,.25],'carrot_yaw_deg':yaw})
            R,axis=horizontal_carrot_rotation(v,yaw)
            np.testing.assert_allclose(R@axis,row['carrot_axis_world'],atol=1e-10)
            self.assertEqual(row['carrot_yaw_deg'],yaw)
        with self.assertRaises(ValueError):sample_layout(cfg,True,7,{'carrot_xy_m':[.18,.25],'carrot_yaw_deg':46})
        with self.assertRaises(ValueError):sample_layout(cfg,True,7,{'carrot_xy_m':[-.18,.25],'carrot_yaw_deg':0})
        for seed in range(100):
            row=sample_layout(cfg,True,seed)
            self.assertLessEqual(abs(row['carrot_yaw_deg']),45)
            self.assertTrue((np.abs(np.array(row['carrot_xy_m'])-[.18,.25])<=[.025,.025]).all())

    def test_rotated_empty_bbox_corners_do_not_reject_real_object(self):
        # Correlated y/z vertices lie flat after rotation; empty AABB corners extend below floor.
        v=np.array([[-.08,-.02,-.02],[.08,.02,.02]])
        T=np.eye(4);T[:3,3]=[0,0,.77]
        R=Rotation.from_euler('x',-np.pi/4).as_matrix()
        inside,_=tray_containment(v,[0,0,.74],R,T,[.26,.3,.09])
        self.assertTrue(inside)
        outside,_=tray_containment(v,[.3,0,.74],R,T,[.26,.3,.09])
        self.assertFalse(outside)

    def test_feedback_matches_undisturbed_closure_manifold(self):
        for g in np.linspace(0,1,21):
            self.assertAlmostEqual(closure_from_hand(np.array(list(pose(g).values()))),g)

if __name__=='__main__':unittest.main()
