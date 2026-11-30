import unittest
import xml.etree.ElementTree as ET
import numpy as np
from isaac.env import PiperVLAEnv,URDF_DIR,CFG
from isaac.piperx_ik import BACKEND
from isaac.piperx_ik import solve_flange


@unittest.skipUnless((URDF_DIR/'piper_x.urdf').exists(),'Pinned PiperX URDF required')
class PiperXIKTests(unittest.TestCase):
    def test_live_joint_steps_are_bounded_for_a_far_target(self):
        def fk(q):
            from scipy.spatial.transform import Rotation
            transform = np.eye(4)
            transform[:3,3] = q[:3]
            transform[:3,:3] = Rotation.from_rotvec(q[3:]).as_matrix()
            return transform
        target = fk(np.array([1.,1.,1.,.5,.5,.5]))
        q = np.zeros(6)
        for _ in range(15):
            diagnostics = {}
            solved = solve_flange(fk, target, q, [(-2.,2.)]*6,
                                  max_joint_step=.04, diagnostics=diagnostics)
            self.assertLessEqual(np.max(np.abs(solved-q)), .04000001)
            self.assertTrue(diagnostics['accepted'])
            self.assertLessEqual(np.linalg.norm(fk(solved)[:3,3]-target[:3,3]),
                                 np.linalg.norm(fk(q)[:3,3]-target[:3,3]))
            q = solved

    def test_invalid_pose_and_nonfinite_limits_are_rejected(self):
        with self.assertRaises(ValueError):
            solve_flange(lambda q: np.eye(4), np.eye(4), np.zeros(6), [(0.,np.inf)]*6)
        target = np.eye(4);target[0,0] = -1
        with self.assertRaises(ValueError):
            solve_flange(lambda q: np.eye(4), target, np.zeros(6), [(-1.,1.)]*6)

    def test_left_and_right_recover_reachable_piperx_flange_targets(self):
        env=object.__new__(PiperVLAEnv)
        root=ET.parse(URDF_DIR/'piper_x.urdf').getroot()
        self.assertEqual(root.get('name'),'piper_x');self.assertEqual(BACKEND,'piperx_urdf')
        env.jlim={j.get('name'):(float(j.find('limit').get('lower')),float(j.find('limit').get('upper')))
                  for j in root.findall('joint') if j.get('name') in env.JNAMES}
        env._arms={s:dict(base=CFG['arms'][s]['base_xyz_m'],rpy=CFG['arms'][s]['base_rpy_rad'])
                   for s in ('left','right')}
        q=np.array([.2,.7,-1.1,.2,.4,-.3])
        for side in ('left','right'):
            with self.subTest(side=side):
                target=env._fk_flange(side,q)
                solved=env._solve_flange_ik(target,q+.02,side=side,max_nfev=200)
                actual=env._fk_flange(side,solved)
                np.testing.assert_allclose(actual,target,atol=2e-6)
                self.assertTrue(all(env.jlim[j][0]<=v<=env.jlim[j][1] for j,v in zip(env.JNAMES,solved)))
