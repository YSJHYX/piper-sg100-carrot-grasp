"""Tensor precision at a joint boundary must not crash an FK observation."""
import sys
from pathlib import Path
import unittest
import xml.etree.ElementTree as ET
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from isaac.env import PiperVLAEnv,URDF_DIR,CFG


@unittest.skipUnless((URDF_DIR/'piper_x.urdf').exists(),'Pinned PiperX asset required')
class FKLimitsTests(unittest.TestCase):
    def test_float32_feedback_at_urdf_limit_returns_finite_flange(self):
        env=object.__new__(PiperVLAEnv)
        env.jlim={j.get('name'):(float(j.find('limit').get('lower')),float(j.find('limit').get('upper'))) for j in ET.parse(URDF_DIR/'piper_x.urdf').getroot().findall('joint') if j.get('name') in env.JNAMES}
        arm=CFG['arms']['right'];env._arms={'right':dict(base=arm['base_xyz_m'],rpy=arm['base_rpy_rad'])}
        q=np.zeros(6,dtype=np.float32);q[4]=env.jlim['joint5'][0]
        actual=env._fk_flange('right',q)
        bounded=q.astype(np.float64);bounded[4]=env.jlim['joint5'][0]
        expected=env._fk_flange('right',bounded)
        self.assertTrue(np.isfinite(actual).all());np.testing.assert_allclose(actual,expected,atol=1e-12)


if __name__=='__main__':unittest.main()
