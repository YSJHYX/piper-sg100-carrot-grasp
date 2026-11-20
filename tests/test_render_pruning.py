import importlib.util
from pathlib import Path
import sys
import tempfile
import unittest

import h5py
import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'isaac'))
import prune_legacy_renderings as p


class PruneIntegrityTests(unittest.TestCase):
    def test_numeric_calibration_and_attributes_preserved(self):
        with tempfile.TemporaryDirectory() as d:
            source=Path(d)/'source.h5';target=Path(d)/'new.h5'
            with h5py.File(source,'w') as h:
                h.attrs['fps']=24.;h.attrs['complete']=True
                h['raw/physics_240hz/qpos']=np.arange(760).reshape(20,38)
                h['raw/physics_240hz/qpos'].attrs['units']='radians'
                h['raw'].attrs['description']='both arms, all physical values'
                h['observations/qpos']=np.ones((3,14));h['terminal/state14']=np.ones(14)
                h['calibration/cam_left_wrist/K']=np.eye(3)
                h['phase']=np.array([b'convert',b'grasp'])
                h['observations/images/cam_left_wrist']=np.zeros((2,8,8,3),dtype='u1')
                h['terminal/depth/cam_high']=np.full((8,8),np.inf)
                h['sensor_frame_sha256']=np.zeros((3,4),dtype='S64')
            before=p.replay.sha(source);expected=p.replay.numeric_audit(source)
            removed=p.stage_compact(source,target,expected)
            self.assertEqual(before,p.replay.sha(source));self.assertEqual(expected,p.replay.numeric_audit(target))
            with h5py.File(target,'r') as h:
                self.assertNotIn('images',h['observations']);self.assertNotIn('depth',h['terminal'])
                self.assertEqual(h['raw/physics_240hz/qpos'].attrs['units'],'radians')
                self.assertEqual(h['calibration/cam_left_wrist/K'].shape,(3,3))
            self.assertIn('observations/images',removed)

    def test_mismatched_source_is_rejected_without_modification(self):
        with tempfile.TemporaryDirectory() as d:
            source=Path(d)/'source.h5';target=Path(d)/'new.h5'
            with h5py.File(source,'w') as h:h['action']=np.ones((2,14))
            before=p.replay.sha(source)
            with self.assertRaises(RuntimeError):p.stage_compact(source,target,{})
            self.assertEqual(before,p.replay.sha(source));self.assertFalse(target.exists())


if __name__=='__main__':unittest.main()
