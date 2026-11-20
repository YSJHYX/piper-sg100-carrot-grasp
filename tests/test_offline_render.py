"""Integrity and resume tests; no simulator startup or real dataset mutations."""
import importlib.util
import hashlib
import json
from pathlib import Path
import tempfile
import sys
import time
from types import SimpleNamespace
import unittest

import h5py
import numpy as np
from PIL import Image

spec=importlib.util.spec_from_file_location('offline',Path(__file__).resolve().parents[1]/'isaac/render_offline20.py')
r=importlib.util.module_from_spec(spec);spec.loader.exec_module(r)


class OfflineIntegrityTests(unittest.TestCase):
    def setUp(self):
        self.tmp=tempfile.TemporaryDirectory();self.d=Path(self.tmp.name)

    def tearDown(self):self.tmp.cleanup()

    def frame(self):
        a=np.arange(12*16*3,dtype='u1').reshape(12,16,3)
        m=dict(job_hash='test',complete=True,source_frame=1,terminal_observation=True,camera_names=list(r.CAMERAS),cameras={})
        for name in r.CAMERAS:
            p=self.d/(name+'.png');Image.fromarray(a).save(p)
            m['cameras'][name]=dict(valid=True,resolution=[16,12],png_sha256=r.sha(p),rgb_sha256=hashlib.sha256(a.tobytes()).hexdigest())
        r.atomic_json(self.d/'frame.json',m);(self.d/'frame.sha256').write_text(r.sha(self.d/'frame.json'))
        return m

    def test_resume_accepts_complete_pair_and_rejects_wrong_job_or_missing_camera(self):
        self.frame();e={'transitions':1}
        self.assertTrue(r.frame_valid(self.d,'test',e,1))
        self.assertFalse(r.frame_valid(self.d,'changed_config',e,1))
        (self.d/'cam_right_wrist.png').unlink()
        self.assertFalse(r.frame_valid(self.d,'test',e,1))

    def test_resume_rejects_metadata_or_pixel_corruption(self):
        self.frame();(self.d/'frame.json').write_text('{}')
        self.assertFalse(r.frame_valid(self.d,'test',{'transitions':1},1))
        self.frame();(self.d/'cam_high.png').write_bytes(b'incomplete')
        self.assertFalse(r.frame_valid(self.d,'test',{'transitions':1},1))

    def test_numeric_copy_preserves_both_arms_and_microphysics_without_sensors(self):
        src=self.d/'src.h5';dst=self.d/'out.h5'
        with h5py.File(src,'w') as f:
            f['raw/observations/qpos']=np.arange(3*38).reshape(3,38)
            f['raw/physics_240hz/positions']=np.arange(20*45*3).reshape(20,45,3)
            f['phase']=np.array([b'prepare',b'grasp'])
            f['observations/images/cam_left_wrist']=np.zeros((2,2,2,3),dtype='u1')
            f['observations/depth/cam_high']=np.zeros((2,2,2))
            f['calibration/cam_left_wrist/K']=np.eye(3)
        before=r.sha(src);records=r.numeric_audit(src,dst)
        self.assertEqual(before,r.sha(src));self.assertEqual(records,r.numeric_audit(dst))
        with h5py.File(dst,'r') as f:
            self.assertNotIn('observations',f);self.assertNotIn('calibration',f)
            self.assertEqual(json.loads(f.attrs['camera_names']),list(r.CAMERAS))
            self.assertEqual(f['raw/observations/qpos'].shape,(3,38))

    def test_nonfinite_physics_is_rejected(self):
        src=self.d/'bad.h5'
        with h5py.File(src,'w') as f:f['raw/physics_240hz/qpos']=[np.nan]
        with self.assertRaises(RuntimeError):r.numeric_audit(src)

    def test_worker_rejects_spp_mismatch_before_touching_outputs(self):
        with self.assertRaises(ValueError):
            r.worker(SimpleNamespace(spp=256),{'settings':{'spp':32}})

    def test_watchdog_kills_unresponsive_startup(self):
        started=time.monotonic()
        with self.assertRaises(r.WorkerTimeout):
            r.supervise([sys.executable,'-c','import time;time.sleep(10)'],self.d/'missing.json',startup_timeout=.15,poll_seconds=.02)
        self.assertLess(time.monotonic()-started,3)

    def test_watchdog_detects_native_frame_wait(self):
        p=self.d/'worker.json'
        code='import os,time,json,pathlib;pathlib.Path('+repr(str(p))+').write_text(json.dumps(dict(pid=os.getpid(),state="frame",stage="render",frame_started_wall=time.time()-30)));time.sleep(10)'
        with self.assertRaisesRegex(r.WorkerTimeout,'frame exceeded'):
            r.supervise([sys.executable,'-c',code],p,frame_timeout=.1,poll_seconds=.02)

    def test_watchdog_allows_normal_worker_exit(self):
        self.assertEqual(r.supervise([sys.executable,'-c','pass'],self.d/'missing.json',startup_timeout=3,poll_seconds=.02),0)

    def test_parallel_progress_writes_are_atomic(self):
        target=self.d/'progress.json'
        with r.concurrent.futures.ThreadPoolExecutor(max_workers=4) as pool:
            list(pool.map(lambda i:r.atomic_json(target,dict(frame=i)),range(20)))
        self.assertIn(json.loads(target.read_text())['frame'],range(20))
        self.assertFalse(list(self.d.glob('progress.json.tmp.*')))

    def test_watchdog_cancels_worker_when_peer_fails(self):
        stop=r.threading.Event();stop.set()
        with self.assertRaises(r.WorkerCancelled):
            r.supervise([sys.executable,'-c','import time;time.sleep(10)'],self.d/'missing.json',stop_event=stop)

    def test_video_full_decode_and_atomic_publication(self):
        base=self.d;ep=base/'episode';ep.mkdir();(ep/'frames').mkdir()
        for i in range(2):
            self.d=ep/'frames'/f'{i:06d}';self.d.mkdir();m=self.frame()
            m['source_frame']=i;m['terminal_observation']=i==1
            r.atomic_json(self.d/'frame.json',m);(self.d/'frame.sha256').write_text(r.sha(self.d/'frame.json'))
        self.d=base
        args=SimpleNamespace(output=base,min_free_gb=1,rois={n:[0,0,16,12] for n in r.CAMERAS})
        v=r.make_video(args,dict(index=99,observations=2,transitions=1,hz=24),ep,'test')
        self.assertEqual(v['frames'],2);self.assertEqual(v['fps'],24)
        self.assertTrue((ep/v['file']).exists());self.assertFalse(list(ep.glob('*.tmp.mp4')))


if __name__=='__main__':unittest.main()
