"""Regression checks for the local multi-environment capture/control integration."""
import json
from pathlib import Path
import subprocess
import tempfile
import unittest
from types import SimpleNamespace as NS
from unittest.mock import patch

import numpy as np
from isaac.avp_client import AVPClient
from isaac.episode_capture import EpisodeCapture
from isaac.gripper import JOINTS
from isaac.teleop_visionpro import RemoteHandModes, samples, drive

ROOT = Path(__file__).resolve().parents[1]
AVP_PYTHON = Path.home()/'miniconda3/envs/avp_sg100/bin/python'
WRITER_PYTHON = Path.home()/'miniconda3/envs/pi05/bin/python'


class LocalSessionTests(unittest.TestCase):
    def test_mapping_accepts_full_biyi_targets_without_pinch_distance(self):
        import time
        hand = NS(wrist=np.eye(4), model_joints=dict.fromkeys(JOINTS,.2), closure=.6, hand_mode=3)
        packet = NS(frame_sequence=1, received_monotonic_ns=time.monotonic_ns(), right_hand_valid=True, right=hand)
        value = samples(NS(get_latest=lambda:packet), ('right',))
        self.assertIsNotNone(value)
        commands = []
        env = NS(JNAMES=(), _dof_read=lambda *a:(), _fk_flange=lambda *a:np.eye(4),
                 _apply_cartesian_delta=lambda action,side:commands.append(action))
        drive(env,value,{'right':dict(wrist=np.eye(4),flange=np.eye(4))},np.eye(3),1.)
        self.assertEqual(commands[0][-1], .6)

    def test_mode_change_does_not_override_a_lost_hand_hold(self):
        calls = []
        limits = {s:dict.fromkeys(JOINTS,(-3.,3.)) for s in ('left','right')}
        env = NS(hand_limits=limits, hand_positions=lambda s:np.zeros(11),
                 command_hand=lambda values,side:calls.append((side,values)))
        config = dict(metadata={},calibration_path='unused',semantics_path='unused',
                      neutral={'3':{s:dict.fromkeys(JOINTS,.5) for s in limits}})
        modes = RemoteHandModes(env,config,3);modes.select(3)
        controller = NS(active=True,state={'left':{'status':'tracking_hold'},'right':{'status':'tracking'}})
        current = {'left':None,'right':(1,1,np.eye(4),0.,NS(hand_mode=3,model_joints=dict.fromkeys(JOINTS,1.)))}
        modes.apply(current,controller,1/24)
        self.assertEqual([side for side,_ in calls],['right'])
        self.assertLessEqual(max(calls[0][1].values()),3/24)

    @unittest.skipUnless(AVP_PYTHON.exists(), 'Existing AVP Python required')
    def test_existing_avp_environment_supplies_all_four_mode_neutrals_over_ipc(self):
        client = AVPClient('127.0.0.1',AVP_PYTHON,ROOT/'assets/local/avp-sg100')
        try:
            limits = {s:dict.fromkeys(JOINTS,[-3.2,3.2]) for s in ('left','right')}
            config = client.call('hand_config',limits=limits)
            self.assertEqual(set(config['neutral']),{'1','2','3','5'})
            for mode in config['neutral'].values():
                self.assertEqual(set(mode),{'left','right'})
                self.assertTrue(all(set(q)==set(JOINTS) for q in mode.values()))
            self.assertEqual(len(config['metadata']['calibration_sha256']),64)
        finally:
            client.cleanup()

    @unittest.skipUnless(WRITER_PYTHON.exists(), 'Existing numeric writer Python required')
    def test_external_hdf5_writer_preserves_raw_physics_and_per_side_control_flags(self):
        from tests.test_visionpro_session import fixture
        with tempfile.TemporaryDirectory() as directory:
            env,_,_,_,episodes,_,_,_ = fixture(Path(directory))
            env._numeric_writer_python=WRITER_PYTHON
            env._visionpro_valid_by_side=dict(left=False,right=True)
            env._visionpro_control_valid=True
            with patch.object(EpisodeCapture,'_collision_bounds',return_value={}):
                episodes.start()
                episodes.logger.tick('teleop')
                env._visionpro_hand_mode=3
                episodes.mode_changed(3)
                env._visionpro_valid_by_side=dict(left=False,right=False)
                env._visionpro_control_valid=False
                episodes.logger.tick('tracking_hold')
                self.assertTrue(episodes.save('operator_save'))
            saved=episodes.saved[0]
            from isaac.replay_io import load_camera_rig
            _,camera_identity=load_camera_rig(saved,ROOT)
            saved_result=json.loads((saved/'result.json').read_text())
            self.assertEqual(saved_result['replay_camera_preset']['sha256'],camera_identity['sha256'])
            code='''import h5py,numpy as np,json,sys
from pathlib import Path
p=Path(sys.argv[1]);m=json.loads((p/'manifest.json').read_text())
with h5py.File(p/m['hdf5']) as f,np.load(p/'trace.npz') as t:
 assert f['raw/physics_240hz/positions'].shape[0]==20
 assert f['raw/observations/qpos'].shape[0]==3
 assert f['raw/actions/commanded_qpos'].shape[0]==2
 assert f['raw/actions/control_valid_by_side'][:].tolist()==[[False,True],[False,False]]
 assert f['task_control_valid'][:].tolist()==[True,False]
 assert np.array_equal(f['raw/observations/positions'][:],t['positions'])
 assert f.attrs['action14_is_lossy_hand_projection']
print('RAW_ROUNDTRIP_OK')
'''
            completed=subprocess.run([str(WRITER_PYTHON),'-c',code,str(saved)],capture_output=True,text=True)
            self.assertEqual(completed.returncode,0,completed.stderr)
            self.assertFalse(list(saved.glob('.numeric_writer*')))
