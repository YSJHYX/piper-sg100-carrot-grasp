"""CPU contracts for morphology, episode boundaries and offline replay inputs."""
import json
import os
from pathlib import Path
import tempfile
import time
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np

from isaac import record_visionpro as capture
from isaac import render_offline20 as render
from isaac.episode_capture import EpisodeCapture
from isaac.gripper import BiyiHandMapper, JOINTS, biyi_pose, slew_pose


class Array:
    def __init__(self, value):
        self.value = np.asarray(value)

    def numpy(self):
        return self.value


class Art:
    def __init__(self, names):
        self.dof_names = names
        self.q = np.zeros(len(names))
        self.target = self.q.copy()

    def get_dof_positions(self):
        return Array([self.q])

    def get_dof_velocities(self):
        return Array([np.zeros_like(self.q)])

    get_dof_efforts = get_dof_velocities
    get_dof_projected_joint_forces = get_dof_velocities

    def get_dof_position_targets(self):
        return Array([self.target])


class Mapper:
    def __init__(self, root):
        import hashlib
        self.calibration_path = root / 'calibration.yaml'
        self.semantics_path = root / 'semantics.yaml'
        for path in (self.calibration_path, self.semantics_path):
            path.write_text('{}')
        digest = hashlib.sha256(b'{}').hexdigest()
        self.metadata = dict(calibration_sha256=digest, semantics_sha256=digest)

    def neutral(self, mode, limits=None):
        return biyi_pose(mode, np.r_[0., -.5, np.zeros(9)], 0., limits)

    def update(self, hand, mode, limits=None):
        return biyi_pose(mode, np.r_[0., -.5, np.zeros(9)], .5, limits), .5

    def reset(self):
        pass


def fixture(root):
    from isaac.env import PiperVLAEnv
    env = object.__new__(PiperVLAEnv)
    names = env.JNAMES+['gripper_joint1', 'gripper_joint2']+list(JOINTS)
    env._art = {s: Art(names) for s in ('left', 'right')}
    env._dof_idx = {s: dict(zip(names, range(len(names)))) for s in env._art}
    env._claw_mode = False
    env._grip = 0.
    env._visionpro_hand_mode = 1
    env.episode_parameters = {}
    env.hand_limits = {s: dict(zip(JOINTS, [(0., 2.182), (-2.618, 0.), (-1.05, 1.57),
                       (-1.57, 0.), (0., 2.18), (-1.05, 1.57), (0., 2.18),
                       (-1.05, 1.57), (0., np.pi), (0., 2.18), (-1.05, 1.57)])) for s in env._art}
    env.success = lambda: False
    env._fk_flange = lambda *a: np.eye(4)
    env._apply_cartesian_delta = lambda *a, **k: None
    env.stage = SimpleNamespace(Flatten=lambda: SimpleNamespace(Export=lambda p: Path(p).write_text('#usda 1.0\n')))
    env.ticks = 0

    def step(render=False):
        assert render is False
        env.ticks += 1
        for art in env._art.values():
            art.q = art.target.copy()

    env.sim = SimpleNamespace(step=step)
    # Exercise the real command_hand method with an in-memory tensor substitute.
    for art in env._art.values():
        art.set_dof_position_targets = lambda q, art=art: setattr(art, 'target', np.asarray(q)[0].copy())
    paths = ['/World/Body_'+str(i) for i in range(45)]
    bodies = SimpleNamespace(get_world_poses=lambda: (
        Array(np.full((45, 3), env.ticks*.001)), Array(np.tile([1., 0., 0., 0.], (45, 1)))))
    mapper = Mapper(root)
    args = SimpleNamespace(dataset=root/'dataset', episode_index=0, seed=0, hand_mode=1,
                           axis_yaw_deg=0., translation_gain=1., preview_pose=[0., 0., 0., 0.], max_seconds=90.)
    episodes = capture.PhysicsEpisodes(env, bodies, paths, mapper, args)
    poses = []
    preview = SimpleNamespace(place=lambda *p: poses.append(p))
    streamer = SimpleNamespace(wait_for_sim_channel=lambda **k: True, update_sim=lambda: None)
    return env, bodies, mapper, args, episodes, preview, streamer, poses


class SessionTests(unittest.TestCase):
    @unittest.skipUnless(os.environ.get('AVP_SG100_TEST_ROOT'), 'Biyi source checkout required for the upstream input integration')
    def test_actual_biyi_feature_calibration_retarget_chain(self):
        mapper = BiyiHandMapper(Path(os.environ['AVP_SG100_TEST_ROOT']))
        from sg100_teleop.tracking.avp_hand_adapter import AVP_JOINT_INDEX
        hand = np.tile(np.eye(4), (27, 1, 1))
        for name, point in zip(('thumbKnuckle', 'thumbIntermediateBase', 'thumbIntermediateTip', 'thumbTip'),
                               ([.045, .020, 0.], [.060, .035, -.004], [.075, .050, -.008], [.090, .065, -.012])):
            hand[AVP_JOINT_INDEX[name], :3, 3] = point
        for finger, x in (('index', .030), ('middle', 0.), ('ring', -.020), ('little', -.035)):
            for suffix, y in zip(('Metacarpal', 'Knuckle', 'IntermediateBase', 'IntermediateTip', 'Tip'),
                                 (.025, .050, .080, .110, .140)):
                hand[AVP_JOINT_INDEX[finger+suffix], :3, 3] = [x, y, 0.]
        bent = hand.copy()
        knuckle = hand[AVP_JOINT_INDEX['indexKnuckle'], :3, 3]
        for i, suffix in enumerate(('IntermediateBase', 'IntermediateTip', 'Tip'), 1):
            bent[AVP_JOINT_INDEX['index'+suffix], :3, 3] = knuckle+[0., .020*i, -.020*i]
        for mode in (1, 2, 3, 5):
            mapper.reset()
            opened, a = mapper.update(hand, mode)
            mapper.reset()
            closed, b = mapper.update(bent, mode)
            self.assertGreater(b, a)
            self.assertGreater(closed['index_j2'], opened['index_j2'])
            self.assertTrue(np.isfinite(list(closed.values())).all())

    def test_biyi_modes_and_model_axis_conversion(self):
        candidate = np.array([.2, -.8, .4, .3, .5, .6, -.7, .8, -.9, 1., 1.1])
        free = biyi_pose(1, candidate, 0.)
        np.testing.assert_allclose(list(free.values()), candidate*[1, 1, 1, -1, 1, 1, -1, 1, -1, 1, 1])
        normal = biyi_pose(2, candidate, 0.)
        self.assertEqual(normal['index_j1'], 0.)
        self.assertEqual(normal['little_j1'], 0.)
        for c in (0., .5, 1.):
            claw = biyi_pose(3, candidate, c)
            self.assertAlmostEqual(claw['thumb_j2'], np.deg2rad(-149+90*c))
            self.assertAlmostEqual(claw['middle_j1'], np.deg2rad(90*c))
            self.assertAlmostEqual(claw['little_j1'], 3.14)
            self.assertAlmostEqual(claw['thumb_j3'], np.deg2rad(50))
            pinch = biyi_pose(5, candidate, c)
            self.assertAlmostEqual(pinch['thumb_j2']+2., pinch['index_j2'])
            self.assertEqual([pinch[j] for j in JOINTS[6:]], [0.]*5)

    def test_morphology_switch_slews_all_targets_and_respects_left_asset_limits(self):
        goal = biyi_pose(3, np.zeros(11), 1.)
        stepped = slew_pose(np.zeros(11), goal, 1/24)
        self.assertLessEqual(max(abs(q) for q in stepped.values()), 3/24)
        limits = {j: (-3.2, 3.2) for j in JOINTS}
        limits.update(index_j1=(0., 1.57), middle_j1=(-2.18, 0.), little_j1=(-3.14, 0.))
        mirrored_domain = biyi_pose(3, np.zeros(11), 1., limits)
        self.assertAlmostEqual(mirrored_domain['middle_j1'], -np.pi/2)
        self.assertAlmostEqual(mirrored_domain['little_j1'], -3.14)

    def test_two_r_s_episodes_preserve_full_joints_modes_and_replay_contract(self):
        import h5py
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            env, bodies, mapper, args, episodes, preview, streamer, poses = fixture(root)
            commands = iter(['', 'r', '3', 's', 'r', '5', 's', 'q'])
            keys = SimpleNamespace(poll=lambda _: next(commands))
            sequence = iter(range(100))

            def frame(_):
                return capture.TrackingFrame(next(sequence), time.monotonic_ns(), np.eye(4), object())

            with (patch.object(EpisodeCapture, '_collision_bounds', return_value={}),
                  patch.object(capture, 'latest_wrist', side_effect=frame)):
                capture.run_session(env, bodies, streamer, preview, mapper, episodes, args, keys)
            self.assertEqual(len(episodes.saved), 2)
            for index, action_modes in enumerate(([1, 3], [3, 5])):
                directory = args.dataset/'raw'/f'episode_{index:06d}'
                manifest = json.loads((directory/'manifest.json').read_text())
                self.assertFalse(manifest['sensor_complete'])
                self.assertIn('Lossy', manifest['legacy_14d_projection'])
                self.assertEqual(manifest['transitions'], 2)
                with np.load(directory/'trace.npz') as trace, h5py.File(directory/manifest['hdf5']) as h:
                    self.assertEqual(trace['qpos'].shape, (3, 38))
                    self.assertEqual(h['raw/physics_240hz/positions'].shape, (20, 45, 3))
                    np.testing.assert_array_equal(trace['action_hand_mode'], action_modes)
                    np.testing.assert_array_equal(h['raw/actions/hand_mode'][:], action_modes)
                    self.assertTrue(h['task_control_valid'][:].all())
                    np.testing.assert_array_equal(trace['commanded_qpos'], h['raw/actions/commanded_qpos'][:])
                    np.testing.assert_array_equal(trace['positions'], h['raw/observations/positions'][:])
                    # The same measured state reaches the preview and the saved trace.
                    self.assertTrue(any(np.array_equal(p[0], trace['positions'][-1]) for p in poses))
                self.assertFalse(list(directory.rglob('*.png')))
                self.assertFalse(list(directory.rglob('*.mp4')))
            replay = SimpleNamespace(input=args.dataset, start=0, stop=2, visionpro=True)
            verified, ignored = render.discover(replay)
            self.assertEqual(len(verified), 2)
            self.assertEqual(ignored, [])

    def test_tracking_loss_saves_recording_and_requires_new_anchor(self):
        with tempfile.TemporaryDirectory() as tmp:
            env, bodies, mapper, args, episodes, preview, streamer, _ = fixture(Path(tmp))
            commands = iter([('r', 2), ('', capture.TRACKING_TIMEOUT_NS+2), ('q', capture.TRACKING_TIMEOUT_NS+3)])
            clock = SimpleNamespace(now=2)

            def poll(_):
                command, clock.now = next(commands)
                return command

            keys = SimpleNamespace(poll=poll)
            fresh = capture.TrackingFrame(1, 1, np.eye(4), object())
            with (patch.object(EpisodeCapture, '_collision_bounds', return_value={}),
                  patch.object(capture, 'latest_wrist', side_effect=[fresh, None, None]),
                  patch.object(capture.time, 'monotonic_ns', side_effect=lambda: clock.now)):
                capture.run_session(env, bodies, streamer, preview, mapper, episodes, args, keys)
            result = json.loads((episodes.saved[0]/'result.json').read_text())
            self.assertEqual(result['termination'], 'tracking_lost')
            self.assertIsNone(episodes.logger)

    def test_startup_sets_both_arms_and_hands_through_targets(self):
        arm = {s: np.zeros(6) for s in ('right', 'left')}
        hand = {s: np.zeros(11) for s in arm}
        goal = np.array([0., .2, -.4, .2, 0., 0.])
        lifted = np.eye(4)
        lifted[2, 3] = .12
        calls = {s: 0 for s in arm}

        def targets(side, q_arm):
            arm[side] = np.asarray(q_arm).copy()
            calls[side] += 1

        def fk(side, q):
            return lifted.copy() if np.allclose(q, goal) else np.eye(4)

        env = SimpleNamespace(JNAMES=tuple(range(6)), set_claw_mode=lambda _: None,
                              _dof_read=lambda s, _: arm[s], _fk_flange=fk,
                              _solve_flange_ik=lambda *a, **k: goal,
                              _targets=targets, hand_positions=lambda s: hand[s],
                              hand_limits={s: None for s in arm}, sim=SimpleNamespace(step=lambda **k: None),
                              command_hand=lambda values, side: hand.__setitem__(side, np.array(list(values.values()))))
        neutral = dict(zip(JOINTS, np.full(11, .1)))
        capture.prepare_open_gripper(env, SimpleNamespace(neutral=lambda *a: neutral), 1)
        self.assertEqual(calls, {'right': 480, 'left': 480})
        np.testing.assert_allclose(arm['right'], arm['left'])
        np.testing.assert_allclose(hand['right'], hand['left'])


if __name__ == '__main__':
    unittest.main()
