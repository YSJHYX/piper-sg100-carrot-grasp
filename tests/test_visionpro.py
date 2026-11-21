import importlib.util
import json
from pathlib import Path
import sys
from types import SimpleNamespace
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
from scipy.spatial.transform import Rotation

from isaac import record_visionpro as capture
from isaac import render_offline20 as render
from isaac.visionpro_preview import VisionProPreview, simplify_mesh


class VisionProTests(unittest.TestCase):
    def test_anchor_maps_translation_and_limits_rotation(self):
        anchor = np.eye(4)
        wrist = anchor.copy()
        wrist[0, 3] = 0.05
        wrist[:3, :3] = Rotation.from_euler('x', 0.4).as_matrix()
        yaw = Rotation.from_euler('z', 90, degrees=True).as_matrix()
        action = capture.wrist_action(wrist, anchor, anchor, anchor, yaw, 2.0, 0.020)
        np.testing.assert_allclose(action, [0, 0.10, 0, 0, 0.08, 0, 1], atol=1e-8)

    def test_preview_is_driven_by_the_same_observation_that_is_saved(self):
        class Logger:
            def __init__(self):
                self.observations = []

            def tick(self, phase):
                self.observations.append(dict(positions=[[1, 2, 3]],
                                              quaternions=[[1, 0, 0, 0]], inside_tray=False))

        env = SimpleNamespace(CTRL_HZ=24, JNAMES=(), _dof_read=lambda *args: (),
                              _fk_flange=lambda *args: np.eye(4))
        commands = []
        env._apply_cartesian_delta = lambda action, flange: commands.append(action)
        sent = []
        streamer = SimpleNamespace(wait_for_sim_channel=lambda timeout: True, update_sim=lambda: sent.append(True))
        poses = []
        preview = SimpleNamespace(place=lambda *values: poses.append(values))
        args = SimpleNamespace(axis_yaw_deg=0, translation_gain=1, max_seconds=1 / 24)
        anchor = (1, 1, np.eye(4), 0.07)
        with patch.object(capture, 'latest_wrist', return_value=(2, 2, np.eye(4), 0.07)):
            result = capture.record(env, Logger(), streamer, preview, anchor, args, stop=lambda _: False)
        self.assertEqual(result['termination'], 'time_limit')
        self.assertEqual(len(commands), 1)
        self.assertEqual(poses, [([[1, 2, 3]], [[1, 0, 0, 0]])])
        self.assertEqual(sent, [True])

    def test_tracking_loss_stops_before_another_physics_tick(self):
        env = SimpleNamespace(CTRL_HZ=24, JNAMES=(), _dof_read=lambda *args: (),
                              _fk_flange=lambda *args: np.eye(4))
        args = SimpleNamespace(axis_yaw_deg=0, translation_gain=1, max_seconds=1)
        stale = (1, 0, np.eye(4), 0.07)
        streamer = SimpleNamespace(wait_for_sim_channel=lambda timeout: True)
        with (patch.object(capture, 'latest_wrist', return_value=None),
              patch.object(capture.time, 'monotonic_ns', return_value=capture.TRACKING_TIMEOUT_NS)):
            result = capture.record(env, None, streamer, None, stale, args, stop=lambda _: False)
        self.assertEqual(result['termination'], 'tracking_lost')

    @unittest.skipUnless(importlib.util.find_spec('fast_simplification'), 'Preview decimator required')
    def test_preview_mesh_is_simplified_and_uses_measured_world_poses(self):
        from pxr import Gf, Usd, UsdGeom, UsdUtils
        from trimesh.creation import icosphere

        source = Usd.Stage.CreateInMemory()
        original = icosphere(subdivisions=3, radius=0.04)
        carrot = UsdGeom.Mesh.Define(source, '/World/Carrot')
        carrot.CreatePointsAttr(original.vertices.astype(np.float32))
        carrot.CreateFaceVertexCountsAttr([3] * len(original.faces))
        carrot.CreateFaceVertexIndicesAttr(original.faces.ravel().tolist())
        carrot.AddTranslateOp().Set(Gf.Vec3d(0, 1, 2))
        before = source.GetRootLayer().ExportToString()

        preview = VisionProPreview(source, ['/World/Carrot'], 200)
        preview.place([[1, 2, 3]], [[1, 0, 0, 0]])
        body = preview.stage.GetPrimAtPath('/World/envs/env_0/LiveScene/body_00')
        position = UsdGeom.XformCache().GetLocalToWorldTransform(body).ExtractTranslation()
        np.testing.assert_allclose(position, [1, 2, 3])
        self.assertGreater(preview.source_triangles, preview.preview_triangles)
        self.assertLessEqual(preview.preview_triangles, 200)
        self.assertEqual(source.GetRootLayer().ExportToString(), before)
        with tempfile.TemporaryDirectory() as output:
            scene = str(Path(output) / 'preview.usdc')
            package = str(Path(output) / 'preview.usdz')
            self.assertTrue(preview.stage.GetRootLayer().Export(scene))
            self.assertTrue(UsdUtils.CreateNewUsdzPackage(scene, package))
            packaged = Usd.Stage.Open(package)
            self.assertTrue(packaged.GetPrimAtPath(body.GetPath()).IsValid())

    def test_preview_budget_when_edge_collapse_cannot_finish(self):
        from trimesh import Trimesh
        from trimesh.creation import icosphere

        scan = icosphere(subdivisions=3)
        with patch.object(Trimesh, 'simplify_quadric_decimation', return_value=scan):
            preview = simplify_mesh(scan, 100)
        self.assertGreater(len(preview.faces), 0)
        self.assertLessEqual(len(preview.faces), 100)

    def test_renderer_admits_unsuccessful_manual_capture_only_in_visionpro_mode(self):
        result = dict(task_success=False, capture_source='visionpro')
        with tempfile.TemporaryDirectory() as output:
            base = Path(output)
            episode = base / 'raw/episode_000000'
            episode.mkdir(parents=True)
            (base / 'registry.json').write_text(json.dumps({'episodes': []}))
            (episode / 'manifest.json').write_text(json.dumps(dict(
                episode_index=0, numeric_complete=True, sensor_complete=False, result=result)))
            (episode / 'result.json').write_text(json.dumps(result))
            args = SimpleNamespace(input=base, start=0, stop=1, visionpro=False)
            with self.assertRaisesRegex(RuntimeError, 'Missing completed episodes'):
                render.discover(args)
            args.visionpro = True
            with patch.object(render, 'sha', side_effect=RuntimeError('Validating replay source')):
                with self.assertRaisesRegex(RuntimeError, 'Validating replay source'):
                    render.discover(args)

    def test_automatic_replay_waits_for_capture_to_publish_manifest(self):
        with tempfile.TemporaryDirectory() as output:
            base = Path(output)
            argv = ['record_visionpro.py', '--ip', '192.0.2.4', '--episode-index', '3',
                    '--dataset', str(base / 'capture'), '--render-output', str(base / 'rgb')]
            with (patch.object(sys, 'argv', argv),
                  patch.object(capture.subprocess, 'run') as run):
                with self.assertRaisesRegex(RuntimeError, 'before publishing'):
                    capture.main()
                self.assertEqual(run.call_count, 1)
                self.assertIn('--capture-worker', run.call_args.args[0])
                run.reset_mock()

                def execute(command, **kwargs):
                    if '--capture-worker' in command:
                        directory = base / 'capture/raw/episode_000003'
                        directory.mkdir()
                        (directory / 'manifest.json').write_text('{}')

                run.side_effect = execute
                capture.main()
                self.assertEqual(run.call_count, 2)
                self.assertIn('--visionpro', run.call_args.args[0])
                self.assertIn(str(base / 'rgb'), run.call_args.args[0])


if __name__ == '__main__':
    unittest.main()
