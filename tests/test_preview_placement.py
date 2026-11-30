import importlib.util
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

import numpy as np
from scipy.spatial.transform import Rotation

from isaac.avp_client import AVPClient
from isaac.visionpro_preview import DEFAULT_PLACEMENT, VisionProPreview


class PreviewPlacementTests(unittest.TestCase):
    def test_default_places_both_bases_above_floor_in_front_of_headset(self):
        import json
        config = json.loads((Path(__file__).resolve().parents[1]/'config/scene_dual.json').read_text())
        correction = Rotation.from_euler('x', -90, degrees=True)
        for side in ('left', 'right'):
            base = config['arms'][side]['base_xyz_m']
            position = correction.apply(np.array(base)+DEFAULT_PLACEMENT[:3])
            self.assertGreater(position[1], .5)
            self.assertLess(position[2], -.8)
            self.assertAlmostEqual(position[1], base[2])

    def test_static_scene_receives_same_placement_as_measured_robot(self):
        client = object.__new__(AVPClient)
        sent = {}
        client.call = lambda op, **values: sent.update(op=op, **values)
        preview = SimpleNamespace(body_ops={0: None}, pose_names={0:'body_00'},
                                  static_pose_names=['table', 'tray'])
        client.send_poses(preview, np.array([[.2, -.28, .72]]), np.array([[1., 0, 0, 0]]))
        self.assertEqual(set(sent['poses']), {'body_00', 'table', 'tray'})
        self.assertEqual(sent['poses']['table'], dict(xpos=[0.,0.,0.], xquat=[1.,0.,0.,0.]))
        self.assertEqual(sent['poses']['body_00']['xpos'], [.2, -.28, .72])

    @unittest.skipUnless(importlib.util.find_spec('pxr'), 'Existing Isaac USD libraries required')
    def test_export_contains_moving_and_static_entities_for_receiver_matching(self):
        from pxr import Usd, UsdGeom
        from trimesh.creation import box
        stage = Usd.Stage.CreateInMemory()
        for path in ('/World/Carrot', '/World/Table'):
            source = box(extents=[.1, .1, .1])
            mesh = UsdGeom.Mesh.Define(stage, path)
            mesh.CreatePointsAttr(source.vertices.astype(np.float32))
            mesh.CreateFaceVertexCountsAttr([3]*len(source.faces))
            mesh.CreateFaceVertexIndicesAttr(source.faces.ravel().tolist())
        preview = VisionProPreview(stage, ['/World/Carrot'], 20)
        self.assertEqual(preview.static_pose_names, ['table'])
        with tempfile.TemporaryDirectory() as directory:
            package = Path(directory)/'scene.usdz'
            preview.export_package(package)
            exported = Usd.Stage.Open(str(package))
            for name in ('body_00', 'table'):
                prim = exported.GetPrimAtPath('/World/envs/env_0/LiveScene/'+name)
                self.assertTrue(prim)
                np.testing.assert_allclose(UsdGeom.Xformable(prim).GetLocalTransformation(), np.eye(4))
