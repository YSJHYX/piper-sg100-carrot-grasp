"""CPU regression of local compatibility, URDF inertia, frames and mount anchors.

Tiny fixture collision boxes exist only in TemporaryDirectory, never in a real
asset build. They are NOT physics or contact-success validation.
"""
import importlib.util
from pathlib import Path
import shutil
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch
import xml.etree.ElementTree as ET
import numpy as np
from scipy.spatial.transform import Rotation

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / 'isaac'))
sys.path.insert(0, str(ROOT / 'scripts'))
from isaac import compat


class LocalCompatTests(unittest.TestCase):
    def test_incomplete_physics_dofs_report_names_before_control(self):
        with self.assertRaisesRegex(RuntimeError, "missing=\\['thumb_j1'\\].*actual_dof_names"):
            compat.require_dof_indices(['joint1'], ['joint1', 'thumb_j1'], 'right')
        with self.assertRaisesRegex(RuntimeError, 'duplicate='):
            compat.require_dof_indices(['joint1', 'joint1'], ['joint1'], 'right')
        self.assertEqual(compat.require_dof_indices(['b', 'a'], ['a', 'b'], 'right'), {'b': 0, 'a': 1})

    def test_nested_body_migration_preserves_world_poses_and_is_repeatable(self):
        try:
            from pxr import Usd, UsdGeom, UsdPhysics, Gf
        except ImportError:
            self.skipTest('Use the bundled USD CPU environment')
        stage = Usd.Stage.CreateInMemory()
        root = UsdGeom.Xform.Define(stage, '/Arm').GetPrim()
        bodies = []
        for path, pos in [('/Arm/base', [1,2,3]), ('/Arm/base/link', [.1,.2,.3]),
                          ('/Arm/base/link/tip', [.02,.03,.04])]:
            body = UsdGeom.Xform.Define(stage, path)
            body.AddTranslateOp().Set(Gf.Vec3d(*pos))
            body.AddRotateXYZOp().Set(Gf.Vec3f(12,23,34))
            UsdPhysics.RigidBodyAPI.Apply(body.GetPrim())
            bodies.append(body)
        def poses():
            return [np.asarray(x.ComputeLocalToWorldTransform(Usd.TimeCode.Default())).copy() for x in bodies]
        before = poses()
        with self.assertRaisesRegex(ValueError, 'Nested rigid body'):
            compat.validate_rigid_body_joints(stage, root)
        for _ in range(2):
            compat.reset_nested_rigid_bodies(stage, root)
            compat.validate_rigid_body_joints(stage, root)
            for actual, expected in zip(poses(), before):
                np.testing.assert_allclose(actual, expected, atol=1e-12)
        self.assertFalse(bodies[0].GetResetXformStack())
        self.assertTrue(bodies[1].GetResetXformStack())

    def test_joint_validator_rejects_missing_body_target(self):
        try:
            from pxr import Usd, UsdGeom, UsdPhysics
        except ImportError:
            self.skipTest('Use the bundled USD CPU environment')
        stage = Usd.Stage.CreateInMemory()
        root = UsdGeom.Xform.Define(stage, '/Arm').GetPrim()
        joint = UsdPhysics.FixedJoint.Define(stage, '/Arm/joint')
        joint.CreateBody0Rel().SetTargets(['/Arm/missing'])
        with self.assertRaisesRegex(ValueError, 'Invalid body0'):
            compat.validate_rigid_body_joints(stage, root)

    def test_51_tensor_backend_is_not_a_physics_engine(self):
        fake = SimpleNamespace(SimulationManager=SimpleNamespace(get_backend=lambda: 'numpy'))
        with patch.dict(sys.modules, {'isaacsim.core.simulation_manager': fake}), patch.object(compat, 'isaac_major', return_value=5):
            self.assertEqual(compat.physics_engine(), 'physx')
            compat.require_physx()

    def test_62_engine_selection_still_requires_physx(self):
        switched = []
        manager = SimpleNamespace(get_active_physics_engine=lambda: 'newton',
                                  switch_physics_engine=lambda name: switched.append(name) or True)
        with patch.dict(sys.modules, {'isaacsim.core.simulation_manager': SimpleNamespace(SimulationManager=manager)}):
            compat.require_physx()
        self.assertEqual(switched, ['physx'])

    def test_shutdown_handles_both_signatures(self):
        old, new = [], []
        class V51:
            def close(self):
                old.append(True)
        class V62:
            def close(self, exit_code=0):
                new.append(exit_code)
        compat.close_sim(V51(), 1)
        compat.close_sim(V62(), 7)
        self.assertEqual(old, [True])
        self.assertEqual(new, [7])

    def test_unsupported_engine_query_is_not_silently_accepted(self):
        fake = SimpleNamespace(SimulationManager=SimpleNamespace())
        with patch.dict(sys.modules, {'isaacsim.core.simulation_manager': fake}), patch.object(compat, 'isaac_major', return_value=7):
            with self.assertRaises(RuntimeError):
                compat.physics_engine()

    def test_urdf_frames_full_inertia_and_world_anchor(self):
        try:
            from pxr import Usd, UsdGeom, UsdPhysics
        except ImportError:
            self.skipTest('Use bash isaac/run_local.sh test for the bundled USD environment')
        import trimesh
        from import_arm_physx51 import import_arm
        from geometry_dual import piperx_fk_poses
        source = ROOT / 'assets/local/piperx/src/piper_mjlab/assets/agilex_piper_x/piper_x.urdf'
        if not source.is_file():
            self.skipTest('Pinned PiperX URDF required; run local setup')
        with tempfile.TemporaryDirectory() as folder:
            folder = Path(folder)
            model = folder / 'fixture'
            (model / 'meshes').mkdir(parents=True)
            shutil.copyfile(source, model / 'piper_x.urdf')
            tree = ET.parse(source).getroot()
            for mesh in tree.findall('.//geometry/mesh'):
                path = model / 'meshes' / Path(mesh.get('filename')).name
                if not path.exists():
                    trimesh.creation.box(extents=[.01,.01,.01]).export(path)
            top = import_arm(model / 'piper_x.urdf', folder / 'usd')
            stage = Usd.Stage.Open(str(top))
            root = stage.GetDefaultPrim()
            self.assertEqual(root.GetCustomDataByKey('piper_local_layout'), 'canonical_physx_v2')
            zeros = {j.get('name'): 0. for j in tree.findall('joint') if j.get('type') != 'fixed'}
            expected = piperx_fk_poses(model, zeros, np.eye(4))
            bodies = {p.GetName(): p for p in stage.Traverse() if p.HasAPI(UsdPhysics.RigidBodyAPI)}
            for link in tree.findall('link'):
                name = link.get('name')
                if name == 'world':
                    continue
                body = bodies[name]
                T = np.asarray(UsdGeom.Xformable(body).ComputeLocalToWorldTransform(Usd.TimeCode.Default())).T
                np.testing.assert_allclose(T, expected[name], atol=2e-7, rtol=0)
                api = UsdPhysics.MassAPI(body)
                spec = link.find('inertial')
                self.assertAlmostEqual(api.GetMassAttr().Get(), float(spec.find('mass').get('value')), places=6)
                q = api.GetPrincipalAxesAttr().Get()
                R = Rotation.from_quat([*q.GetImaginary(),q.GetReal()]).as_matrix()
                actual = R @ np.diag(api.GetDiagonalInertiaAttr().Get()) @ R.T
                i = spec.find('inertia')
                tensor = np.array([[float(i.get(a)) for a in row] for row in
                    [('ixx','ixy','ixz'),('ixy','iyy','iyz'),('ixz','iyz','izz')]])
                e = spec.find('origin')
                rpy = np.fromstring(e.get('rpy','0 0 0') if e is not None else '0 0 0', sep=' ')
                iR = Rotation.from_euler('xyz',rpy).as_matrix()
                np.testing.assert_allclose(actual, iR @ tensor @ iR.T, atol=3e-9, rtol=2e-6)
            for spec in tree.findall('joint'):
                prim = stage.GetPrimAtPath('/piper_x/Physics/' + spec.get('name'))
                self.assertTrue(prim.IsValid())
                if spec.get('type') in ('revolute','prismatic'):
                    unit = 180/np.pi if spec.get('type') == 'revolute' else 1.
                    self.assertAlmostEqual(prim.GetAttribute('physics:lowerLimit').Get(), float(spec.find('limit').get('lower'))*unit, places=4)
                    self.assertAlmostEqual(prim.GetAttribute('physics:upperLimit').Get(), float(spec.find('limit').get('upper'))*unit, places=4)
            mount_R = Rotation.from_euler('z', np.pi/2).as_matrix()
            compat.place_fixed_base(stage, root, [.2,-.28,.72], mount_R)
            compat.validate_rigid_body_joints(stage, root)
            mount = np.eye(4)
            mount[:3, :3] = mount_R
            mount[:3, 3] = [.2,-.28,.72]
            for name, body in bodies.items():
                actual = np.asarray(UsdGeom.Xformable(body).ComputeLocalToWorldTransform(Usd.TimeCode.Default())).T
                np.testing.assert_allclose(actual, mount @ expected[name], atol=2e-7, rtol=0)
            joint = UsdPhysics.FixedJoint(stage.GetPrimAtPath('/piper_x/Physics/world_to_base_link'))
            np.testing.assert_allclose(joint.GetLocalPos0Attr().Get(), [.2,-.28,.72], atol=1e-7)
            q = joint.GetLocalRot0Attr().Get()
            np.testing.assert_allclose(Rotation.from_quat([*q.GetImaginary(),q.GetReal()]).as_matrix(),mount_R,atol=1e-7)
            compat.place_fixed_base(stage, root, [.2,-.28,.72], mount_R)
            np.testing.assert_allclose(joint.GetLocalPos0Attr().Get(), [.2,-.28,.72], atol=1e-7)
            with self.assertRaises(FileExistsError):
                import_arm(model / 'piper_x.urdf', folder / 'usd')

    def test_actual_sg100_meshes_bake_in_canonical_arm_layout(self):
        try:
            from pxr import Usd, UsdGeom, UsdPhysics
        except ImportError:
            self.skipTest('Use the bundled USD CPU environment')
        import trimesh
        from import_arm_physx51 import import_arm
        from bake_hand_usd import bake
        import bake_hand_visuals
        source = ROOT / 'assets/local/piperx/src/piper_mjlab/assets/agilex_piper_x/piper_x.urdf'
        if not source.is_file() or not (ROOT / 'assets/local/sg100/right/hand.xml').is_file():
            self.skipTest('Pinned URDF and local SG100 sources required')
        with tempfile.TemporaryDirectory() as folder:
            folder = Path(folder)
            model = folder / 'fixture'
            (model / 'meshes').mkdir(parents=True)
            shutil.copyfile(source, model / 'piper_x.urdf')
            for mesh in ET.parse(source).getroot().findall('.//geometry/mesh'):
                path = model / 'meshes' / Path(mesh.get('filename')).name
                if not path.exists(): trimesh.creation.box(extents=[.01]*3).export(path)
            for side in ('right', 'left'):
                dest = folder / (side + '.usd')
                top = import_arm(model / 'piper_x.urdf', dest)
                # The SG100 meshes are the real local source, while the temporary arm
                # fixture only tests USD layer integration, never grasp dynamics.
                bake(side, dest)
                with patch.dict(bake_hand_visuals.PKG, {side: dest}):
                    bake_hand_visuals.bake(side)
                stage = Usd.Stage.Open(str(top))
                names = {p.GetName() for p in stage.Traverse()}
                from isaac.gripper import JOINTS
                self.assertTrue(set(JOINTS).issubset(names))
                self.assertEqual(sum(p.HasAPI(UsdPhysics.RigidBodyAPI) and p.GetName().startswith(
                    ('thumb_','index_','middle_','little_')) for p in stage.Traverse()),11)
                self.assertGreater(sum(p.IsA(UsdGeom.Mesh) and p.GetName().startswith('photo_') for p in stage.Traverse()), 12)
                compat.validate_rigid_body_joints(stage, stage.GetDefaultPrim(), JOINTS)
                # Match hand rest poses to the independent MJCF FK, then check
                # both mount changes and repeated placement (no accumulated delta).
                from geometry import hand_fk
                from bake_hand_usd import FLANGE, T_FLANGE_HAND, SG100
                flange = stage.GetPrimAtPath(FLANGE)
                T = np.asarray(UsdGeom.Xformable(flange).ComputeLocalToWorldTransform(Usd.TimeCode.Default())).T
                expected, _ = hand_fk(SG100[side], dict.fromkeys(JOINTS, 0.), T @ T_FLANGE_HAND)
                tips = {p.GetName(): p for p in stage.Traverse() if p.GetName() in expected
                        and p.GetName() != 'base_link' and p.HasAPI(UsdPhysics.RigidBodyAPI)}
                for angle, xyz in [(np.pi/2, [.2,-.28,.72]), (np.pi/2, [.2,-.28,.72]), (-.3, [-.2,.1,.8])]:
                    R = Rotation.from_euler('z', angle).as_matrix()
                    compat.place_fixed_base(stage, stage.GetDefaultPrim(), xyz, R)
                    compat.validate_rigid_body_joints(stage, stage.GetDefaultPrim(), JOINTS)
                    mount = np.eye(4); mount[:3,:3] = R; mount[:3,3] = xyz
                    for name, body in tips.items():
                        actual = np.asarray(UsdGeom.Xformable(body).ComputeLocalToWorldTransform(Usd.TimeCode.Default())).T
                        np.testing.assert_allclose(actual, mount @ expected[name], atol=3e-7, rtol=0)


if __name__ == '__main__':
    unittest.main()
