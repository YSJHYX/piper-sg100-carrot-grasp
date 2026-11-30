import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
import numpy as np
from isaac.replay_io import prepare_plan,publish_frame,frame_complete,relocate_stage_assets,load_camera_rig,snapshot_camera_rig,sha256

try:
    from pxr import Usd,UsdGeom,UsdShade,Sdf,Gf
except ImportError:
    Usd=None


class ReplayIOTests(unittest.TestCase):
    def test_resume_rejects_different_camera_and_accepts_same_plan(self):
        with tempfile.TemporaryDirectory() as directory:
            plan=dict(camera=dict(fov=78),samples=256)
            job=prepare_plan(directory,plan,False)
            self.assertEqual(job,prepare_plan(directory,plan,True))
            with self.assertRaises(ValueError):prepare_plan(directory,dict(camera=dict(fov=70)),True)
            with self.assertRaises(FileExistsError):prepare_plan(directory,plan,False)

    def test_pair_is_complete_only_with_two_valid_hashed_pngs(self):
        with tempfile.TemporaryDirectory() as directory:
            image=np.arange(12*16*3,dtype=np.uint8).reshape(12,16,3)
            publish_frame(directory,dict(cam_front=image,cam_right_wrist=image),dict(source_frame=544),'job')
            self.assertTrue(frame_complete(directory,'job'))
            self.assertFalse(frame_complete(directory,'other'))
            (Path(directory)/'cam_right_wrist.png').write_bytes(b'incomplete')
            self.assertFalse(frame_complete(directory,'job'))

    def test_episode_snapshot_wins_over_later_repository_changes(self):
        with tempfile.TemporaryDirectory() as directory:
            root=Path(directory);(root/'config').mkdir();episode=root/'episode';episode.mkdir()
            config=root/'config/replay_front_wrist.json';config.write_text(json.dumps(dict(front=dict(eye=[0,1.85,1.85]))))
            lock=root/'config/replay_front_wrist.lock.json'
            lock.write_text(json.dumps(dict(preset_id='approved',sha256=sha256(config))))
            identity=snapshot_camera_rig(episode,root)
            config.write_text(json.dumps(dict(front=dict(eye=[9,9,9]))))
            rig,loaded=load_camera_rig(episode,root)
            self.assertEqual(rig['front']['eye'],[0,1.85,1.85])
            self.assertEqual(loaded['sha256'],identity['sha256'])
            self.assertEqual(loaded['origin'],'episode_snapshot')
            with self.assertRaises(ValueError):load_camera_rig(root/'another_episode',root)

    def test_tampered_episode_camera_is_rejected(self):
        with tempfile.TemporaryDirectory() as directory:
            root=Path(directory);(root/'config').mkdir();episode=root/'episode';episode.mkdir()
            config=root/'config/replay_front_wrist.json';config.write_text('{}')
            (root/'config/replay_front_wrist.lock.json').write_text(json.dumps(dict(preset_id='approved',sha256=sha256(config))))
            snapshot_camera_rig(episode,root)
            (episode/'camera_rig.json').write_text('{"edited":true}')
            with self.assertRaises(ValueError):load_camera_rig(episode,root)

    @unittest.skipUnless(Usd,'Existing USD SDK required')
    def test_legacy_absolute_texture_moves_to_checkout_even_when_old_file_exists(self):
        with tempfile.TemporaryDirectory() as directory:
            root=Path(directory);texture=root/'assets/textures/wood.jpg';texture.parent.mkdir(parents=True);texture.write_bytes(b'asset')
            stage=Usd.Stage.CreateInMemory();shader=UsdShade.Shader.Define(stage,'/World/Shader')
            attr=shader.CreateInput('file',Sdf.ValueTypeNames.Asset)
            attr.Set(Sdf.AssetPath('/home/previous/project/assets/textures/wood.jpg'))
            changed=relocate_stage_assets(stage,root)
            self.assertEqual(attr.Get().path,str(texture));self.assertEqual(len(changed),1)
            texture.unlink()
            with self.assertRaises(FileNotFoundError):relocate_stage_assets(stage,root)

    @unittest.skipUnless(Usd,'Existing USD SDK required')
    def test_hand_material_repairs_normals_without_changing_geometry(self):
        import trimesh
        import isaac.hand_appearance as appearance
        with tempfile.TemporaryDirectory() as directory:
            shape=trimesh.creation.box(extents=[.026,.06,.03])
            stage=Usd.Stage.CreateInMemory();mesh=UsdGeom.Mesh.Define(stage,'/World/Arm/SG100Bodies/index_link2/geom_0')
            mesh.CreatePointsAttr([Gf.Vec3f(*p) for p in shape.vertices]);mesh.CreateFaceVertexCountsAttr([3]*len(shape.faces));mesh.CreateFaceVertexIndicesAttr(shape.faces.flatten().tolist())
            before_points=np.array(mesh.GetPointsAttr().Get());before_faces=np.array(mesh.GetFaceVertexIndicesAttr().Get())
            with patch.object(appearance,'ROOT',Path(directory)):
                appearance.apply_hand_material(stage,mesh.GetPrim(),'index_link2')
            np.testing.assert_array_equal(before_points,np.array(mesh.GetPointsAttr().Get()))
            np.testing.assert_array_equal(before_faces,np.array(mesh.GetFaceVertexIndicesAttr().Get()))
            normals=np.array(mesh.GetNormalsAttr().Get());self.assertTrue(np.isfinite(normals).all())
            self.assertEqual(len(normals),len(before_faces))
            np.testing.assert_allclose(np.linalg.norm(normals,axis=1),1.,atol=1e-5)
