"""PiperVLA gym 风格环境（Isaac Sim 6.2 + Newton 物理）

用法:
    from isaac.env import PiperVLAEnv
    env = PiperVLAEnv()
    obs = env.reset(randomize=True)
    obs, rew, done, info = env.step(action_7d)

动作: [dx,dy,dz, droll,dpitch,dyaw, gripper] 末端位姿增量(米/弧度) + 夹爪开合[0,1]
观测: dict(head=224x224x3, wrist=224x224x3, qpos=8, flange=7)
"""
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'scripts'))

CFG = json.loads((ROOT / 'config/scene_dual.json').read_text())
URDF_DIR = ROOT / 'assets/local/piperx/src/piper_mjlab/assets/agilex_piper_x'
ARM_USD = next((ROOT / 'isaac/assets/piperx_right.usd').rglob('*.usda'))


class PiperVLAEnv:
    CTRL_HZ = 25.0
    PHYS_STEPS_PER_ACTION = 4  # 240Hz 物理 / 25Hz 控制... 4x1/60≈15Hz，先用4步
    JNAMES = [f'joint{i}' for i in range(1, 7)]

    def __init__(self, render_res=(224, 224)):
        self._boot_sim()
        self._build_scene()
        self._setup_cameras(render_res)
        self._ik_state = {s: np.zeros(6) for s in ('right', 'left')}
        from geometry import hand_fk
        self._hand_fk = hand_fk
        import xml.etree.ElementTree as ET
        root = ET.parse(URDF_DIR / "piper_x.urdf").getroot()
        self.jlim = {j.get("name"): (float(j.find("limit").get("lower")),
                                     float(j.find("limit").get("upper")))
                     for j in root.findall("joint") if j.find("limit") is not None and j.get("name") in self.JNAMES}
        print("关节限位:", {k: tuple(round(v, 2) for v in lim) for k, lim in self.jlim.items()})

    # ---------- 引导 ----------
    def _boot_sim(self):
        from isaacsim import SimulationApp
        self.app = SimulationApp({"headless": True})
        import omni.usd
        from pxr import Usd, UsdGeom, Gf, UsdPhysics, UsdShade, Sdf
        import trimesh
        from scipy.spatial.transform import Rotation
        self.np = np; self.Gf = Gf; self.Usd = Usd; self.UsdGeom = UsdGeom
        self.UsdPhysics = UsdPhysics; self.UsdShade = UsdShade; self.Sdf = Sdf
        self.trimesh = trimesh; self.Rotation = Rotation
        self.ctx = omni.usd.get_context()
        from isaacsim.core.api import SimulationContext
        self.sim = SimulationContext(stage_units_in_meters=1.0, physics_dt=1.0 / 240)
        self._simctx_mod = SimulationContext

    # ---------- 场景 ----------
    def _build_scene(self):
        ctx, Usd, UsdGeom, Gf = self.ctx, self.Usd, self.UsdGeom, self.Gf
        ctx.new_stage()
        self.stage = ctx.get_stage()
        UsdGeom.SetStageUpAxis(self.stage, UsdGeom.Tokens.z)
        UsdGeom.SetStageMetersPerUnit(self.stage, 1.0)
        self.stage.SetEditTarget(Usd.EditTarget(self.stage.GetRootLayer()))
        self.stage.DefinePrim('/World', 'Xform')
        self._add_ground()
        self._add_table()
        self._arms = {}
        for side in ('right', 'left'):
            self._arms[side] = self._add_arm(side)
        self._add_carrot()
        self._add_tray()
        self._add_lights()

    def _mat(self, path, rgb, rough=0.6):
        UsdShade, Sdf, Gf = self.UsdShade, self.Sdf, self.Gf
        m = UsdShade.Material.Define(self.stage, path)
        s = UsdShade.Shader.Define(self.stage, path + '/shader')
        s.CreateIdAttr('UsdPreviewSurface')
        s.CreateInput('diffuseColor', Sdf.ValueTypeNames.Color3f).Set(Gf.Vec3f(*rgb))
        s.CreateInput('roughness', Sdf.ValueTypeNames.Float).Set(rough)
        m.CreateSurfaceOutput().ConnectToSource(s.ConnectableAPI(), 'outputs:out')
        return m

    def _mesh(self, path, mesh, mat=None, uv=None):
        UsdGeom, Gf = self.UsdGeom, self.Gf
        m = UsdGeom.Mesh.Define(self.stage, path)
        m.CreatePointsAttr([Gf.Vec3f(*v) for v in mesh.vertices])
        m.CreateFaceVertexCountsAttr([3] * len(mesh.faces))
        m.CreateFaceVertexIndicesAttr([int(i) for i in mesh.faces.flatten()])
        if uv is not None:
            st = UsdGeom.PrimvarsAPI(m.GetPrim()).CreatePrimvar('st', self.Sdf.ValueTypeNames.TexCoord2fArray, 'faceVarying')
            st.Set([Gf.Vec2f(*map(float, c)) for t in uv for c in t])
        if mat is not None:
            self.UsdShade.MaterialBindingAPI(m.GetPrim()).Bind(mat)
        return m

    def _static_body(self, mesh):
        prim = mesh.GetPrim()
        self.UsdPhysics.CollisionAPI.Apply(prim)
        self.UsdPhysics.MeshCollisionAPI.Apply(prim)
        prim.CreateAttribute('physics:approximation', self.Sdf.ValueTypeNames.Token).Set('convexHull')

    def _rigid(self, mesh):
        self.UsdPhysics.RigidBodyAPI.Apply(mesh.GetPrim())
        self._static_body(mesh)

    def _add_ground(self):
        g = self.trimesh.creation.box(extents=[6, 6, 0.02]); g.apply_translation([0, 0, -0.02])
        m = self._mesh('/World/Ground', g, self._mat('/World/Looks/g', (0.38, 0.40, 0.42)))
        self._static_body(m)

    def _add_table(self):
        t = CFG['table']
        g = self.trimesh.creation.box(extents=t['size_m']); g.apply_translation(t['center_m'])
        m = self._mesh('/World/Table', g, self._mat('/World/Looks/t', (0.72, 0.68, 0.60)))
        self._static_body(m)

    def _add_arm(self, side):
        a = CFG['arms'][side]
        prim = self.stage.DefinePrim(f'/World/Arm_{side}', 'Xform')
        prim.GetReferences().AddReference(str(ARM_USD))
        prim.GetVariantSets().GetVariantSet('Physics').SetVariantSelection('physx')
        x = self.UsdGeom.Xformable(prim); x.ClearXformOpOrder()
        x.AddTranslateOp().Set(self.Gf.Vec3d(*a['base_xyz_m']))
        x.AddRotateXYZOp().Set(tuple(np.degrees(a['base_rpy_rad'])))
        joints = {}
        for j in self.JNAMES + ['gripper_joint1', 'gripper_joint2']:
            jp = self.stage.DefinePrim(f'/World/Arm_{side}/Physics/{j}')
            joints[j] = jp
        return {'prim': prim, 'joints': joints, 'base': a['base_xyz_m'], 'rpy': a['base_rpy_rad']}

    def _add_carrot(self):
        c = CFG['carrot']
        mesh = self.trimesh.load(str(ROOT / 'assets/objects/carrot_ati/scene.gltf'), force='scene').to_mesh()
        L = mesh.bounds[1][1] - mesh.bounds[0][1]
        mesh.apply_scale(0.22 / L)
        # 移到局部原点（质心近似中心），prim xform 控制世界位姿
        ctr = (mesh.bounds[0] + mesh.bounds[1]) / 2
        mesh.apply_translation(-ctr)
        self._carrot_mesh_local = mesh
        m = self._mesh('/World/Carrot', mesh, self._mat('/World/Looks/c', (0.90, 0.44, 0.10)))
        self._rigid(m)
        self.carrot_prim = m
        self.carrot_center = ctr  # 局部中心用于 success 判定

    def _add_tray(self):
        b = CFG['box']
        scene = self.trimesh.load(str(ROOT / 'assets/objects/tray_saandy/scene.gltf'), force='scene')
        parts = []
        for g in scene.geometry.values():
            mm = g.copy()
            mm.apply_transform(self.trimesh.transformations.rotation_matrix(np.pi / 2, [1, 0, 0]))
            parts.append(mm)
        whole = self.trimesh.util.concatenate(parts)
        lx, ly, lz = b['size_m']
        ext = whole.bounds[1] - whole.bounds[0]
        whole.apply_scale([lx / ext[0], ly / ext[1], lz / ext[2]])
        ctr = (whole.bounds[0] + whole.bounds[1]) / 2
        whole.apply_translation(-ctr)
        m = self._mesh('/World/Tray', whole, self._mat('/World/Looks/tr', (0.55, 0.55, 0.58)))
        self._rigid(m)
        self.tray_prim = m
        self.tray_center_local = ctr
        self.tray_size = b['size_m']

    def _add_lights(self):
        UsdLux = __import__('pxr').UsdLux
        UsdLux.DomeLight.Define(self.stage, '/World/Dome').CreateIntensityAttr(350)
        sun = UsdLux.DistantLight.Define(self.stage, '/World/Sun')
        sun.CreateIntensityAttr(450)
        sun.AddRotateXYZOp().Set((-35, 0, -20))

    # ---------- 相机 ----------
    def _setup_cameras(self, res):
        UsdGeom, Gf, Rotation = self.UsdGeom, self.Gf, self.Rotation
        F = np.diag([1., -1., -1., 1.])
        h = CFG['observation_cameras']['head']
        cam = UsdGeom.Camera.Define(self.stage, '/World/Cam_head')
        T = np.eye(4)
        T[:3, :3] = Rotation.from_euler('xyz', h['rpy_rad']).as_matrix(); T[:3, 3] = h['xyz_m']
        xf = UsdGeom.Xformable(cam); xf.ClearXformOpOrder()
        xf.AddTranslateOp().Set(Gf.Vec3d(*T[:3, 3]))
        q = Rotation.from_matrix((T @ F)[:3, :3]).as_quat()
        xf.AddOrientOp().Set(Gf.Quatf(float(q[3]), Gf.Vec3f(*map(float, q[:3]))))
        cam.CreateHorizontalApertureAttr().Set(2 * np.tan(np.deg2rad(h['horizontal_fov_deg'] / 2)) * 20.955)
        cam.CreateClippingRangeAttr().Set(Gf.Vec2f(0.01, 5.0))
        import omni.replicator.core as rep
        self.rep = rep
        self.rp_head = rep.create.render_product('/World/Cam_head', res)
        self.ann_head = rep.AnnotatorRegistry.get_annotator('rgb'); self.ann_head.attach(self.rp_head)
        self.res = res

    def _render(self):
        for _ in range(3):
            self.rep.orchestrator.step(rt_subframes=16)
            self.app.update()
        return np.array(self.ann_head.get_data())[..., :3]

    # ---------- 工具 ----------
    def _set_xform(self, prim, pos, rpy=None):
        UsdGeom, Gf = self.UsdGeom, self.Gf
        UsdGeom = self.UsdGeom; Gf = self.Gf
        P = UsdGeom.XformOp.PrecisionFloat
        x = UsdGeom.Xformable(prim); x.ClearXformOpOrder()
        x.AddTranslateOp(precision=P).Set(Gf.Vec3f(*map(float, pos)))
        if rpy is not None:
            q = self.Rotation.from_euler('xyz', rpy).as_quat()
            x.AddOrientOp(precision=P).Set(Gf.Quatf(float(q[3]), Gf.Vec3f(*map(float, q[:3]))))

    def _wpos(self, prim):
        m = self.UsdGeom.Xformable(prim).ComputeLocalToWorldTransform(self.Usd.TimeCode.Default())
        return np.array([m[3][0], m[3][1], m[3][2]])

    def _fk_flange(self, side, q):
        from geometry import transform
        from geometry_dual import piperx_fk
        q = np.array([float(np.clip(v, *self.jlim[k])) for k, v in zip(self.JNAMES, q)])
        j = {k: 0.0 for k in self.JNAMES}
        j.update(dict(zip(self.JNAMES, q)))
        j.update({'gripper_joint1': 0.0, 'gripper_joint2': 0.0})
        base = transform(self._arms[side]['base'], self._arms[side]['rpy'])
        return piperx_fk(URDF_DIR, j, base)[0]['flange_link']

    def _set_drive(self, side, q):
        for name, val in zip(self.JNAMES, q):
            jp = self._arms[side]['joints'][name]
            a = jp.GetAttribute('drive:angular:physics:targetPosition')
            if a is None or not a.IsValid():
                a = jp.CreateAttribute('drive:angular:physics:targetPosition', self.Sdf.ValueTypeNames.Float)
            a.Set(float(val))
            for attr, v in (('drive:angular:physics:stiffness', 4000.0), ('drive:angular:physics:damping', 400.0)):
                pa = jp.GetAttribute(attr)
                if pa is None or not pa.IsValid():
                    pa = jp.CreateAttribute(attr, self.Sdf.ValueTypeNames.Float)
                pa.Set(v)

    # ---------- API ----------
    def reset(self, randomize=False, seed=None):
        rng = np.random.default_rng(seed)
        self.sim.stop()
        self.sim.play()
        for side in ('right', 'left'):
            self._set_drive(side, np.zeros(6))
        self._ik_state = {s: np.zeros(6) for s in ('right', 'left')}
        # 胡萝卜位姿
        c = CFG['carrot']['center_xy_m']
        if randomize:
            cx = c[0] + rng.uniform(-0.05, 0.05)
            cy = c[1] + rng.uniform(-0.05, 0.05)
            yaw = rng.uniform(0, 2 * np.pi)
        else:
            cx, cy, yaw = c[0], c[1], CFG['carrot'].get('yaw_rad', 1.5708)
        z = CFG['table']['top_z_m'] + 0.03
        self._set_xform(self.carrot_prim, [cx, cy, z], [np.pi / 2, 0, yaw - np.pi / 2])
        # 托盘
        b = CFG['box']['center_xy_m']
        tx = b[0] + (rng.uniform(-0.02, 0.02) if randomize else 0)
        ty = b[1] + (rng.uniform(-0.02, 0.02) if randomize else 0)
        self._set_xform(self.tray_prim, [tx, ty, CFG['table']['top_z_m'] + 0.05], [0, 0, 0])
        for _ in range(60):
            self.sim.step()
        return self.get_obs()

    def step(self, action):
        action = np.asarray(action, dtype=float)
        dpos, drot, grip = action[:3], action[3:6], float(action[6])
        # IK：末端位姿增量 -> 关节目标（warm start）
        from scipy.optimize import least_squares
        q0 = self._ik_state['right'].copy()
        T0 = self._fk_flange('right', q0)
        Tt = T0.copy()
        Tt[:3, 3] += dpos
        R = self.Rotation.from_euler('xyz', drot).as_matrix()
        Tt[:3, :3] = R @ Tt[:3, :3]

        def residual(q):
            T = self._fk_flange('right', q)
            return np.concatenate([T[:3, 3] - Tt[:3, 3], (T[:3, :3] - Tt[:3, :3]).ravel() * 0.4])

        lo = [self.jlim[k][0] for k in self.JNAMES]; hi = [self.jlim[k][1] for k in self.JNAMES]
        sol = least_squares(residual, q0, bounds=(lo, hi), max_nfev=40)
        self._ik_state['right'] = sol.x
        self._set_drive('right', sol.x)
        for _ in range(self.PHYS_STEPS_PER_ACTION):
            self.sim.step()
        obs = self.get_obs()
        return obs, 0.0, self.success(), {'flange': self._fk_flange('right', sol.x)[:3, 3].tolist()}

    def get_obs(self):
        rgb = self._render()
        q = self._ik_state['right']
        return {'head': rgb, 'qpos': q.astype(np.float32),
                'flange': self._fk_flange('right', q)[:3, 3].astype(np.float32)}

    def carrot_pos(self):
        return self._wpos(self.carrot_prim)

    def success(self):
        cp = self.carrot_pos()
        b = CFG['box']['center_xy_m']
        lx, ly = CFG['box']['size_m'][:2]
        in_x = abs(cp[0] - b[0]) < lx / 2 - 0.02
        in_y = abs(cp[1] - b[1]) < ly / 2 - 0.02
        below_rim = cp[2] < CFG['table']['top_z_m'] + 0.09
        return bool(in_x and in_y and below_rim)

    def close(self):
        self.app.close()
