"""PiperVLA gym 风格环境（Isaac Sim 6.2 + PhysX 物理）

用法:
    from isaac.env import PiperVLAEnv
    env = PiperVLAEnv()
    obs = env.reset(randomize=True)
    obs, rew, done, info = env.step(action_7d)

动作: [dx,dy,dz, droll,dpitch,dyaw, gripper] 末端位姿增量(米/弧度) + 夹爪开合[0,1]
观测: dict(head=RGB or None, qpos=7, hand_qpos=11, flange=3)
qpos = 6 臂关节角 + 1 夹爪指令（0 张开 / 1 捏合）
SG100 手爪挂在法兰 link 下：掌基固定（法兰刚体的一部分），11 个指节为独立
articulation 刚体 + 11 个 RevoluteJoint（URDF 真实限位 + 角度驱动）。
"""
import json
import os
import sys
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'scripts'))

CFG = json.loads((ROOT / 'config/scene_dual.json').read_text())
URDF_DIR = ROOT / 'assets/local/piperx/src/piper_mjlab/assets/agilex_piper_x'


def _arm_usd(side):
    """臂 USD（SG100 已分别烘焙进 right/left 两版，见 isaac/bake_hand_usd.py）"""
    p = ROOT / f'isaac/assets/piperx_{side}.usd/piper_x/piper_x.usda'
    if not p.exists():
        raise FileNotFoundError(f'Missing {side} arm USD: run isaac/rebuild_assets.py ({p})')
    return p


from isaac.gripper import JOINTS, FROZEN, pose as gripper_pose
HAND_JOINTS = list(JOINTS)
GRIP_CLOSE = gripper_pose(1.0)


class PiperVLAEnv:
    CTRL_HZ = 24.0
    PHYS_STEPS_PER_ACTION = 10  # 240Hz physics / 24Hz control
    JNAMES = [f'joint{i}' for i in range(1, 7)]

    def __init__(self, render_res=(224, 224), render=True, *, physics_only=False, gui=False):
        if physics_only and render:
            raise ValueError('Physics-only launch requires render=False')
        self._requested_render=bool(render)
        self._physics_only = physics_only
        self._gui = bool(gui)
        import xml.etree.ElementTree as ET
        root = ET.parse(URDF_DIR / "piper_x.urdf").getroot()
        if root.get('name') != 'piper_x':
            raise ValueError('Expected the pinned PiperX URDF, refusing another robot model')
        self.jlim = {j.get("name"): (float(j.find("limit").get("lower")),
                                     float(j.find("limit").get("upper")))
                     for j in root.findall("joint") if j.find("limit") is not None and j.get("name") in self.JNAMES}
        print("关节限位:", {k: tuple(round(v, 2) for v in lim) for k, lim in self.jlim.items()})
        self._boot_sim()
        self._claw_mode = False
        self._success_hold = 0
        self._build_scene()
        # SimulationContext 必须在场景建完后再建：先建 context 再 new_stage 会导致
        # 后加的极大坐标关节/运动学刚体不被解析（实测静默失效，2026-11-17）
        from isaacsim.core.api import SimulationContext
        self.sim = SimulationContext(stage_units_in_meters=1.0, physics_dt=1.0 / 240)
        self.res = render_res
        self.rt_subframes = 16   # 渲染累积子帧（直播可调低提速，build_scene 静态图用 24）
        self.render_passes = 3     # 每次观测的渲染遍数（历史防黑屏；直播可用 1 提速 3 倍）
        self._render_dead = not render   # render=False：完全不创建渲染器（防 CPU 自旋）
        if render:
            self._setup_cameras(render_res)
        self._ik_state = {s: np.zeros(6) for s in ('right', 'left')}
        from geometry import hand_fk
        self._hand_fk = hand_fk

    # ---------- 引导 ----------
    def _boot_sim(self):
        from isaacsim import SimulationApp
        cfg = {"headless": not self._gui,
               "disable_viewport_updates": not (self._requested_render or self._gui),
               "extra_args": []}
        if self._physics_only:
            cfg["extra_args"].extend(["--/app/viewport/defaultViewportEnabled=false",
                                       "--/app/renderer/enabled=false"])
        # Optional version-check override; actual frame health is checked separately.
        # 仅显式设 ISAAC_RTX_BYPASS_DRIVER_CHECK=1 时启用，好驱动机器不受影响。
        if os.environ.get("ISAAC_RTX_BYPASS_DRIVER_CHECK") == '1':
            cfg["extra_args"].append("--/rtx/verifyDriverVersion/enabled=false")
        self.app = SimulationApp(cfg)
        import omni.usd
        from pxr import Usd, UsdGeom, Gf, UsdPhysics, UsdShade, Sdf
        import trimesh
        from scipy.spatial.transform import Rotation
        self.np = np; self.Gf = Gf; self.Usd = Usd; self.UsdGeom = UsdGeom
        self.UsdPhysics = UsdPhysics; self.UsdShade = UsdShade; self.Sdf = Sdf
        self.trimesh = trimesh; self.Rotation = Rotation
        self.ctx = omni.usd.get_context()
        from isaacsim.core.api import SimulationContext
        from isaacsim.core.simulation_manager import SimulationManager
        # Isaac 5.1 has a single PhysX backend and no engine-switching methods.
        if hasattr(SimulationManager, 'get_active_physics_engine') and SimulationManager.get_active_physics_engine() != 'physx':
            if not SimulationManager.switch_physics_engine('physx'):
                raise RuntimeError('This environment requires the PhysX backend')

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
        self._hand_joints = {}  # side -> {joint_name: joint_prim}
        for side in ('right', 'left'):
            self._arms[side] = self._add_arm(side)
            self._neutralize_gripper(side)
            self._setup_hand(side)
        self._add_carrot()
        self._add_tray()
        self._add_lights()
        # Apply before play: adding APIs to a live articulation invalidates tensor views.
        from pxr import PhysxSchema
        for prim in self.stage.Traverse():
            if prim.HasAPI(self.UsdPhysics.RigidBodyAPI):
                PhysxSchema.PhysxRigidBodyAPI.Apply(prim)
            if prim.HasAPI(self.UsdPhysics.ArticulationRootAPI):
                api = PhysxSchema.PhysxArticulationAPI.Apply(prim)
                api.CreateEnabledSelfCollisionsAttr(True)
                api.CreateSolverPositionIterationCountAttr(64)
                api.CreateSolverVelocityIterationCountAttr(16)
        # Only filter known overlapping housings within each digit and against flange.
        # Different fingers retain collision, as do fingers against carrot/table/tray.
        for side in ('right', 'left'):
            arm = self._arms[side]['prim']
            links = {p.GetName(): p for p in self.Usd.PrimRange(arm)
                     if p.HasAPI(self.UsdPhysics.RigidBodyAPI)}
            hand = [p for n,p in links.items() if n.startswith(('thumb_', 'index_', 'middle_', 'little_'))]
            fl = links['flange_link']
            self.UsdPhysics.FilteredPairsAPI.Apply(fl).CreateFilteredPairsRel().SetTargets([p.GetPath() for p in hand])
            for body in hand:
                prefix = body.GetName().split('_')[0]
                others = [p.GetPath() for p in hand if p != body and p.GetName().startswith(prefix+'_')]
                self.UsdPhysics.FilteredPairsAPI.Apply(body).CreateFilteredPairsRel().SetTargets(others)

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

    def _mat_textured(self, path, tex_path, rough=0.7):
        UsdShade, Sdf = self.UsdShade, self.Sdf
        m = UsdShade.Material.Define(self.stage, path)
        s = UsdShade.Shader.Define(self.stage, path + '/shader')
        s.CreateIdAttr('UsdPreviewSurface')
        uvx = UsdShade.Shader.Define(self.stage, path + '/uvx')
        uvx.CreateIdAttr('UsdUVTexture')
        uvx.CreateInput('file', Sdf.ValueTypeNames.Asset).Set(Sdf.AssetPath(str(tex_path)))
        uvx.CreateInput('sourceColorSpace', Sdf.ValueTypeNames.Token).Set('sRGB')
        uvx.CreateOutput('rgb', Sdf.ValueTypeNames.Float3)
        s.CreateInput('diffuseColor', Sdf.ValueTypeNames.Color3f).ConnectToSource(
            Sdf.Path(path + '/uvx.outputs:rgb'))
        s.CreateInput('roughness', Sdf.ValueTypeNames.Float).Set(rough)
        m.CreateSurfaceOutput().ConnectToSource(s.ConnectableAPI(), 'outputs:out')
        return m

    @staticmethod
    def _planar_uv(mesh, scale=1.0):
        """按三角形主法线方向投影生成 face-varying 平面 UV（同 build_scene）"""
        tri, n = mesh.triangles, mesh.face_normals
        ax = np.abs(n).argmax(1)
        uv = np.zeros((len(mesh.faces), 3, 2))
        for a in range(3):
            msk = ax == a
            if not msk.any():
                continue
            o1, o2 = [i for i in range(3) if i != a]
            uv[msk, :, 0] = tri[msk][:, :, o1]
            uv[msk, :, 1] = tri[msk][:, :, o2]
        lo, hi = uv.reshape(-1, 2).min(0), uv.reshape(-1, 2).max(0)
        return (uv - lo) / np.maximum(hi - lo, 1e-9) * scale

    def _add_table(self):
        t = CFG['table']
        g = self.trimesh.creation.box(extents=t['size_m']); g.apply_translation(t['center_m'])
        wood = self._mat_textured('/World/Looks/t', ROOT / 'assets/textures/wood_color.jpg', 0.55)
        m = self._mesh('/World/Table', g, wood, uv=self._planar_uv(g, 2.0))
        self._static_body(m)

    def _add_arm(self, side):
        a = CFG['arms'][side]
        prim = self.stage.DefinePrim(f'/World/Arm_{side}', 'Xform')
        prim.GetReferences().AddReference(str(_arm_usd(side)))
        prim.GetVariantSets().GetVariantSet('Physics').SetVariantSelection('physx')
        x = self.UsdGeom.Xformable(prim); x.ClearXformOpOrder()
        x.AddTranslateOp().Set(self.Gf.Vec3d(*a['base_xyz_m']))
        x.AddRotateXYZOp().Set(tuple(np.degrees(a['base_rpy_rad'])))
        joints = {}
        for j in self.JNAMES + ['gripper_joint1', 'gripper_joint2']:
            jp = self.stage.DefinePrim(f'/World/Arm_{side}/Physics/{j}')
            # Isaac 5.1's native URDF importer defaults to acceleration drives.
            # This controller's 4000/400 gains were tuned for FORCE drives.
            # Configure the referenced runtime scene before play, preserving
            # source masses, finite joint limits and URDF effort limits.
            drive = self.UsdPhysics.DriveAPI(jp, 'angular')
            if drive and drive.GetTypeAttr().Get() == 'acceleration':
                drive.GetTypeAttr().Set('force')
            joints[j] = jp
        return {'prim': prim, 'joints': joints, 'base': a['base_xyz_m'], 'rpy': a['base_rpy_rad']}

    def _add_carrot(self):
        c = CFG['carrot']
        mesh = self.trimesh.load(str(ROOT / 'assets/objects/carrot_ati/scene.gltf'), force='scene').to_mesh()
        L = mesh.bounds[1][1] - mesh.bounds[0][1]
        mesh.apply_scale(c['length_m'] / L)
        # 移到局部原点（质心近似中心），prim xform 控制世界位姿
        ctr = (mesh.bounds[0] + mesh.bounds[1]) / 2
        mesh.apply_translation(-ctr)
        self._carrot_mesh_local = mesh
        m = self._mesh('/World/Carrot', mesh, self._mat('/World/Looks/c', (0.90, 0.44, 0.10)))
        from isaac.carrot_appearance import apply_carrot_appearance
        apply_carrot_appearance(self.stage)
        self._rigid(m)
        self.carrot_prim = m
        self.carrot_center = ctr
        mass = self.UsdPhysics.MassAPI.Apply(m.GetPrim())
        mass.CreateMassAttr(0.08)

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
        # A convex hull over the entire tray fills its opening. Use five solid walls.
        self.tray_prim = self.UsdGeom.Xform.Define(self.stage, '/World/TrayBody')
        self.stage.RemovePrim('/World/Tray')
        self._mesh('/World/TrayBody/visual', whole, self._mat('/World/Looks/tray_visual', (0.55, 0.55, 0.58)))
        wall = 0.008
        specs = [([lx, ly, wall], [0, 0, -lz/2+wall/2]),
                 ([wall, ly, lz], [-lx/2+wall/2, 0, 0]),
                 ([wall, ly, lz], [lx/2-wall/2, 0, 0]),
                 ([lx, wall, lz], [0, -ly/2+wall/2, 0]),
                 ([lx, wall, lz], [0, ly/2-wall/2, 0])]
        for i, (extents, xyz) in enumerate(specs):
            box = self.trimesh.creation.box(extents=extents)
            box.apply_translation(xyz)
            cm = self._mesh(f'/World/TrayBody/collision_{i}', box)
            self._static_body(cm)
            self.UsdGeom.Imageable(cm).MakeInvisible()
        self.tray_center_local = ctr
        self.tray_size = b['size_m']

    # ---------- SG100 手爪 ----------
    def _find_by_name(self, root_prim, name):
        for p in self.Usd.PrimRange(root_prim):
            if p.GetName() == name:
                return p
        return None

    def _neutralize_gripper(self, side):
        """PiperX URDF 自带夹爪与 SG100 冲突：隐藏 + 关碰撞（关节保留不驱动）"""
        arm = self._arms[side]['prim']
        n_hit = 0
        # Native 5.1 collision meshes may be instance proxies. Deinstance only
        # the superseded Piper gripper so its individual colliders can be disabled.
        for p in list(self.Usd.PrimRange(arm)):
            if 'gripper' in str(p.GetPath()).lower() and p.IsInstance():
                p.SetInstanceable(False)
        for p in self.Usd.PrimRange(arm):
            if not any('gripper' in str(part).lower() for part in p.GetPath().GetPrefixes()):
                continue
            if p.IsA(self.UsdGeom.Imageable):
                self.UsdGeom.Imageable(p).MakeInvisible()
            if p.HasAPI(self.UsdPhysics.CollisionAPI):
                p.CreateAttribute('physics:collisionEnabled', self.Sdf.ValueTypeNames.Bool).Set(False)
            n_hit += 1
        print(f'{side} 臂: 屏蔽 PiperX 自带夹爪 prim {n_hit} 个')

    def _setup_hand(self, side):
        """SG100 已烘焙进臂 USD（bake_hand_usd.py）：这里只建关节 overs（驱动写入口，
        与 joint1-6 同款）+ 探测指尖 prim（测量用）"""
        arm = self._arms[side]
        self._hand_joints[side] = {}
        self.hand_limits = getattr(self, 'hand_limits', {})
        self.hand_limits[side] = {}
        for j in ET.parse(ROOT / f'assets/local/sg100/{side}/hand.xml').getroot().iter('joint'):
            lo, hi = map(float, j.get('range').split())
            if j.get('name') == 'little_j1' and hi > 3.13: hi = np.pi
            if j.get('name') == 'thumb_j2': lo = -np.deg2rad(150)
            self.hand_limits[side][j.get('name')] = (lo, hi)
        for jname in HAND_JOINTS:
            jp = self.stage.DefinePrim(f"{arm['prim'].GetPath()}/Physics/{jname}")
            for attr, v in (('drive:angular:physics:targetPosition', 0.0),
                            ('drive:angular:physics:stiffness', 30.0),
                            ('drive:angular:physics:damping', 2.0),
                            ('drive:angular:physics:maxForce', 1.5)):
                a = jp.GetAttribute(attr)
                if a is None or not a.IsValid():
                    a = jp.CreateAttribute(attr, self.Sdf.ValueTypeNames.Float)
                a.Set(v)
            self._hand_joints[side][jname] = jp
        self._hand_prims = getattr(self, '_hand_prims', {})
        self._hand_prims[side] = {}
        for name in ('thumb_link3', 'index_link3', 'middle_link2', 'little_link3', 'SG100'):
            prim = self._find_by_name(arm['prim'], name)
            if prim is not None:
                self._hand_prims[side][name] = prim
        assert 'SG100' in self._hand_prims[side], f'{side} 臂 USD 无 SG100（需先跑 bake_hand_usd.py）'
        print(f'{side} SG100(烘焙版): {len(self._hand_joints[side])} 驱动关节 + '
              f'{len(self._hand_prims[side])} 指尖 prim')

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
        # 渲染健康检查（坏渲染器上 orchestrator 失败会污染物理 tensor 上下文，
        # 之后所有 tensor 控制失效——坏机器必须完全跳过渲染。此刻在物理解析前，
        # 污染会被 reset 的 stop/play 清除）
        self._render_dead = False
        try:
            for _ in range(3):
                rep.orchestrator.step(rt_subframes=self.rt_subframes)
                self.app.update()
            d = np.array(self.ann_head.get_data())[..., :3]
            if d.size == 0 or not np.isfinite(d.astype(np.float32)).any():
                raise RuntimeError('empty frame')
        except Exception:
            self._render_dead = True
        if self._render_dead:
            print('[env] 渲染器不可用（本会话物理-only，obs.head=None；请检查实际驱动和渲染日志）')

    def _render(self):
        if getattr(self, '_render_dead', False):
            return None
        for _ in range(self.render_passes):
            self.rep.orchestrator.step(rt_subframes=self.rt_subframes)
            self.app.update()
        data = np.ascontiguousarray(np.array(self.ann_head.get_data())[..., :3])
        if data.size == 0 or not np.isfinite(data.astype(np.float32)).any():
            print('[env] 渲染器运行中失效，降级为物理-only')
            self._render_dead = True
            return None
        return data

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
        return self._wpos_mat(prim)[:3, 3]

    def _wpos_mat(self, prim):
        """局部->世界 4x4（列向量约定：T @ [x,1]，平移在 [:3,3]）。
        注意 Gf 是行主序，需转置成列约定。"""
        m = self.UsdGeom.Xformable(prim).ComputeLocalToWorldTransform(self.Usd.TimeCode.Default())
        arr = np.array([[float(m[i][j]) for j in range(4)] for i in range(4)])
        return arr.T.copy()

    def _fk_flange(self, side, q):
        from geometry import transform
        from geometry_dual import piperx_fk_poses as piperx_fk  # 纯位姿FK(缓存), 原版每次重载STL
        # Convert the tensor's float32 scalar before clipping: otherwise NumPy
        # rounds a URDF boundary back to float32 outside its exact float64 limit.
        q = np.array([float(np.clip(float(v), *self.jlim[k])) for k, v in zip(self.JNAMES, q)])
        j = {k: 0.0 for k in self.JNAMES}
        j.update(dict(zip(self.JNAMES, q)))
        j.update({'gripper_joint1': 0.0, 'gripper_joint2': 0.0})
        base = transform(self._arms[side]['base'], self._arms[side]['rpy'])
        return piperx_fk(URDF_DIR, j, base)['flange_link']

    # ---------- tensor 控制（Isaac 6.2 正统路径：runtime targets use the tensor API）----------
    def _init_views(self):
        from isaacsim.core.experimental.prims import Articulation, RigidPrim
        self._art = {s: Articulation(f'/World/Arm_{s}') for s in ('right', 'left')}
        self._dof_idx = {s: {n: i for i, n in enumerate(self._art[s].dof_names)}
                         for s in ('right', 'left')}
        for s in ('right', 'left'):
            art = self._art[s]
            # 增益走 tensor API（USD 属性直写在 运行时不生效，默认 0）
            n = art.num_dofs
            k = np.zeros(n, dtype=np.float32)
            d = np.zeros(n, dtype=np.float32)
            k[:] = 4000.0
            d[:] = 400.0
            art.set_dof_gains(k, d)   # force 模式 + 4000/400 有效（800 以下/position 模式目标失效）
            for name in HAND_JOINTS:
                i = self._dof_idx[s][name]
                k[i], d[i] = 30., 2.
            for name in FROZEN:
                i = self._dof_idx[s][name]
                k[i], d[i] = 200., 20.
            art.set_dof_gains(k, d)
        self._rb = {'carrot': RigidPrim(str(self.carrot_prim.GetPath()))}
        self._hand_views = {s: {n: RigidPrim(str(p.GetPath()))
                           for n, p in self._hand_prims[s].items() if n != 'SG100'}
                            for s in ('right', 'left')}

    def _targets(self, side, q_arm=None, grip=None):
        """写 DOF 位置目标（未提及的 DOF 保持当前目标）"""
        art = self._art[side]
        tgt = np.asarray(art.get_dof_position_targets().numpy()[0], dtype=np.float32).copy()
        idx = self._dof_idx[side]
        if q_arm is not None:
            for name, v in zip(self.JNAMES, q_arm):
                tgt[idx[name]] = v
        if grip is not None:
            mode = self._claw_mode if side == 'right' else getattr(self, '_left_claw_mode', False)
            hand = gripper_pose(grip) if mode else dict.fromkeys(HAND_JOINTS, 0.)
            for name, value in hand.items():
                tgt[idx[name]] = value
        art.set_dof_position_targets(tgt[None])

    def hand_positions(self, side='right'):
        return self._dof_read(side, HAND_JOINTS)

    def tip_position(self, name, side='right'):
        return np.asarray(self._hand_views[side][name].get_world_poses()[0].numpy())[0].copy()

    def command_hand(self, values, side='right'):
        if set(values) != set(HAND_JOINTS) or not np.isfinite(list(values.values())).all():
            raise ValueError('Expected eleven finite hand targets')
        tgt = np.asarray(self._art[side].get_dof_position_targets().numpy())[0].copy()
        values = dict(values)
        mode = self._claw_mode if side == 'right' else getattr(self, '_left_claw_mode', False)
        if mode:
            values.update(FROZEN)
        for name, value in values.items():
            lo, hi = self.hand_limits[side][name]
            tgt[self._dof_idx[side][name]] = np.clip(value, lo, hi)
        self._art[side].set_dof_position_targets(tgt[None])

    def set_claw_mode(self, enabled, side='right'):
        """Physically constrain J1/J4/J9 during task; restore limits before home hand reset."""
        art = self._art[side]
        names = list(FROZEN)
        ids = [self._dof_idx[side][n] for n in names]
        if enabled:
            actual = self._dof_read(side, names)
            target = np.array([FROZEN[n] for n in names])
            if np.max(np.abs(actual-target)) > np.deg2rad(2.):
                raise RuntimeError(f'{side} hand conversion did not reach frozen targets: '
                                   f'actual_deg={np.degrees(actual).tolist()}, target_deg={np.degrees(target).tolist()}')
            art.set_dof_limits(lower=target[None], upper=target[None], dof_indices=ids)
        else:
            lim = [self.hand_limits[side][n] for n in names]
            art.set_dof_limits(lower=[[r[0] for r in lim]], upper=[[r[1] for r in lim]], dof_indices=ids)
        if side == 'right':
            self._claw_mode = bool(enabled)
        else:
            self._left_claw_mode = bool(enabled)

    def hold_until(self, side, q_des, grip=None, tol=0.04, max_steps=400):
        # Bounded position target; do not integrate error into a blocked joint.
        q_des = np.clip(q_des, [self.jlim[n][0] for n in self.JNAMES],
                       [self.jlim[n][1] for n in self.JNAMES])
        self._targets(side, q_arm=q_des, grip=grip)
        for _ in range(max_steps):
            self.sim.step(render=False)
            if np.max(np.abs(self._dof_read(side, self.JNAMES)-q_des)) < tol:
                break
        return self._dof_read(side, self.JNAMES)

    def _dof_read(self, side, names):
        p = np.asarray(self._art[side].get_dof_positions().numpy()[0], dtype=np.float32)
        idx = self._dof_idx[side]
        return np.array([p[idx[n]] if n in idx else 0.0 for n in names], dtype=np.float32)

    def _set_drive(self, side, q):
        self._targets(side, q_arm=q)

    def _set_gripper(self, side, g):
        g = float(np.clip(g, 0.0, 1.0))
        self._targets(side, grip=g)
        return g

    # ---------- API ----------
    def reset(self, randomize=False, seed=None, pose_override=None):
        rng = np.random.default_rng(seed)
        self._claw_mode = False
        self._left_claw_mode = False
        self.sim.stop()
        # 胡萝卜/托盘位姿（stop 状态下直写，play 时重新解析读取）
        from isaac.task_geometry import sample_layout, horizontal_carrot_rotation
        layout=sample_layout(CFG,randomize,seed,pose_override)
        R,axis=horizontal_carrot_rotation(self._carrot_mesh_local.vertices,layout['carrot_yaw_deg'])
        z=CFG['table']['top_z_m']+.0005-(self._carrot_mesh_local.vertices@R.T)[:,2].min()
        world_vertices=self._carrot_mesh_local.vertices@R.T+[*layout['carrot_xy_m'],z]
        table_c=np.asarray(CFG['table']['center_m'][:2]);table_half=np.asarray(CFG['table']['size_m'][:2])/2
        lo=world_vertices[:,:2].min(0);hi=world_vertices[:,:2].max(0)
        if lo[0]<.02 or np.any(lo<table_c-table_half+.02) or np.any(hi>table_c+table_half-.02):
            raise ValueError('Complete carrot mesh is not safely within right half tabletop')
        self._set_xform(self.carrot_prim,[*layout['carrot_xy_m'],z],self.Rotation.from_matrix(R).as_euler('xyz'))
        self._set_xform(self.tray_prim,[*layout['tray_xy_m'],CFG['table']['top_z_m']+.05],[0,0,0])
        self.episode_parameters={**layout,'carrot_spawn_z_m':float(z),'carrot_rotation':R.tolist(),
                                 'carrot_axis_local':axis.tolist()}
        self.sim.play()
        self._init_views()   # tensor 视图（stop/play 后重建）
        for side in ('right', 'left'):
            art = self._art[side]
            n = art.num_dofs
            art.set_dof_positions(np.zeros((1, n), dtype=np.float32))
            art.set_dof_velocities(np.zeros((1, n), dtype=np.float32))
            self._targets(side, q_arm=np.zeros(6), grip=0.0)
        self._grip = 0.0
        self._claw_mode = False
        self._success_hold = 0
        self._ik_state = {s: np.zeros(6) for s in ('right', 'left')}
        for _ in range(60):
            self.sim.step(render=False)
        return self.get_obs(render=self._requested_render)

    def _solve_flange_ik(self, target, q0, *, max_nfev=40, rotation_weight=0.4, side='right',
                         max_joint_step=None, diagnostics=None):
        from isaac.piperx_ik import solve_flange
        return solve_flange(lambda q: self._fk_flange(side,q), target,q0,
                            [self.jlim[j] for j in self.JNAMES],
                            max_nfev=max_nfev, rotation_weight=rotation_weight,
                            max_joint_step=max_joint_step, diagnostics=diagnostics)

    def _apply_cartesian_delta(self, action, flange=None, *, side='right'):
        action = np.asarray(action, dtype=float)
        if action.shape != (7,) or not np.isfinite(action).all():
            raise ValueError('Action must contain seven finite values')
        action = action.copy()
        action[:3] = np.clip(action[:3], -.012, .012)
        action[3:6] = np.clip(action[3:6], -.08, .08)
        action[6] = np.clip(action[6], 0., 1.)
        dpos, drot, grip = action[:3], action[3:6], float(action[6])
        # IK：末端位姿增量 -> 关节目标（warm start）
        q0 = self._dof_read(side, self.JNAMES).astype(float)
        if flange is None:
            lo, hi = np.asarray([self.jlim[j] for j in self.JNAMES]).T
            flange = self._fk_flange(side, np.clip(q0, lo + 1e-7, hi - 1e-7))
        Tt = flange.copy()
        Tt[:3, 3] += dpos
        R = self.Rotation.from_euler('xyz', drot).as_matrix()
        Tt[:3, :3] = R @ Tt[:3, :3]
        diagnostic = {}
        target = self._solve_flange_ik(Tt, q0, side=side,
            max_joint_step=getattr(self, '_teleop_joint_step', None), diagnostics=diagnostic)
        if not hasattr(self, '_ik_diagnostics'):
            self._ik_diagnostics = {}
        self._ik_diagnostics[side] = diagnostic
        self._ik_state[side] = target
        self._targets(side, q_arm=target, grip=grip)
        if side == 'right':
            self._grip = grip
        return target

    def step(self, action, render=True):
        target = self._apply_cartesian_delta(action)
        for _ in range(self.PHYS_STEPS_PER_ACTION):
            self.sim.step(render=False)
        obs = self.get_obs(render=render)
        info = {'flange': self._fk_flange('right', target)[:3, 3].tolist(), 'grip': self._grip}
        self._success_hold = self._success_hold + 1 if self.success() else 0
        done = self._success_hold >= 12
        info.update(success=done, inside_tray=self.success())
        return obs, float(done), done, info

    def get_obs(self, render=True):
        """qpos=真实物理 DOF（6 臂关节 + 夹爪指令），flange=真实关节角的 FK"""
        rgb = self._render() if render else None
        q = self._dof_read('right', self.JNAMES)
        return {'head': rgb,
                'hand_qpos': self.hand_positions(),
                'qpos': np.concatenate([q, [getattr(self, '_grip', 0.0)]]).astype(np.float32),
                'flange': self._fk_flange('right', q)[:3, 3].astype(np.float32)}

    def carrot_pos(self):
        return np.asarray(self._rb['carrot'].get_world_poses()[0].numpy())[0].copy()

    def carrot_pose(self):
        return tuple(np.asarray(value.numpy())[0].copy() for value in self._rb['carrot'].get_world_poses())

    def reset_carrot(self, position, orientation):
        """Between-episode scene reset only; never used to simulate a grasp."""
        position, orientation = np.asarray(position,dtype=float), np.asarray(orientation,dtype=float)
        if (position.shape != (3,) or orientation.shape != (4,)
                or not np.isfinite(position).all() or not np.isfinite(orientation).all()
                or np.linalg.norm(orientation) < 1e-8):
            raise ValueError('Carrot reset requires a finite position and quaternion')
        body = self._rb['carrot']
        body.set_world_poses(position[None], (orientation/np.linalg.norm(orientation))[None])
        zeros = np.zeros((1,3),dtype=np.float32)
        body.set_velocities(linear_velocities=zeros, angular_velocities=zeros)
        self._success_hold = 0

    def success(self):
        # Check occupied mesh vertices against the actual cavity with contact tolerance.
        pos, quat = self._rb['carrot'].get_world_poses()
        cp = np.asarray(pos.numpy())[0]
        q = np.asarray(quat.numpy())[0]
        R = self.Rotation.from_quat(q[[1, 2, 3, 0]]).as_matrix()
        from isaac.task_geometry import tray_containment
        inside,_=tray_containment(self._carrot_mesh_local.vertices,cp,R,
                                  self._wpos_mat(self.tray_prim),self.tray_size)
        return inside

    def close(self, exit_code=0):
        import inspect
        sys.stdout.flush()
        sys.stderr.flush()
        if 'exit_code' in inspect.signature(self.app.close).parameters:
            self.app.close(exit_code=exit_code)
        else:
            # 5.1 fast shutdown always exits zero, and graceful extension teardown
            # can hang in physics-only mode. Preserve failure status explicitly.
            if exit_code:
                os._exit(int(exit_code))
            self.app.close()
