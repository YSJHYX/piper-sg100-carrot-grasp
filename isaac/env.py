"""PiperVLA gym 风格环境（Isaac Sim 6.2 + Newton 物理）

用法:
    from isaac.env import PiperVLAEnv
    env = PiperVLAEnv()
    obs = env.reset(randomize=True)
    obs, rew, done, info = env.step(action_7d)

动作: [dx,dy,dz, droll,dpitch,dyaw, gripper] 末端位姿增量(米/弧度) + 夹爪开合[0,1]
观测: dict(head=224x224x3, wrist=224x224x3, qpos=7, flange=6)
qpos = 6 臂关节角 + 1 夹爪指令（0 张开 / 1 捏合）
SG100 手爪挂在法兰 link 下：掌基固定（法兰刚体的一部分），11 个指节为独立
articulation 刚体 + 12 个 RevoluteJoint（URDF 真实限位 + 角度驱动）。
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
        p = ROOT / 'isaac/assets/piperx_right.usd/piper_x/piper_x.usda'
    return p


# 夹爪闭合映射（g=0 全张开全零 -> g=1 捏合）：
# 拇指工作点取自 AVP-SG100 sg100_joint_semantics.yaml 的 FK 审计值
# （INDEX_PINCH: 对掌 79°=1.379rad，外展捏取目标 -30°=-0.524rad），
# 其余手指按语义表方向（j2=掌指弯曲主导，j3=远端(PIP+DIP)/2 半卷）
GRIP_CLOSE = {'thumb_j1': 1.379, 'thumb_j2': -0.524, 'thumb_j3': 0.30,
              'index_j1': -0.55, 'index_j2': 1.80, 'index_j3': 0.60,
              'middle_j1': 1.00, 'middle_j2': 0.50,
              'little_j1': 0.60, 'little_j2': 1.50, 'little_j3': 0.50}
HAND_JOINTS = list(GRIP_CLOSE)


class PiperVLAEnv:
    CTRL_HZ = 25.0
    PHYS_STEPS_PER_ACTION = 10  # 240Hz 物理 / 25Hz 控制
    JNAMES = [f'joint{i}' for i in range(1, 7)]

    def __init__(self, render_res=(224, 224), render=True):
        import xml.etree.ElementTree as ET
        root = ET.parse(URDF_DIR / "piper_x.urdf").getroot()
        self.jlim = {j.get("name"): (float(j.find("limit").get("lower")),
                                     float(j.find("limit").get("upper")))
                     for j in root.findall("joint") if j.find("limit") is not None and j.get("name") in self.JNAMES}
        print("关节限位:", {k: tuple(round(v, 2) for v in lim) for k, lim in self.jlim.items()})
        self._boot_sim()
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
        cfg = {"headless": True}
        # 570.x 驱动：RTX 要求 580+，跳过版本校验才能建渲染器。
        # 仅显式设 ISAAC_RTX_BYPASS_DRIVER_CHECK=1 时启用，好驱动机器不受影响。
        if os.environ.get("ISAAC_RTX_BYPASS_DRIVER_CHECK"):
            cfg["extra_args"] = ["--/rtx/verifyDriverVersion/enabled=false"]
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
        self._simctx_mod = SimulationContext  # noqa: F841（历史引用）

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
        for p in self.Usd.PrimRange(arm):
            if 'gripper' not in p.GetName().lower():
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
        for jname in HAND_JOINTS:
            jp = self.stage.DefinePrim(f"{arm['prim'].GetPath()}/Physics/{jname}")
            for attr, v in (('drive:angular:physics:targetPosition', 0.0),
                            ('drive:angular:physics:stiffness', 300.0),
                            ('drive:angular:physics:damping', 20.0),
                            ('drive:angular:physics:maxForce', 10.0)):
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

    def _set_gripper_OLD_USDATTR(self, side, g):
        """g∈[0,1] 张开->捏合；线性插值到 GRIP_CLOSE 闭合姿态"""
        g = float(np.clip(g, 0.0, 1.0))
        for name, jp in self._hand_joints.get(side, {}).items():
            a = jp.GetAttribute('drive:angular:physics:targetPosition')
            a.Set(float(g * GRIP_CLOSE[name]))
        return g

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
            print('[env] 渲染器不可用（本会话物理-only，obs.head=全零；换 595+ 驱动主机可恢复渲染）')

    def _render(self):
        if getattr(self, '_render_dead', False):
            return np.zeros((self.res[1], self.res[0], 3), dtype=np.uint8)
        for _ in range(self.render_passes):
            self.rep.orchestrator.step(rt_subframes=self.rt_subframes)
            self.app.update()
        data = np.ascontiguousarray(np.array(self.ann_head.get_data())[..., :3])
        if data.size == 0 or not np.isfinite(data.astype(np.float32)).any():
            print('[env] 渲染器运行中失效，降级为物理-only')
            self._render_dead = True
            return np.zeros((self.res[1], self.res[0], 3), dtype=np.uint8)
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
        q = np.array([float(np.clip(v, *self.jlim[k])) for k, v in zip(self.JNAMES, q)])
        j = {k: 0.0 for k in self.JNAMES}
        j.update(dict(zip(self.JNAMES, q)))
        j.update({'gripper_joint1': 0.0, 'gripper_joint2': 0.0})
        base = transform(self._arms[side]['base'], self._arms[side]['rpy'])
        return piperx_fk(URDF_DIR, j, base)['flange_link']

    # ---------- tensor 控制（Isaac 6.2 正统路径：USD 属性直写在 Newton 下不生效）----------
    def _init_views(self):
        from isaacsim.core.experimental.prims import Articulation, RigidPrim
        self._art = {s: Articulation(f'/World/Arm_{s}') for s in ('right', 'left')}
        self._dof_idx = {s: {n: i for i, n in enumerate(self._art[s].dof_names)}
                         for s in ('right', 'left')}
        for s in ('right', 'left'):
            art = self._art[s]
            # 增益走 tensor API（USD 属性直写在 Newton 运行时不生效，默认 0）
            n = art.num_dofs
            k = np.zeros(n, dtype=np.float32)
            d = np.zeros(n, dtype=np.float32)
            k[:] = 4000.0
            d[:] = 400.0
            art.set_dof_gains(k, d)   # force 模式 + 4000/400 有效（800 以下/position 模式目标失效）
        self._rb = {'carrot': RigidPrim(str(self.carrot_prim.GetPath())),
                    'tray': RigidPrim(str(self.tray_prim.GetPath()))}

    def _targets(self, side, q_arm=None, grip=None):
        """写 DOF 位置目标（未提及的 DOF 保持当前目标）"""
        art = self._art[side]
        tgt = np.asarray(art.get_dof_position_targets()[0], dtype=np.float32).copy()
        idx = self._dof_idx[side]
        if q_arm is not None:
            for name, v in zip(self.JNAMES, q_arm):
                tgt[idx[name]] = v
        if grip is not None:
            ovr = getattr(self, 'hand_pose_override', None)  # 夹爪化：外部姿态覆盖（如 J1/J9 冻结）
            for name, v in GRIP_CLOSE.items():
                if name in idx:
                    tgt[idx[name]] = float(ovr[name]) if ovr and name in ovr else float(grip) * v
        art.set_dof_position_targets(tgt[None])

    def hold_until(self, side, q_des, grip=None, tol=0.04, max_steps=400):
        """积分式保持：commanded += 实测误差，消除 force 驱动的稳态重力垂(约0.2rad)"""
        q_des = np.asarray(q_des, dtype=float)
        q_cmd = self._dof_read(side, self.JNAMES).astype(float)
        for _ in range(max_steps):
            q_act = self._dof_read(side, self.JNAMES)
            err = q_des - q_act
            q_cmd = np.clip(q_cmd + 0.6 * err, -np.inf, np.inf)
            for name, v in zip(self.JNAMES, q_cmd):
                lo, hi = self.jlim[name]
                pass  # q_cmd 可能超限，交由求解器限位
            self._targets(side, q_arm=q_cmd, grip=grip)
            for _ in range(5):
                self.sim.step()
            if np.abs(self._dof_read(side, self.JNAMES) - q_des).max() < tol:
                break
        return self._dof_read(side, self.JNAMES)

    def _dof_read(self, side, names):
        p = np.asarray(self._art[side].get_dof_positions()[0], dtype=np.float32)
        idx = self._dof_idx[side]
        return np.array([p[idx[n]] if n in idx else 0.0 for n in names], dtype=np.float32)

    def _set_drive(self, side, q):
        self._targets(side, q_arm=q)

    def _set_gripper(self, side, g):
        g = float(np.clip(g, 0.0, 1.0))
        self._targets(side, grip=g)
        return g

    # ---------- API ----------
    def reset(self, randomize=False, seed=None):
        rng = np.random.default_rng(seed)
        self.sim.stop()
        # 胡萝卜/托盘位姿（stop 状态下直写，play 时重新解析读取）
        c = CFG['carrot']['center_xy_m']
        if randomize:
            cx = c[0] + rng.uniform(-0.05, 0.05)
            cy = c[1] + rng.uniform(-0.05, 0.05)
            yaw = rng.uniform(0, 2 * np.pi)
        else:
            cx, cy, yaw = c[0], c[1], CFG['carrot'].get('yaw_rad', 1.5708)
        z = CFG['table']['top_z_m'] + 0.03
        self._set_xform(self.carrot_prim, [cx, cy, z], [np.pi / 2, 0, yaw - np.pi / 2])
        b = CFG['box']['center_xy_m']
        tx = b[0] + (rng.uniform(-0.02, 0.02) if randomize else 0)
        ty = b[1] + (rng.uniform(-0.02, 0.02) if randomize else 0)
        self._set_xform(self.tray_prim, [tx, ty, CFG['table']['top_z_m'] + 0.05], [0, 0, 0])
        self.sim.play()
        self._init_views()   # tensor 视图（stop/play 后重建）
        for side in ('right', 'left'):
            art = self._art[side]
            n = art.num_dofs
            art.set_dof_positions(np.zeros((1, n), dtype=np.float32))
            art.set_dof_velocities(np.zeros((1, n), dtype=np.float32))
            self._targets(side, q_arm=np.zeros(6), grip=0.0)
        self._grip = 0.0
        self._ik_state = {s: np.zeros(6) for s in ('right', 'left')}
        for _ in range(60):
            self.sim.step()
        return self.get_obs()

    def step(self, action, render=True):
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
        self._targets('right', q_arm=sol.x, grip=grip)
        self._grip = float(np.clip(grip, 0.0, 1.0))
        for _ in range(self.PHYS_STEPS_PER_ACTION):
            self.sim.step()
        obs = self.get_obs(render=render)
        info = {'flange': self._fk_flange('right', sol.x)[:3, 3].tolist(), 'grip': self._grip}
        return obs, 0.0, self.success(), info

    def get_obs(self, render=True):
        """qpos=真实物理 DOF（6 臂关节 + 夹爪指令），flange=真实关节角的 FK"""
        rgb = self._render() if render else None
        q = self._dof_read('right', self.JNAMES)
        return {'head': rgb,
                'qpos': np.concatenate([q, [getattr(self, '_grip', 0.0)]]).astype(np.float32),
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
