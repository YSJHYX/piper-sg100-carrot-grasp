"""Isaac Sim 双 PiperX 场景构建 v3 —— FK 直写位姿（确定性，不依赖物理求解）

从 config/scene_dual.json 移植：双臂连杆位姿用仓库 piperx_fk 计算后直写 USD，
与 CPU 预览完全一致。输出 isaac/assets/scene_dual.usd + head/wrist 渲染验证。
"""
import json
import sys
from pathlib import Path

import numpy as np

from isaacsim import SimulationApp
app = SimulationApp({"headless": True})

import omni.usd
import trimesh
from scipy.spatial.transform import Rotation
from pxr import Usd, UsdGeom, UsdLux, Gf, UsdShade, Sdf

ROOT = Path(__file__).resolve().parents[1]
CFG = json.loads((ROOT / 'config/scene_dual.json').read_text())
URDF_DIR = ROOT / 'assets/local/piperx/src/piper_mjlab/assets/agilex_piper_x'
ASSET_DIR = ROOT / 'isaac' / 'assets'
ASSET_DIR.mkdir(parents=True, exist_ok=True)
ARM_USD = ASSET_DIR / 'piperx_right.usd'

sys.path.insert(0, str(ROOT / 'scripts'))
from geometry import transform
from geometry_dual import piperx_fk  # noqa: E402

F = np.diag([1.0, -1.0, -1.0, 1.0])  # 光学(+Z前) -> USD相机(-Z前)

def repo_transform(xyz, rpy):
    return transform(xyz, rpy)  # 与仓库 geometry.transform 一致

def set_xform(prim, T):
    x = UsdGeom.Xformable(prim)
    x.ClearXformOpOrder()
    x.AddTranslateOp().Set(Gf.Vec3d(*[float(v) for v in T[:3, 3]]))
    q = Rotation.from_matrix(T[:3, :3]).as_quat()
    x.AddOrientOp().Set(Gf.Quatf(float(q[3]), Gf.Vec3f(*[float(v) for v in q[:3]])))

def make_material(stage, name, rgb, roughness=0.6):
    mat = UsdShade.Material.Define(stage, f'/World/Looks/{name}')
    shader = UsdShade.Shader.Define(stage, f'/World/Looks/{name}/shader')
    shader.CreateIdAttr("UsdPreviewSurface")
    shader.CreateInput("diffuseColor", Sdf.ValueTypeNames.Color3f).Set(Gf.Vec3f(*rgb))
    shader.CreateInput("roughness", Sdf.ValueTypeNames.Float).Set(roughness)
    mat.CreateSurfaceOutput().ConnectToSource(shader.ConnectableAPI(), "outputs:out")
    return mat

def add_mesh(stage, path, mesh, mat):
    m = UsdGeom.Mesh.Define(stage, path)
    m.CreatePointsAttr([Gf.Vec3f(*v) for v in mesh.vertices])
    m.CreateFaceVertexCountsAttr([3] * len(mesh.faces))
    m.CreateFaceVertexIndicesAttr([int(i) for i in mesh.faces.flatten()])
    UsdShade.MaterialBindingAPI(m.GetPrim()).Bind(mat)
    return m

# ---------- 1. URDF -> USD（缓存） ----------
if not (ARM_USD.is_dir() or ARM_USD.exists()):
    from isaacsim.asset.importer.urdf import URDFImporter, URDFImporterConfig
    cfg = URDFImporterConfig()
    cfg.urdf_path = str(URDF_DIR / 'piper_x.urdf')
    cfg.usd_path = str(ARM_USD)
    cfg.fix_base = True
    cfg.merge_fixed_joints = False
    URDFImporter().import_urdf(cfg)
if ARM_USD.is_dir():
    ARM_USD = next(ARM_USD.rglob('*.usda'))
print('USD:', ARM_USD)

# ---------- 2. 新建场景 ----------
ctx = omni.usd.get_context()
ctx.new_stage()
stage = ctx.get_stage()
UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)
UsdGeom.SetStageMetersPerUnit(stage, 1.0)
stage.DefinePrim('/World', 'Xform')

mats = {
    'table':  make_material(stage, 'mat_table', (0.72, 0.68, 0.60)),
    'box':    make_material(stage, 'mat_box', (0.55, 0.60, 0.66)),
    'carrot': make_material(stage, 'mat_carrot', (0.93, 0.44, 0.12)),
    'arm':    make_material(stage, 'mat_arm', (0.55, 0.60, 0.68), 0.35),
}

# ---------- 3. 桌面 ----------
t = CFG['table']
table = trimesh.creation.box(extents=t['size_m'])
table.apply_translation(t['center_m'])
add_mesh(stage, '/World/Table', table, mats['table'])

# ---------- 4. 开口收纳盒 ----------
b = CFG['box']
cx, cy = b['center_xy_m']; lx, ly, lz = b['size_m']; wt = b['wall_thickness_m']
tz = t['top_z_m']
floor = trimesh.creation.box(extents=[lx, ly, wt]); floor.apply_translation([cx, cy, tz + wt / 2])
add_mesh(stage, '/World/Box/floor', floor, mats['box'])
for axis in (0, 1):
    L = lx if axis == 0 else ly
    for i, sign in enumerate((-1, 1)):
        wall = trimesh.creation.box(extents=[L - 2 * wt if axis == 0 else wt,
                                             wt if axis == 0 else L - 2 * wt, lz])
        c = [cx, cy]; c[1 - axis] += sign * (L / 2 - wt / 2)
        wall.apply_translation([c[0], c[1], tz + lz / 2])
        add_mesh(stage, f'/World/Box/wall_{axis}_{i}', wall, mats['box'])

# ---------- 5. 胡萝卜 ----------
c = CFG['carrot']
carrot = trimesh.creation.capsule(radius=c['base_radius_m'],
                                  height=max(0.01, c['length_m'] - 2 * c['base_radius_m']),
                                  count=[32, 16])
carrot.apply_transform(trimesh.transformations.rotation_matrix(-np.pi / 2, [1, 0, 0]))
carrot.apply_translation([c['center_xy_m'][0], c['center_xy_m'][1],
                          tz + c['length_m'] / 2])
add_mesh(stage, '/World/Carrot', carrot, mats['carrot'])

# ---------- 6. 双臂：FK 直写连杆位姿 ----------
flange_world = {}
for side in ('right', 'left'):
    a = CFG['arms'][side]
    base = repo_transform(a['base_xyz_m'], a['base_rpy_rad'])
    poses, _ = piperx_fk(URDF_DIR, a['joint_positions_rad'], base)
    prim = stage.DefinePrim(f'/World/Arm_{side}', 'Xform')
    prim.GetReferences().AddReference(str(ARM_USD))
    set_xform(prim, base)
    try:
        prim.GetVariantSets().GetVariantSet('Physics').SetVariantSelection('physx')
    except Exception as e:
        print(f'{side} variant 跳过:', e)
    # 材质绑定（URDF 无材质）
    for p in stage.Traverse():
        s = str(p.GetPath())
        if s.startswith(f'/World/Arm_{side}/') and p.GetTypeName() == 'Mesh':
            if not UsdShade.MaterialBindingAPI(p).GetDirectBinding().GetMaterial():
                UsdShade.MaterialBindingAPI(p).Bind(mats['arm'])
    # 连杆局部变换 = inv(父世界) @ 子世界（父为 Arm prim 时用 base）
    nset = 0
    for p in stage.Traverse():
        s = str(p.GetPath())
        if not s.startswith(f'/World/Arm_{side}/') or p.GetName() not in poses:
            continue
        name = p.GetName()
        parent = p.GetParent()
        pname = parent.GetName()
        if pname in poses:
            parent_world = poses[pname]
        else:  # 顶层链接的父是 Arm prim / world 链接
            parent_world = base if name == 'base_link' else poses.get('world', base)
        set_xform(p, np.linalg.inv(parent_world) @ poses[name])
        nset += 1
    flange_world[side] = poses['flange_link']
    print(f'{side} 臂 FK 直写 {nset} 个连杆位姿; 法兰 {np.round(poses["flange_link"][:3, 3], 4)}')

# ---------- 7. 相机 ----------
cams = CFG['observation_cameras']
head = UsdGeom.Camera.Define(stage, '/World/Cam_head')
set_xform(head.GetPrim(), repo_transform(cams['head']['xyz_m'], cams['head']['rpy_rad']) @ F)
wr = cams['wrist_right']
wrist = UsdGeom.Camera.Define(stage, '/World/Cam_wrist_r')
set_xform(wrist.GetPrim(), flange_world['right'] @ repo_transform(wr['xyz_m'], wr['rpy_rad']) @ F)
for cam, key in ((head, 'head'), (wrist, 'wrist_right')):
    spec = cams[key]
    cam.CreateHorizontalApertureAttr().Set(
        2 * np.tan(np.deg2rad(spec['horizontal_fov_deg']) / 2) * 20.955)
    cam.CreateClippingRangeAttr().Set(Gf.Vec2f(0.01, 3.0))

# ---------- 8. 灯光 ----------
UsdLux.DomeLight.Define(stage, '/World/Dome').CreateIntensityAttr(1500)
sun = UsdLux.DistantLight.Define(stage, '/World/Sun')
sun.CreateIntensityAttr(600)
sun.AddRotateXYZOp().Set((-35, 0, -20))

# ---------- 9. 保存 ----------
for _ in range(4):
    app.update()
ctx.save_as_stage(str(ASSET_DIR / 'scene_dual.usd'))
print('USD 已保存')

# ---------- 10. 渲染验证 ----------
import omni.replicator.core as rep
from PIL import Image
results = {}
for name, cam_path, res in (('head', '/World/Cam_head', (1280, 960)),
                            ('wrist_r', '/World/Cam_wrist_r', (1280, 960))):
    rp = rep.create.render_product(cam_path, res)
    ann = rep.AnnotatorRegistry.get_annotator('rgb')
    ann.attach(rp)
    for _ in range(4):
        rep.orchestrator.step(rt_subframes=24)
        app.update()
    data = np.array(ann.get_data())[..., :3]
    Image.fromarray(data).save(f'/root/autodl-tmp/scene_{name}.png')
    a = data.astype(float)
    orange = ((a[..., 0] > a[..., 2] + 40) & (a[..., 0] > 120)).mean()
    cool = ((a[..., 2] > a[..., 0] + 10) & (a[..., 2] > 80)).mean()
    print(f'{name}: std={a.std():.1f} 橙色比例={orange:.4f} 冷色比例={cool:.4f}')
    results[name] = (a.std(), orange, cool)
    ann.detach(rp)
    rp.destroy()

assert results['head'][0] > 10, 'head 空白'
assert results['head'][1] > 0.002, 'head 未看到胡萝卜'
assert results['wrist_r'][1] > 0.002, 'wrist 未看到胡萝卜'
print('SCENE_OK')
app.close()
