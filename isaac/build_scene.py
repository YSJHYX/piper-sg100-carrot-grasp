"""Isaac Sim 双 PiperX 场景构建 v3 —— FK 直写位姿（确定性，不依赖物理求解）

从 config/scene_dual.json 移植：双臂连杆位姿用仓库 piperx_fk 计算后直写 USD，
与 CPU 预览完全一致。输出 isaac/assets/scene_dual.usd + head/wrist 渲染验证。
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument('--gui', action='store_true', help='Keep the built static scene open in Isaac Sim')
parser.add_argument('--skip-render', action='store_true', help='Skip head/wrist image validation')
parser.add_argument('--output-dir', type=Path, default=Path(__file__).resolve().parents[1] / 'outputs/static_preview')
args = parser.parse_args()
args.output_dir.mkdir(parents=True, exist_ok=True)

from isaacsim import SimulationApp
app = SimulationApp({"headless": not args.gui})

import omni.usd
import trimesh
from scipy.spatial.transform import Rotation
from pxr import Usd, UsdGeom, UsdLux, Gf, UsdShade, Sdf

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
CFG = json.loads((ROOT / 'config/scene_dual.json').read_text())
URDF_DIR = ROOT / 'assets/local/piperx/src/piper_mjlab/assets/agilex_piper_x'
ASSET_DIR = ROOT / 'isaac' / 'assets'
ASSET_DIR.mkdir(parents=True, exist_ok=True)

sys.path.insert(0, str(ROOT / 'scripts'))
from geometry import transform
from geometry import hand_fk
from geometry_dual import piperx_fk  # noqa: E402

SG100_DIRS = {'right': ROOT / 'assets/local/sg100/right',
              'left': ROOT / 'assets/local/sg100/left'}
SPACER_H = 0.04  # 短转接法兰（原 80.87mm 为带后伸件时代设计，底座已切平故缩短）
# 安装旋转：绕法兰 Z 转 180°——手指保持沿法兰 Z 朝世界 +Y（朝前），掌面翻转向下，臂关节保持零位
R_MOUNT = np.eye(4); R_MOUNT[:3, :3] = np.diag([-1.0, -1.0, 1.0])  # Rz(180): 手指沿法兰Z朝前，掌面翻转向下
T_FLANGE_HAND = R_MOUNT @ transform([0, 0, SPACER_H], [0, 0, 0])

F = np.diag([1.0, -1.0, -1.0, 1.0])  # 光学(+Z前) -> USD相机(-Z前)

def repo_transform(xyz, rpy):
    return transform(xyz, rpy)  # 与仓库 geometry.transform 一致

def set_xform(prim, T):
    x = UsdGeom.Xformable(prim)
    x.ClearXformOpOrder()
    x.AddTranslateOp().Set(Gf.Vec3d(*[float(v) for v in T[:3, 3]]))
    q = Rotation.from_matrix(T[:3, :3]).as_quat()
    x.AddOrientOp().Set(Gf.Quatf(float(q[3]), Gf.Vec3f(*[float(v) for v in q[:3]])))

def make_material(stage, name, rgb, roughness=0.6, metalness=0.0):
    mat = UsdShade.Material.Define(stage, f'/World/Looks/{name}')
    shader = UsdShade.Shader.Define(stage, f'/World/Looks/{name}/shader')
    shader.CreateIdAttr("UsdPreviewSurface")
    shader.CreateInput("diffuseColor", Sdf.ValueTypeNames.Color3f).Set(Gf.Vec3f(*rgb))
    shader.CreateInput("roughness", Sdf.ValueTypeNames.Float).Set(roughness)
    if metalness:
        shader.CreateInput("metallic", Sdf.ValueTypeNames.Float).Set(metalness)
    mat.CreateSurfaceOutput().ConnectToSource(shader.ConnectableAPI(), "outputs:out")
    return mat

def planar_uv(mesh, scale=1.0):
    """按三角形主法线方向投影生成 face-varying 平面 UV"""
    tri, n = mesh.triangles, mesh.face_normals
    ax = np.abs(n).argmax(1)
    uv = np.zeros((len(mesh.faces), 3, 2))
    for a in range(3):
        m = ax == a
        if not m.any():
            continue
        o1, o2 = [i for i in range(3) if i != a]
        uv[m, :, 0] = tri[m][:, :, o1]
        uv[m, :, 1] = tri[m][:, :, o2]
    lo, hi = uv.reshape(-1, 2).min(0), uv.reshape(-1, 2).max(0)
    return (uv - lo) / np.maximum(hi - lo, 1e-9) * scale

def make_textured_material(stage, name, tex_path, roughness=0.7):
    mat = UsdShade.Material.Define(stage, f'/World/Looks/{name}')
    shader = UsdShade.Shader.Define(stage, f'/World/Looks/{name}/shader')
    shader.CreateIdAttr('UsdPreviewSurface')
    uvx = UsdShade.Shader.Define(stage, f'/World/Looks/{name}/uvx')
    uvx.CreateIdAttr('UsdUVTexture')
    uvx.CreateInput('file', Sdf.ValueTypeNames.Asset).Set(Sdf.AssetPath(str(tex_path)))
    uvx.CreateInput('sourceColorSpace', Sdf.ValueTypeNames.Token).Set('sRGB')
    uvx.CreateOutput('rgb', Sdf.ValueTypeNames.Float3)
    shader.CreateInput('diffuseColor', Sdf.ValueTypeNames.Color3f).ConnectToSource(
        Sdf.Path(f'/World/Looks/{name}/uvx.outputs:rgb'))
    shader.CreateInput('roughness', Sdf.ValueTypeNames.Float).Set(roughness)
    mat.CreateSurfaceOutput().ConnectToSource(shader.ConnectableAPI(), 'outputs:out')
    return mat

def add_mesh(stage, path, mesh, mat, uv=None):
    m = UsdGeom.Mesh.Define(stage, path)
    m.CreatePointsAttr([Gf.Vec3f(*v) for v in mesh.vertices])
    m.CreateFaceVertexCountsAttr([3] * len(mesh.faces))
    m.CreateFaceVertexIndicesAttr([int(i) for i in mesh.faces.flatten()])
    if uv is not None:
        st = UsdGeom.PrimvarsAPI(m.GetPrim()).CreatePrimvar('st', Sdf.ValueTypeNames.TexCoord2fArray, 'faceVarying')
        st.Set([Gf.Vec2f(*map(float, c)) for tri_u in uv for c in tri_u])
    UsdShade.MaterialBindingAPI(m.GetPrim()).Bind(mat)
    return m

# ---------- 2. 新建场景 ----------
ctx = omni.usd.get_context()
ctx.new_stage()
stage = ctx.get_stage()
UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)
UsdGeom.SetStageMetersPerUnit(stage, 1.0)
stage.DefinePrim('/World', 'Xform')
stage.SetEditTarget(Usd.EditTarget(stage.GetRootLayer()))  # 关键：锁定根layer，否则引用/覆盖会写进session layer而保存丢失

TEX = ROOT / 'assets/textures'
mats = {
    'table':  make_textured_material(stage, 'mat_table', TEX / 'wood_color.jpg', 0.55),
    'box':    make_textured_material(stage, 'mat_box', TEX / 'cardboard_color.jpg', 0.8),
    'carrot': make_material(stage, 'mat_carrot', (0.93, 0.44, 0.12)),
    'arm':    make_material(stage, 'mat_arm', (0.28, 0.36, 0.56), 0.30, 0.5),
    'spacer': make_material(stage, 'mat_spacer', (0.56, 0.42, 0.71), 0.4),
}

# ---------- 3. 桌面 ----------
t = CFG['table']
table = trimesh.creation.box(extents=t['size_m'])
table.apply_translation(t['center_m'])
add_mesh(stage, '/World/Table', table, mats['table'], uv=planar_uv(table, 2.0))

# ---------- 4. 收纳托盘（Sketchfab CC-BY Saandy Storage Tray，带贴图） ----------
b = CFG['box']
tray_scene = trimesh.load(str(ROOT / 'assets/objects/tray_saandy/scene.gltf'), force='scene')
tray_mat = make_textured_material(stage, 'mat_tray', ROOT / 'assets/objects/tray_saandy/textures/lambert1_baseColor.png', 0.5)
lx, ly, lz = b['size_m']
bcx, bcy = b['center_xy_m']
tz = t['top_z_m']
for gname, g in tray_scene.geometry.items():
    mesh = g.copy()
    mesh.apply_transform(trimesh.transformations.rotation_matrix(np.pi / 2, [1, 0, 0]))
    ext = mesh.bounds[1] - mesh.bounds[0]
    mesh.apply_scale([lx / ext[0], ly / ext[1], lz / ext[2]])
    bb = mesh.bounds
    mesh.apply_translation([bcx - (bb[0][0] + bb[1][0]) / 2, bcy - (bb[0][1] + bb[1][1]) / 2, tz - bb[0][2]])
    uvv = np.array(g.visual.uv)[np.array(g.faces)] if getattr(g.visual, 'uv', None) is not None and len(g.visual.uv) == len(g.vertices) else None
    add_mesh(stage, f'/World/Tray/model_{gname[:16]}', mesh, tray_mat, uv=uvv)

# ---------- 5. 胡萝卜 ----------
c = CFG['carrot']
cm = trimesh.load(str(ROOT / 'assets/objects/carrot_ati/scene.gltf'), force='scene').to_mesh()
L = cm.bounds[1][1] - cm.bounds[0][1]
cm.apply_scale(0.22 / L)
ccx, ccy = c['center_xy_m']
cb = cm.bounds
cm.apply_translation([ccx - (cb[0][0] + cb[1][0]) / 2, ccy - (cb[0][1] + cb[1][1]) / 2, t['top_z_m'] - cb[0][2]])
carrot_mat = make_material(stage, 'mat_carrot_solid', (0.90, 0.44, 0.10), 0.62)
add_mesh(stage, '/World/Carrot', cm, carrot_mat)
from isaac.carrot_appearance import apply_carrot_appearance
apply_carrot_appearance(stage)

# ---------- 6. 双臂：STL + FK 直接构建（URDF 转换器会静默丢网格，不可用） ----------
flange_world = {}
for side in ('right', 'left'):
    a = CFG['arms'][side]
    base = repo_transform(a['base_xyz_m'], a['base_rpy_rad'])
    poses, visuals = piperx_fk(URDF_DIR, a['joint_positions_rad'], base)
    arm_vis = [(n, m) for n, m in visuals if 'gripper' not in n]  # 去掉 PiperX 自带夹爪
    for i, (name, mesh) in enumerate(arm_vis):
        add_mesh(stage, f'/World/Arm_{side}/vis_{i}_{name}', mesh, mats['arm'])
    # SG100 手爪（零位张开）：右手用修正版+去后伸底座，左手用 sg100_left.xml（原生无后伸件）
    import xml.etree.ElementTree as ET
    hdir = SG100_DIRS[side]
    hroot = ET.parse(hdir / 'hand.xml').getroot()
    joints = {j.get('name'): 0.0 for j in hroot.iter('joint')}
    hand_poses, hand_vis = hand_fk(hdir, joints, poses['flange_link'] @ T_FLANGE_HAND)
    if side == 'right':
        hand_vis = [(n, m) for n, m in hand_vis if n != 'sg100/base_link']
        base = trimesh.load_mesh(hdir / 'meshes/base_link.STL', process=False)
        # The face slicer preserves the same uncapped cut without importing
        # optional Shapely (older installed trimesh imports it even with cap=False).
        cut_vertices, cut_faces, _ = trimesh.intersections.slice_faces_plane(
            base.vertices, base.faces, np.array([0, 0, 1.0]), np.array([0, 0, 0.0005]))
        base = trimesh.Trimesh(vertices=cut_vertices, faces=cut_faces, process=False)
        from geometry import points as _gpts
        base.vertices = _gpts(hand_poses['base_link'], base.vertices)
        hand_vis.append(('sg100/base_trimmed', base))
    for i, (name, mesh) in enumerate(hand_vis):
        add_mesh(stage, f'/World/Arm_{side}/hand_{i}_{name}', mesh, mats['arm'])
    # 短转接法兰柱：臂法兰 -> SG100 底座（旧单臂场景同款 80.87mm / 半径23mm，紫色临时几何体）
    h = SPACER_H
    spacer = trimesh.creation.cylinder(radius=0.023, height=h, sections=48)
    spacer.apply_transform(poses['flange_link'] @ R_MOUNT @ np.array(
        [[1, 0, 0, 0], [0, 1, 0, 0], [0, 0, 1, h / 2], [0, 0, 0, 1]], dtype=float))
    add_mesh(stage, f'/World/Arm_{side}/spacer', spacer, mats['spacer'])
    flange_world[side] = poses['flange_link']
    print(f'{side} 臂: {len(arm_vis)} 臂网格 + {len(hand_vis)} SG100 网格, 法兰 {np.round(poses["flange_link"][:3, 3], 4)}')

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

# ---------- 8. 灯光 + 地面（showcase 验证过的亮度组合） ----------
gm = trimesh.creation.box(extents=[6.0, 6.0, 0.02]); gm.apply_translation([0, 0, -0.02])
gmesh = UsdGeom.Mesh.Define(stage, '/World/GroundPlane')
gmesh.CreatePointsAttr([Gf.Vec3f(*v) for v in gm.vertices])
gmesh.CreateFaceVertexCountsAttr([3] * len(gm.faces))
gmesh.CreateFaceVertexIndicesAttr([int(i) for i in gm.faces.flatten()])
gmat = UsdShade.Material.Define(stage, '/World/Looks/mat_ground')
gsh = UsdShade.Shader.Define(stage, '/World/Looks/mat_ground/shader')
gsh.CreateIdAttr('UsdPreviewSurface')
gsh.CreateInput('diffuseColor', Sdf.ValueTypeNames.Color3f).Set(Gf.Vec3f(0.38, 0.40, 0.42))
gmat.CreateSurfaceOutput().ConnectToSource(gsh.ConnectableAPI(), 'outputs:out')
UsdShade.MaterialBindingAPI(gmesh.GetPrim()).Bind(gmat)
UsdLux.DomeLight.Define(stage, '/World/Dome').CreateIntensityAttr(350)
sun = UsdLux.DistantLight.Define(stage, '/World/Sun')
sun.CreateIntensityAttr(450)
sun.AddRotateXYZOp().Set((-35, 0, -20))

# ---------- 9. 保存 ----------
for _ in range(4):
    app.update()
ctx.save_as_stage(str(ASSET_DIR / 'scene_dual.usd'))
print('USD 已保存')
check = Usd.Stage.Open(str(ASSET_DIR / 'scene_dual.usd'), load=Usd.Stage.LoadAll)
arm_meshes = sum(1 for q in check.Traverse() if q.GetTypeName() == 'Mesh' and '/Arm_' in str(q.GetPath()))
total_meshes = sum(1 for q in check.Traverse() if q.GetTypeName() == 'Mesh')
print(f'保存验证: 总Mesh={total_meshes} 臂Mesh={arm_meshes}')
assert arm_meshes > 10, '臂引用在保存后丢失!'

# ---------- 10. 渲染验证 ----------
if args.gui:
    from isaacsim.core.utils.viewports import set_camera_view
    set_camera_view(eye=[1.4, 1.6, 1.7], target=[0, 0, 0.8])
    print('STATIC_SCENE_GUI_READY', flush=True)
    while app.is_running():
        app.update()
    app.close()
    sys.exit(0)
if args.skip_render:
    app.close()
    sys.exit(0)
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
    Image.fromarray(data).save(args.output_dir / f'scene_{name}.png')
    a = data.astype(float)
    orange = (((a[..., 0] > a[..., 2] + 25) & (a[..., 0] > 70)) | ((a[..., 1] > a[..., 2] + 15) & (a[..., 1] > 60))).mean()
    cool = ((a[..., 2] > a[..., 0] + 10) & (a[..., 2] > 80)).mean()
    print(f'{name}: std={a.std():.1f} 橙色比例={orange:.4f} 冷色比例={cool:.4f}')
    results[name] = (a.std(), orange, cool)
    ann.detach(rp)
    rp.destroy()

assert results['head'][0] > 10, 'head 空白'
assert results['head'][1] > 0.002, 'head 未看到胡萝卜'
# 零位姿态下 SG100 手指垂在相机视线前，只能透指缝看到萝卜；预抓取位才全视野
assert results['wrist_r'][1] > 0.0008, 'wrist 画面异常'
print('SCENE_OK')
app.close()
