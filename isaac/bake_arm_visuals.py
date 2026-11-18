"""把 PiperX 臂连杆视觉 STL 烘焙进臂 USD（修复 URDF 转换器静默丢视觉网格）。

背景：URDFImporter 产物（payloads/robot.usda、base.usda）0 个视觉 Mesh，
build_scene.py 用 STL+FK 直写绕过；物理 env 需要网格挂在 articulation link
scope 下才能跟随关节运动，故直接烘进 physics.usda —— physx variant 经
subLayer 组合 physics.usda，两种 variant 均可见。视觉网格不加 CollisionAPI，
材质同 build_scene 的 mat_arm。body scope 携带 URDF 关节原点变换（base.usda
实测：link2 scope orient=关节 rpy、translate=关节 xyz），故视觉网格直接用
URDF <visual><origin> 摆放。

用法（venv 普通 python，无需 Isaac）：
    /root/autodl-tmp/env_isaaclab/bin/python isaac/bake_arm_visuals.py
"""
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np
import trimesh
from pxr import Sdf, Usd, UsdGeom, UsdShade, Gf
from scipy.spatial.transform import Rotation

ROOT = Path(__file__).resolve().parents[1]
URDF = ROOT / 'assets/local/piperx/src/piper_mjlab/assets/agilex_piper_x/piper_x.urdf'
PKG = {'right': ROOT / 'isaac/assets/piperx_right.usd',
       'left': ROOT / 'isaac/assets/piperx_left.usd'}
BASE = '/piper_x/Geometry/world/base_link'
CHAIN = ['base_link', 'link1', 'link2', 'link3', 'link4', 'link5', 'link6', 'flange_link']


def quatf(R):
    q = Rotation.from_matrix(R).as_quat()  # xyzw
    return Gf.Quatf(float(q[3]), Gf.Vec3f(*map(float, q[:3])))


def urdf_visuals():
    root = ET.parse(URDF).getroot()
    out = {}
    for link in root.findall('link'):
        name = link.get('name')
        if name not in CHAIN:
            continue
        vis = []
        for v in link.findall('visual'):
            o = v.find('origin')
            xyz = np.zeros(3)
            rpy = np.zeros(3)
            if o is not None:
                if o.get('xyz'):
                    xyz = np.array([float(t) for t in o.get('xyz').split()])
                if o.get('rpy'):
                    rpy = np.array([float(t) for t in o.get('rpy').split()])
            mesh = v.find('geometry/mesh')
            if mesh is None:
                continue
            vis.append({'file': mesh.get('filename'), 'xyz': xyz,
                        'R': Rotation.from_euler('xyz', rpy).as_matrix()})
        out[name] = vis
    return out


def mesh_path(fname):
    p = URDF.parent / fname
    if not p.exists():
        p = URDF.parent / 'meshes' / Path(fname).name
    assert p.exists(), f'找不到网格文件 {fname}'
    return p


def scope_path(link):
    i = CHAIN.index(link)
    if i == 0:
        return BASE
    return BASE + '/' + '/'.join(CHAIN[1:i + 1])


def bake(side):
    phys = PKG[side] / 'piper_x' / 'payloads' / 'Physics' / 'physics.usda'
    stage = Usd.Stage.Open(str(phys))
    vis = urdf_visuals()

    # 已烘过则跳过（幂等）：找任一 visual_ prim
    if stage.GetPrimAtPath(f'{scope_path("flange_link")}/visual_0').IsValid():
        print(f'{side}: 已有视觉网格，跳过')
        return

    mat = UsdShade.Material.Define(stage, '/piper_x/Looks/mat_arm')
    sh = UsdShade.Shader.Define(stage, '/piper_x/Looks/mat_arm/shader')
    sh.CreateIdAttr('UsdPreviewSurface')
    sh.CreateInput('diffuseColor', Sdf.ValueTypeNames.Color3f).Set(Gf.Vec3f(0.28, 0.36, 0.56))
    sh.CreateInput('roughness', Sdf.ValueTypeNames.Float).Set(0.30)
    sh.CreateInput('metallic', Sdf.ValueTypeNames.Float).Set(0.5)
    mat.CreateSurfaceOutput().ConnectToSource(sh.ConnectableAPI(), 'outputs:out')

    n = 0
    for link in CHAIN:
        scope = stage.GetPrimAtPath(scope_path(link))
        assert scope.IsValid(), f'{side}: 找不到 link scope {scope_path(link)}'
        for k, v in enumerate(vis.get(link, [])):
            mesh = trimesh.load_mesh(str(mesh_path(v['file'])), process=False)
            m = UsdGeom.Mesh.Define(stage, f'{scope.GetPath()}/visual_{k}')
            m.CreatePointsAttr([Gf.Vec3f(*map(float, p)) for p in mesh.vertices])
            m.CreateFaceVertexCountsAttr([3] * len(mesh.faces))
            m.CreateFaceVertexIndicesAttr([int(i) for i in mesh.faces.flatten()])
            x = UsdGeom.Xformable(m)
            x.ClearXformOpOrder()
            x.AddTranslateOp().Set(Gf.Vec3d(*map(float, v['xyz'])))
            x.AddOrientOp().Set(quatf(v['R']))
            UsdShade.MaterialBindingAPI(m.GetPrim()).Bind(mat)
            n += 1

    stage.Save()
    print(f'{side}: +{n} 视觉网格 -> {phys}')

    # 验证：经顶层组合、physx variant 打开
    chk = Usd.Stage.Open(str(PKG[side] / 'piper_x' / 'piper_x.usda'))
    chk.GetDefaultPrim().GetVariantSets().GetVariantSet('Physics').SetVariantSelection('physx')
    meshes = [p for p in chk.Traverse() if p.IsA(UsdGeom.Mesh)]
    arm_vis = [p for p in meshes if p.GetName().startswith('visual_')]
    print(f'{side}: 组合后 Mesh 总数 {len(meshes)}，臂视觉 {len(arm_vis)}')
    assert len(arm_vis) >= n, '组合验证失败：视觉网格未出现在 physx variant'
    print(f'{side}: VISUAL_BAKE_OK')


if __name__ == '__main__':
    for side in ('right', 'left'):
        bake(side)
    print('BAKE_ALL_OK')
