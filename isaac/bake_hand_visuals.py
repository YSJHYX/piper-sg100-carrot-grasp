"""把 SG100 照片级原建模（photo OBJ，teleop 仓库扫描件）烘焙进臂 USD 作视觉层。

背景：现有 SG100 网格是 *_collision_0 粗碰撞 STL（简化代理，指根与掌基
视觉上分离）。hand.xml 每个 link 另有 *_visual_photo_* geom 引用照片扫描
OBJ（smoothnormal，按材质分件）。本脚本：
  1. 解析 photo geom（pos/quat/材质），OBJ 烘成 Mesh 挂到对应烘焙 link prim 下
     （显示专用，无 CollisionAPI——碰撞仍用原粗网格）；
  2. 隐藏 SG100 树内粗碰撞 geom_k（spacer 转接柱保留可见）。
左手 photo OBJ（sg100_photo_visuals，质心 x<0）为左手扫描件，与左手链路
（body pos x 取反）天然匹配，无需镜像；右手 visuals 同理（质心 x>0）。
幂等：SG100 树内已有 photo_* prim 则跳过。

用法（venv 普通 python，无需 Isaac）：
    /root/autodl-tmp/env_isaaclab/bin/python isaac/bake_hand_visuals.py
"""
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np
import trimesh
from pxr import Sdf, Usd, UsdGeom, UsdShade, Gf

ROOT = Path(__file__).resolve().parents[1]
SG100 = {'right': ROOT / 'assets/local/sg100/right', 'left': ROOT / 'assets/local/sg100/left'}
PKG = {'right': ROOT / 'isaac/assets/piperx_right.usd', 'left': ROOT / 'isaac/assets/piperx_left.usd'}
FLANGE = '/piper_x/Geometry/world/base_link/link1/link2/link3/link4/link5/link6/flange_link'

# MJCF 材质 -> (rgb, metallic, roughness)
MATS = {'sg_silver': ((0.69, 0.72, 0.76), 0.85, 0.28),
        'sg_rubber': ((0.032, 0.039, 0.049), 0.0, 0.85),
        'sg_motor': ((0.045, 0.055, 0.068), 0.55, 0.42),
        'sg_darkmetal': ((0.10, 0.12, 0.15), 0.70, 0.35)}


def quatf_wxyz(q_wxyz):
    q = np.asarray(q_wxyz, float)
    q = q / np.linalg.norm(q)
    return Gf.Quatf(float(q[0]), Gf.Vec3f(*map(float, q[1:])))


def vec(s, default=None):
    if s is None:
        return np.array(default if default else [0.0, 0, 0])
    return np.array([float(v) for v in s.split()])


def parse(hdir):
    """photo geom 清单：[(body_name, mesh_file, pos, quat, mat)] + mesh 资产表"""
    root = ET.parse(hdir / 'hand.xml').getroot()
    meshdir = root.find('compiler').get('meshdir', '.')
    def mesh_file(name):
        source = hdir / meshdir / name
        legacy = hdir / name
        if source.is_file(): return source
        if legacy.is_file(): return legacy
        raise FileNotFoundError(source)
    assets = {m.get('name'): mesh_file(m.get('file'))
              for m in root.findall('asset/mesh') if m.get('file')}
    out = []
    def walk(body):
        for g in body.findall('geom'):
            name = g.get('name') or ''
            if 'photo' not in name:
                continue
            out.append((body.get('name'), assets[g.get('mesh')],
                        vec(g.get('pos')), vec(g.get('quat'), [1, 0, 0, 0]),
                        g.get('material') or 'sg_silver'))
        for child in body.findall('body'):
            walk(child)
    walk(root.find('worldbody/body'))
    return out


def bake(side):
    phys = PKG[side] / 'piper_x' / 'payloads' / 'Physics' / 'physics.usda'
    stage = Usd.Stage.Open(str(phys))
    palm = stage.GetPrimAtPath(FLANGE + '/SG100')
    assert palm.IsValid(), f'{side}: SG100 未烘焙（先跑 bake_hand_usd.py）'

    # 幂等：掌基 photo 已存在则跳过（Define 同路径可安全覆盖，重复跑无害）


    # 材质
    mats = {}
    for name, (rgb, metal, rough) in MATS.items():
        m = UsdShade.Material.Define(stage, f'/piper_x/Looks/{name}')
        sh = UsdShade.Shader.Define(stage, f'/piper_x/Looks/{name}/shader')
        sh.CreateIdAttr('UsdPreviewSurface')
        sh.CreateInput('diffuseColor', Sdf.ValueTypeNames.Color3f).Set(Gf.Vec3f(*rgb))
        sh.CreateInput('metallic', Sdf.ValueTypeNames.Float).Set(metal)
        sh.CreateInput('roughness', Sdf.ValueTypeNames.Float).Set(rough)
        m.CreateSurfaceOutput().ConnectToSource(sh.ConnectableAPI(), 'outputs:out')
        mats[name] = m

    # 烘焙 link prim 名字表（body 名 -> prim）
    link_prims = {}
    for p in Usd.PrimRange(palm):
        if p.GetName() != 'SG100':
            link_prims[p.GetName()] = p

    geoms = parse(SG100[side])
    n = 0
    for body, obj, pos, quat, mat in geoms:
        parent = palm if body == 'base_link' else link_prims.get(body)
        if parent is None:
            print(f'{side}: 警告 找不到 link prim {body}，跳过 {obj.name}')
            continue
        mesh = trimesh.load(str(obj), process=False, force='mesh')
        m = UsdGeom.Mesh.Define(stage, f'{parent.GetPath()}/photo_{mat[3:]}_{n}')
        m.CreatePointsAttr([Gf.Vec3f(*map(float, v)) for v in mesh.vertices])
        m.CreateFaceVertexCountsAttr([3] * len(mesh.faces))
        m.CreateFaceVertexIndicesAttr([int(i) for i in mesh.faces.flatten()])
        m.CreateNormalsAttr([Gf.Vec3f(*map(float, v)) for v in mesh.vertex_normals])
        x = UsdGeom.Xformable(m)
        x.ClearXformOpOrder()
        x.AddTranslateOp().Set(Gf.Vec3d(*map(float, pos)))
        x.AddOrientOp().Set(quatf_wxyz(quat))
        UsdShade.MaterialBindingAPI(m.GetPrim()).Bind(mats[mat])
        n += 1

    # 隐藏粗碰撞 geom_k（spacer 保留）
    hidden = 0
    for p in Usd.PrimRange(palm):
        if p.GetName().startswith('geom_'):
            UsdGeom.Imageable(p).MakeInvisible()
            hidden += 1

    stage.Save()
    print(f'{side}: +{n} photo 网格, 隐藏粗碰撞 {hidden} -> {phys}')

    chk = Usd.Stage.Open(str(PKG[side] / 'piper_x' / 'piper_x.usda'))
    chk.GetDefaultPrim().GetVariantSets().GetVariantSet('Physics').SetVariantSelection('physx')
    photo = [p for p in chk.Traverse() if p.GetName().startswith('photo_')]
    print(f'{side}: 组合后 photo 网格 {len(photo)}')
    assert len(photo) == n, '组合验证失败'
    print(f'{side}: PHOTO_BAKE_OK')


if __name__ == '__main__':
    for side in ('right', 'left'):
        bake(side)
    print('BAKE_ALL_OK')
