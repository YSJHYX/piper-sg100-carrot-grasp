"""Bake SG100 into each PiperX articulation using MJCF frames, signed axes and inertias.

Called by rebuild_assets.py. Visual meshes are added by bake_hand_visuals.py.
"""
import shutil
import sys
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np
import trimesh
from pxr import Sdf, Usd, UsdGeom, UsdPhysics, Gf
from scipy.spatial.transform import Rotation
from gripper import axis_frame

ROOT = Path(__file__).resolve().parents[1]
ASSETS = ROOT / 'isaac' / 'assets'
SRC_DIR = ASSETS / 'piperx_right.usd'
FLANGE = '/piper_x/Geometry/world/base_link/link1/link2/link3/link4/link5/link6/flange_link'
SG100 = {'right': ROOT / 'assets/local/sg100/right', 'left': ROOT / 'assets/local/sg100/left'}
SPACER_H = 0.04
R_MOUNT = np.diag([-1.0, -1.0, 1.0])  # Rz(180°)：手指朝前、掌心向下
T_FLANGE_HAND = np.eye(4)
T_FLANGE_HAND[:3, :3] = R_MOUNT
T_FLANGE_HAND[2, 3] = SPACER_H
FINGER_MASS = {'link1': 0.08, 'link2': 0.05, 'link3': 0.02}


def parse_hand(hdir):
    root = ET.parse(hdir / 'hand.xml').getroot()
    bodies = {}
    def walk(body, parent):
        info = {'pos': np.array([float(v) for v in (body.get('pos') or '0 0 0').split()]),
                'quat': np.array([float(v) for v in (body.get('quat') or '1 0 0 0').split()]),
                'parent': parent, 'joints': [], 'geoms': [], 'inertial': body.find('inertial')}
        for j in body.findall('joint'):
            lo, hi = [float(v) for v in j.get('range').split()]
            if j.get('name') == 'little_j1' and hi > 3.13:
                hi = np.pi
            if j.get('name') == 'thumb_j2':
                lo = -np.deg2rad(150)
            info['joints'].append({'name': j.get('name'),
                                   'axis': np.array([float(v) for v in j.get('axis').split()]),
                                   'lo': lo, 'hi': hi})
        for g in body.findall('geom'):
            gname = g.get('name') or ''
            if '_collision_' not in gname or g.get('mesh') is None:
                continue
            info['geoms'].append({'mesh': g.get('mesh'),
                                  'pos': np.array([float(v) for v in (g.get('pos') or '0 0 0').split()]),
                                  'quat': np.array([float(v) for v in (g.get('quat') or '1 0 0 0').split()])})
        bodies[body.get('name')] = info
        for child in body.findall('body'):
            walk(child, body.get('name'))
    walk(root.find('worldbody/body'), None)
    return bodies


def quatf(R):
    q = Rotation.from_matrix(R).as_quat()  # xyzw
    return Gf.Quatf(float(q[3]), Gf.Vec3f(*map(float, q[:3])))


def quatf_wxyz(q_wxyz):
    q = np.asarray(q_wxyz, float)
    q = q / np.linalg.norm(q)
    return Gf.Quatf(float(q[0]), Gf.Vec3f(*map(float, q[1:])))


def add_api(prim, *names):
    """显式全量写 apiSchemas（Apply 写入在 addedItems，需用 GetAddedOrExplicitItems 取全集）"""
    md = prim.GetMetadata('apiSchemas')
    existing = list(md.GetAddedOrExplicitItems()) if md is not None else []
    tokens = [n for n in names if n not in existing] + existing
    lo = Sdf.TokenListOp()
    lo.prependedItems = tokens
    prim.SetMetadata('apiSchemas', lo)


def bake(side, dst):
    phys = dst / 'piper_x' / 'payloads' / 'Physics' / 'physics.usda'
    stage = Usd.Stage.Open(str(phys))
    assert stage, '打开 physics.usda 失败'
    assert stage.GetPrimAtPath(FLANGE), f'physics.usda 无 {FLANGE} over 骨架'
    layer = stage.GetRootLayer()

    # Rebuild SG100, removing stale disabled colliders and old joint frames.
    stage.RemovePrim(FLANGE + '/SG100')
    for jp in list(stage.GetPrimAtPath('/piper_x/Physics').GetChildren()):
        if jp.GetName().startswith(('thumb_', 'index_', 'middle_', 'little_')):
            stage.RemovePrim(jp.GetPath())
    hdir = SG100[side]
    bodies = parse_hand(hdir)
    meshes = {m.get('name'): trimesh.load_mesh(hdir / 'meshes' / m.get('file'), process=False)
              for m in ET.parse(hdir / 'hand.xml').getroot().findall('asset/mesh')
              if not m.get('file').startswith('..')}  # 只取碰撞 STL，跳过 ../ 视觉网格

    # 掌基：并入 flange（无刚体 API）
    palm = stage.DefinePrim(FLANGE + '/SG100', 'Xform')
    xf = UsdGeom.Xformable(palm)
    xf.ClearXformOpOrder()
    xf.AddTranslateOp().Set(Gf.Vec3d(*map(float, T_FLANGE_HAND[:3, 3])))
    xf.AddOrientOp().Set(quatf(T_FLANGE_HAND[:3, :3]))
    for k, g in enumerate(bodies['base_link']['geoms']):
        mesh = meshes[g['mesh']]
        if side == 'right':
            from mesh_compat import slice_no_cap
            mesh = slice_no_cap(mesh, [0, 0, 1.0], [0, 0, 0.0005])
        add_mesh(stage, f'{palm.GetPath()}/geom_{k}', mesh, g, collide=True)
    spacer = trimesh.creation.cylinder(radius=0.023, height=SPACER_H, sections=32)
    add_mesh(stage, f'{palm.GetPath()}/spacer', spacer, {'pos': np.array([0, 0, -SPACER_H / 2]), 'quat': np.array([1., 0, 0, 0])}, collide=True)

    # 指节链（法兰系局部链）+ 关节
    local = {'base_link': T_FLANGE_HAND}   # 相对法兰系
    joint_specs = []
    prims = {}

    def add_finger(name):
        info = bodies[name]
        T_rel = np.eye(4)          # 相对父 link 的局部变换（写进 xform 用这个）
        T_rel[:3, 3] = info['pos']
        T_rel[:3, :3] = Rotation.from_quat(np.roll(info['quat'], -1)).as_matrix()
        T = local[info['parent']] @ T_rel   # 法兰系累积（关节数学用，不写 xform）
        parent_prim = palm if info['parent'] == 'base_link' else prims[info['parent']]
        link = stage.DefinePrim(f'{parent_prim.GetPath()}/{name}', 'Xform')
        x = UsdGeom.Xformable(link)
        x.ClearXformOpOrder()
        x.AddTranslateOp().Set(Gf.Vec3d(*map(float, T_rel[:3, 3])))
        x.AddOrientOp().Set(quatf(T_rel[:3, :3]))
        UsdPhysics.RigidBodyAPI.Apply(link)
        UsdPhysics.MassAPI.Apply(link)
        # Mass and inertia are copied from the MJCF inertial element.
        mass = info['inertial']
        link.CreateAttribute('physics:mass', Sdf.ValueTypeNames.Float).Set(float(mass.get('mass')))
        link.CreateAttribute('physics:centerOfMass', Sdf.ValueTypeNames.Point3f).Set(Gf.Vec3f(*map(float, mass.get('pos').split())))
        link.CreateAttribute('physics:diagonalInertia', Sdf.ValueTypeNames.Float3).Set(Gf.Vec3f(*map(float, mass.get('diaginertia').split())))
        link.CreateAttribute('physics:principalAxes', Sdf.ValueTypeNames.Quatf).Set(quatf_wxyz(list(map(float, mass.get('quat').split()))))
        for k, g in enumerate(info['geoms']):
            add_mesh(stage, f'{link.GetPath()}/geom_{k}', meshes[g['mesh']], g, collide=True)
        local[name] = T
        prims[name] = link
        for j in info['joints']:
            M = axis_frame(j['axis'])
            joint_specs.append((j['name'], info['parent'], name, M, j['lo'], j['hi']))
        for child in [n for n, b in bodies.items() if b['parent'] == name]:
            add_finger(child)

    for child in [n for n, b in bodies.items() if b['parent'] == 'base_link']:
        add_finger(child)

    flange_prim = stage.GetPrimAtPath(FLANGE)
    for jname, parent, child, M, lo, hi in joint_specs:
        jp = UsdPhysics.RevoluteJoint.Define(stage, f'/piper_x/Physics/{jname}')
        UsdPhysics.DriveAPI.Apply(jp.GetPrim(), 'angular')  # Angular force drive with runtime tensor gains.
        add_api(jp.GetPrim(), 'PhysicsJointStateAPI:angular')
        body0 = flange_prim if parent == 'base_link' else prims[parent]
        jp.CreateBody0Rel().SetTargets([body0.GetPath()])
        jp.CreateBody1Rel().SetTargets([prims[child].GetPath()])
        jp.CreateAxisAttr('Z')
        T0 = np.eye(4) if parent == 'base_link' else local[parent]
        T1 = local[child]
        jp.CreateLocalPos0Attr(Gf.Vec3f(*map(float, T0[:3, :3].T @ (T1[:3, 3] - T0[:3, 3]))))
        jp.CreateLocalRot0Attr(quatf(T0[:3, :3].T @ T1[:3, :3] @ M))
        jp.CreateLocalPos1Attr(Gf.Vec3f(0, 0, 0))
        jp.CreateLocalRot1Attr(quatf(M))
        jp.CreateLowerLimitAttr(float(np.degrees(lo)))
        jp.CreateUpperLimitAttr(float(np.degrees(hi)))
        UsdPhysics.DriveAPI.Apply(jp.GetPrim(), 'angular')
        jp.GetPrim().CreateAttribute('drive:angular:physics:type', Sdf.ValueTypeNames.Token).Set('force')
        jp.GetPrim().CreateAttribute('drive:angular:physics:targetPosition', Sdf.ValueTypeNames.Float).Set(0.0)
        jp.GetPrim().CreateAttribute('drive:angular:physics:stiffness', Sdf.ValueTypeNames.Float).Set(30.0)
        jp.GetPrim().CreateAttribute('drive:angular:physics:damping', Sdf.ValueTypeNames.Float).Set(2.0)
        jp.GetPrim().CreateAttribute('drive:angular:physics:maxForce', Sdf.ValueTypeNames.Float).Set(1.5)
        jp.GetPrim().CreateAttribute('newton:velocityLimit', Sdf.ValueTypeNames.Float).Set(120.0)

    # Canonical 5.1 assets and baked fingers both contain independent bodies
    # below other rigid bodies. Preserve rest poses while breaking inheritance.
    # This also migrates already generated v1 arms via the normal rebuild path.
    from compat import reset_nested_rigid_bodies
    asset = stage.GetPrimAtPath('/piper_x')
    canonical = asset.GetCustomDataByKey('piper_local_layout') in ('canonical_physx_v1', 'canonical_physx_v2')
    # Only the 5.1 canonical layer owns all link rest transforms. The 6.2
    # importer uses composed layers; do not infer world poses from its physics
    # overrides in isolation or migrate untested external asset layouts.
    if canonical:
        reset_nested_rigid_bodies(stage, asset)
        asset.SetCustomDataByKey('piper_local_layout', 'canonical_physx_v2')
    stage.Save()
    print(f'{side}: 掌基并入法兰 + {len(prims)} 指节 + {len(joint_specs)} 关节 -> {phys}')
    # 验证：经顶层组合打开
    chk = Usd.Stage.Open(str(dst / 'piper_x' / 'piper_x.usda'))
    chk.GetDefaultPrim().GetVariantSets().GetVariantSet('Physics').SetVariantSelection('physx')
    names = {p.GetName() for p in chk.Traverse()}
    assert {'thumb_j1', 'thumb_link3', 'SG100'} <= names, '烘焙验证失败'
    from compat import validate_rigid_body_joints
    from gripper import JOINTS
    if canonical:
        validate_rigid_body_joints(chk, chk.GetDefaultPrim(),
                                  [f'joint{i}' for i in range(1, 7)] + list(JOINTS))
    print(f'{side}: BAKE_OK')


def add_mesh(stage, path, mesh, g, collide):
    m = UsdGeom.Mesh.Define(stage, path)
    m.CreatePointsAttr([Gf.Vec3f(*map(float, v)) for v in mesh.vertices])
    m.CreateFaceVertexCountsAttr([3] * len(mesh.faces))
    m.CreateFaceVertexIndicesAttr([int(i) for i in mesh.faces.flatten()])
    x = UsdGeom.Xformable(m)
    x.ClearXformOpOrder()
    x.AddTranslateOp().Set(Gf.Vec3d(*map(float, g['pos'])))
    x.AddOrientOp().Set(quatf_wxyz(g['quat']))
    if collide:
        UsdPhysics.CollisionAPI.Apply(m.GetPrim())
        UsdPhysics.MeshCollisionAPI.Apply(m.GetPrim())
        m.GetPrim().CreateAttribute('physics:approximation', Sdf.ValueTypeNames.Token).Set('convexHull')


if __name__ == '__main__':
    left = ASSETS / 'piperx_left.usd'
    if not left.exists():
        shutil.copytree(SRC_DIR, left)  # 先拷干净源（在 right 被烘之前）
    bake('right', SRC_DIR)
    bake('left', left)
    print('BAKE_ALL_OK')
