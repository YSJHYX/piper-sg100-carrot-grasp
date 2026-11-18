"""修复 physics.usda 中 SG100 关节帧：隐含静止位 == 指节作者位姿。

bake_hand_usd 原有两处错：
  1) base_link 父关节 body0=法兰，但帧坐标按掌基系（含 Rz180+0.04）计算；
  2) 链上关节 localPos0 累积时丢了父级 body 旋转。
修复：local[] 仍按法兰系累积（含掌基变换），但每个关节的 T0 取
body0 真实父 prim 的系（法兰->I，指节->local[parent]），重写 localPos/Rot 0/1。
幂等，只动 /piper_x/Physics/ 下 11 个手爪关节的四个属性。
"""
import sys
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np
from pxr import Usd, Gf
from scipy.spatial.transform import Rotation

ROOT = Path(__file__).resolve().parents[1]
SG100 = {'right': ROOT / 'assets/local/sg100/right', 'left': ROOT / 'assets/local/sg100/left'}
PKG = {'right': ROOT / 'isaac/assets/piperx_right.usd', 'left': ROOT / 'isaac/assets/piperx_left.usd'}
FL = '/piper_x/Geometry/world/base_link/link1/link2/link3/link4/link5/link6/flange_link'
SPACER_H = 0.04
T_FLANGE_HAND = np.eye(4)
T_FLANGE_HAND[:3, :3] = np.diag([-1.0, -1.0, 1.0])
T_FLANGE_HAND[2, 3] = SPACER_H


def quatf(R):
    q = Rotation.from_matrix(R).as_quat()
    return Gf.Quatf(float(q[3]), Gf.Vec3f(*map(float, q[:3])))


def parse(hdir):
    root = ET.parse(hdir / 'hand.xml').getroot()
    bodies = {}
    def walk(body, parent):
        info = {'pos': np.array([float(v) for v in (body.get('pos') or '0 0 0').split()]),
                'quat': np.array([float(v) for v in (body.get('quat') or '1 0 0 0').split()]),
                'parent': parent, 'joints': []}
        for j in body.findall('joint'):
            lo, hi = [float(v) for v in j.get('range').split()]
            info['joints'].append({'name': j.get('name'),
                                   'axis': np.array([float(v) for v in j.get('axis').split()]),
                                   'lo': lo, 'hi': hi})
        bodies[body.get('name')] = info
        for c in body.findall('body'):
            walk(c, body.get('name'))
    walk(root.find('worldbody/body'), None)
    return bodies


def repair(side):
    phys = PKG[side] / 'piper_x' / 'payloads' / 'Physics' / 'physics.usda'
    st = Usd.Stage.Open(str(phys))
    bodies = parse(SG100[side])

    # 法兰系累积位姿（含掌基变换）
    local = {'base_link': T_FLANGE_HAND}
    def acc(name):
        if name in local:
            return local[name]
        info = bodies[name]
        T_rel = np.eye(4)
        T_rel[:3, 3] = info['pos']
        T_rel[:3, :3] = Rotation.from_quat(np.roll(info['quat'], -1)).as_matrix()
        local[name] = acc(info['parent']) @ T_rel
        return local[name]
    for n in bodies:
        acc(n)

    # 指节 prim 名字表（SG100 子树）
    palm = st.GetPrimAtPath(FL + '/SG100')
    prims = {p.GetName(): p for p in Usd.PrimRange(palm) if p.GetName() != 'SG100'}
    flange = st.GetPrimAtPath(FL)

    n_fix = 0
    for name, info in bodies.items():
        if info['parent'] is None:
            continue
        for j in info['joints']:
            jp = st.GetPrimAtPath(f'/piper_x/Physics/{j["name"]}')
            assert jp.IsValid(), j['name']
            parent = info['parent']
            # body0 真实父系：base_link -> 法兰（I）；否则父指节
            T0 = np.eye(4) if parent == 'base_link' else local[parent]
            T1 = local[name]
            M = np.diag([-1.0, -1.0, 1.0]) if np.allclose(j['axis'], [0, 0, -1]) else np.eye(3)
            p0 = T0[:3, :3].T @ (T1[:3, 3] - T0[:3, 3])
            R0 = T0[:3, :3].T @ T1[:3, :3] @ M
            jp.GetAttribute('physics:localPos0').Set(Gf.Vec3f(*map(float, p0)))
            jp.GetAttribute('physics:localRot0').Set(quatf(R0))
            jp.GetAttribute('physics:localPos1').Set(Gf.Vec3f(0, 0, 0))
            jp.GetAttribute('physics:localRot1').Set(quatf(M))
            # body0 指向真实父 prim
            b0 = flange if parent == 'base_link' else prims[parent]
            jp.GetRelationship('physics:body0').SetTargets([b0.GetPath()])
            jp.GetRelationship('physics:body1').SetTargets([prims[name].GetPath()])
            n_fix += 1
    st.Save()
    print(f'{side}: 重写 {n_fix} 个关节帧 -> {phys}')


if __name__ == '__main__':
    for side in ('right', 'left'):
        repair(side)
    print('JOINT_FIX_OK')
