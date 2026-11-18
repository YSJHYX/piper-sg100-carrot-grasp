"""离线对比 physics.usda：关节帧隐含静止位 vs 指节 prim 作者位姿（法兰系）"""
import numpy as np
from pathlib import Path
from pxr import Usd, Gf, UsdGeom
from scipy.spatial.transform import Rotation

ROOT = Path('/root/autodl-tmp/piper-sg100-carrot-grasp')
phys = ROOT / 'isaac/assets/piperx_right.usd/piper_x/payloads/Physics/physics.usda'
st = Usd.Stage.Open(str(phys))
FL = '/piper_x/Geometry/world/base_link/link1/link2/link3/link4/link5/link6/flange_link'

def q2R(q):
    q = np.array([q.GetReal(), q.GetImaginary()[0], q.GetImaginary()[1], q.GetImaginary()[2]])
    return Rotation.from_quat([q[1], q[2], q[3], q[0]]).as_matrix()

def prim_T(path):
    p = st.GetPrimAtPath(path)
    x = UsdGeom.Xformable(p)
    T = np.eye(4)
    for op in x.GetOrderedXformOps():
        if op.GetOpType() == UsdGeom.XformOp.TypeTranslate:
            T[:3, 3] = list(op.Get())
        elif op.GetOpType() == UsdGeom.XformOp.TypeOrient:
            T[:3, :3] = q2R(op.Get())
    return T

palm_T = prim_T(FL + '/SG100')   # 掌基（法兰系）
print('palm_T (flange):\n', np.round(palm_T, 3))

JN = ['thumb_j1', 'thumb_j2', 'index_j1', 'middle_j1', 'little_j1']
for jname in JN:
    jp = st.GetPrimAtPath(f'/piper_x/Physics/{jname}')
    if not jp.IsValid():
        print(jname, 'MISSING'); continue
    b0 = list(jp.GetRelationship('physics:body0').GetTargets())[0]
    b1 = list(jp.GetRelationship('physics:body1').GetTargets())[0]
    p0 = np.array(list(jp.GetAttribute('physics:localPos0').Get()))
    p1 = np.array(list(jp.GetAttribute('physics:localPos1').Get()))
    R0 = q2R(jp.GetAttribute('physics:localRot0').Get())
    R1 = q2R(jp.GetAttribute('physics:localRot1').Get())
    T0 = np.eye(4); T0[:3, :3] = R0; T0[:3, 3] = p0
    T1 = np.eye(4); T1[:3, :3] = R1; T1[:3, 3] = p1
    parent_T = palm_T if str(b0).endswith('flange_link') else prim_T(str(b0))
    implied = parent_T @ T0 @ np.linalg.inv(T1)      # 关节帧隐含的 body1 静止位
    authored = prim_T(str(b1))
    d = implied - authored
    dang = np.degrees(np.arccos(np.clip(np.trace(implied[:3, :3].T @ authored[:3, :3] @ np.eye(3)) - 1, -1, 1) / 2))
    print(f'\n{str(b1).split("/")[-1]:14s} parent={str(b0).split("/")[-1]}')
    print('  implied  pos', np.round(implied[:3, 3], 4))
    print('  authored pos', np.round(authored[:3, 3], 4), ' dpos', np.round(d[:3, 3], 4))
    print('  旋转差角度(隐含vs作者):', round(float(dang), 1), '°')
print('JOINTCHECK_DONE')
