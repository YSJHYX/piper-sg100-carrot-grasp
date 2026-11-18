"""活体对比：env 运行态中手爪各 prim 的真实世界位姿 vs CPU 参考管线（零位）"""
import os, sys
os.environ.setdefault("ISAAC_RTX_BYPASS_DRIVER_CHECK", "1")
sys.path.insert(0, "/root/autodl-tmp/piper-sg100-carrot-grasp")
sys.path.insert(0, "/root/autodl-tmp/piper-sg100-carrot-grasp/scripts")
import numpy as np
import isaac.env as ie

W = lambda *a: print(*a, flush=True)

# ---------- CPU 参考（世界系，右臂：base + Rz90 + URDF FK + T_FLANGE_HAND） ----------
from geometry import hand_fk, transform
from geometry_dual import piperx_fk
from pathlib import Path
import xml.etree.ElementTree as ET

ROOT = Path('/root/autodl-tmp/piper-sg100-carrot-grasp')
base = transform(ie.CFG['arms']['right']['base_xyz_m'], ie.CFG['arms']['right']['base_rpy_rad'])
ja = {**{f'joint{i}': 0.0 for i in range(1, 7)}, 'gripper_joint1': 0.0, 'gripper_joint2': 0.0}
poses, _ = piperx_fk(ROOT / 'assets/local/piperx/src/piper_mjlab/assets/agilex_piper_x', ja, base)
T_FLANGE_HAND = np.eye(4)
T_FLANGE_HAND[:3, :3] = np.diag([-1.0, -1.0, 1.0])
T_FLANGE_HAND[2, 3] = 0.04
hroot = ET.parse(ROOT / 'assets/local/sg100/right/hand.xml').getroot()
jh = {j.get('name'): 0.0 for j in hroot.iter('joint')}
hp, _ = hand_fk(ROOT / 'assets/local/sg100/right', jh, poses['flange_link'] @ T_FLANGE_HAND)

# ---------- env 活体 ----------
env = ie.PiperVLAEnv(render=False)
env.reset()
for _ in range(120):
    env.sim.step()

from isaacsim.core.experimental.prims import RigidPrim
art = env._art['right']
q = np.asarray(art.get_dof_positions().numpy())[0]
W('live dofs ~0:', bool(np.abs(q[[list(art.dof_names).index(j) for j in ie.PiperVLAEnv.JNAMES]]).max() < 0.05))

targets = {}
for p in env.stage.Traverse():
    s = str(p.GetPath())
    if '/Arm_right/' in s:
        for key in ('flange_link', 'SG100', 'thumb_link3', 'index_link3'):
            if s.endswith('/' + key) and key not in targets:
                targets[key] = s
W('paths:', targets)

npf = lambda x: np.asarray(x.numpy())
rows = {}
for k, path in targets.items():
    try:
        rp = RigidPrim(path)
        pos, quat = rp.get_world_poses()
        p3 = npf(pos)[0]
        q4 = npf(quat)[0]  # wxyz
        R = __import__('scipy.spatial.transform', fromlist=['Rotation']).Rotation.from_quat(
            [q4[1], q4[2], q4[3], q4[0]]).as_matrix()
        rows[k] = (p3, R)
        W(f'live {k:12s} pos', np.round(p3, 4), ' z+', np.round(R @ [0, 0, 1], 3), ' y+', np.round(R @ [0, 1, 0], 3))
    except Exception as ex:
        W('wrap fail', k, repr(ex)[:80])

W('')
cpu = {'flange_link': poses['flange_link'], 'SG100': hp['base_link'],
       'thumb_link3': hp['thumb_link3'], 'index_link3': hp['index_link3']}
for k, T in cpu.items():
    W(f'cpu  {k:12s} pos', np.round(T[:3, 3], 4), ' z+', np.round(T[:3, :3] @ [0, 0, 1], 3), ' y+', np.round(T[:3, :3] @ [0, 1, 0], 3))

W('')
W('=== 偏差 ===')
for k in cpu:
    if k in rows:
        d = rows[k][0] - cpu[k][:3, 3]
        z_ang = np.degrees(np.arccos(np.clip(rows[k][1] @ [0, 0, 1] @ cpu[k][:3, :3] @ [0, 0, 1], -1, 1)))
        W(f'{k:12s} |dpos|={np.linalg.norm(d):.4f}  z轴夹角={z_ang:.1f}°')
W('AXES_DONE')
env.close()
