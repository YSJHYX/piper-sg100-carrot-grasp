"""P1.4 固定臂姿胡萝卜捏取实验（render=False，真动力学驱动闭合）。

流程：张开爪 → 移到萝卜上方 → 垂降到位指尖 → 动力学闭合(50°) → 抬升
判定：闭合期指尖-胡萝卜最小距离、抬升后胡萝卜 Δz（随臂 = 抓住）。
证据全部数值打日志。
"""
import os, sys, time
os.environ.setdefault("ISAAC_RTX_BYPASS_DRIVER_CHECK", "1")
sys.path.insert(0, "/root/autodl-tmp/piper-sg100-carrot-grasp")
import numpy as np
import isaac.env as ie

W = lambda *a: print(*a, flush=True)
npf = lambda x: np.asarray(x.numpy())

D2R = np.pi / 180.0
POSE_OPEN = {
    'thumb_j1':  90 * D2R, 'thumb_j2': -149 * D2R, 'thumb_j3': 0.0,
    'index_j1':  0.0, 'index_j2': 0.0, 'index_j3': 0.0,
    'middle_j1': 0.0, 'middle_j2': 0.0,
    'little_j1': 179 * D2R, 'little_j2': 0.0, 'little_j3': 0.0,
}
POSE_CLOSE = {
    'thumb_j1':  90 * D2R, 'thumb_j2': -90 * D2R, 'thumb_j3': 50 * D2R,
    'index_j1':  0.0, 'index_j2': 50 * D2R, 'index_j3': 50 * D2R,
    'middle_j1': 50 * D2R, 'middle_j2': 50 * D2R,
    'little_j1': 179 * D2R, 'little_j2': 50 * D2R, 'little_j3': 50 * D2R,
}
FINGERS = list(POSE_OPEN)

env = ie.PiperVLAEnv(render=False)
env.reset()
art = env._art["right"]
idx = env._dof_idx["right"]
n = art.num_dofs
npf = lambda x: np.asarray(x.numpy())

# 手指增益调到真实执行器量级（k=1 N·m/rad, d=0.06，力矩天然 ≤~1 N·m）
k = npf(art.get_dof_gains()[0]).reshape(-1).astype(np.float32).copy()
d = npf(art.get_dof_gains()[1]).reshape(-1).astype(np.float32).copy()
fidx = [idx[f] for f in FINGERS]
k[fidx] = 1.0
d[fidx] = 0.06
art.set_dof_gains(k, d)
W('finger gains set 1.0/0.06')

def set_hand(pose):
    tgt = npf(art.get_dof_position_targets())[0].astype(np.float32).copy()
    for f, v in pose.items():
        tgt[idx[f]] = v
    art.set_dof_position_targets(tgt[None])

def hand_q():
    q = npf(art.get_dof_positions())[0]
    return {f: round(float(np.degrees(q[idx[f]])), 1) for f in FINGERS}

def tip_xyz():
    out = {}
    for name in ('thumb_link3', 'index_link3', 'middle_link2', 'little_link3'):
        prim = env._hand_prims['right'].get(name)
        if prim is not None:
            out[name] = np.round(np.asarray(env._wpos(prim)), 3)
    return out

def carrot_xyz():
    return np.round(np.asarray(env.carrot_pos()), 3)

# 1) 张开爪并等待物理收敛
set_hand(POSE_OPEN)
for _ in range(240):
    env.sim.step()
W('open pose q:', hand_q())
W('tips:', tip_xyz())
W('carrot:', carrot_xyz())

# 2) 移到萝卜上方（IK 增量步，render=False）
MAXD = 0.010
f0 = np.asarray(env.get_obs(render=False)["flange"], dtype=float)
cx, cy = ie.CFG["carrot"]["center_xy_m"]
OVER = np.array([cx, cy, f0[2]])

def goto(target, tag, tol=0.008, max_steps=400):
    for i in range(max_steps):
        obs = env.get_obs(render=False)
        dvec = target - np.asarray(obs["flange"], dtype=float)
        if np.linalg.norm(dvec) < tol:
            W(f'{tag}: reached in {i} steps flange={np.round(obs["flange"],3).tolist()}')
            return True
        a = np.zeros(7)
        a[:3] = np.clip(dvec, -MAXD, MAXD)
        env.step(a, render=False)
    W(f'{tag}: TIMEOUT flange={np.round(env.get_obs(render=False)["flange"],3).tolist()}')
    return False

goto(OVER, 'over_carrot')

# 3) 垂降：直到食指尖到达萝卜中截面高度（每步 5mm，防撞）
c = carrot_xyz()
tip = tip_xyz()['index_link3']
DESCEND_Z = c[2] + 0.01    # 食指尖目标高度 ≈ 萝卜中截面
for i in range(60):
    tip = tip_xyz()['index_link3']
    if tip[2] <= DESCEND_Z:
        W(f'descend: reached tip z={tip[2]} in {i} steps')
        break
    a = np.zeros(7)
    a[2] = -0.005
    env.step(a, render=False)
else:
    W('descend: 60 steps max')
W('after descend tips:', tip_xyz())
W('carrot:', carrot_xyz())

# 4) 动力学闭合（40 拍 × 10 步斜坡，驱动目标 = 物理真实）
min_gap = None
carrot_during = []
for k_i in range(1, 41):
    f = k_i / 40.0
    pose = {jn: POSE_OPEN[jn] + (POSE_CLOSE[jn] - POSE_OPEN[jn]) * f for jn in POSE_OPEN}
    set_hand(pose)
    for _ in range(10):
        env.sim.step()
    tips = tip_xyz()
    if 'index_link3' in tips and 'thumb_link3' in tips:
        gap = float(np.linalg.norm(tips['index_link3'] - tips['thumb_link3']))
        min_gap = gap if min_gap is None else min(min_gap, gap)
    carrot_during.append(carrot_xyz().tolist())
W('close done q:', hand_q())
W('close tips:', tip_xyz())
W('min index-thumb gap during close:', None if min_gap is None else round(min_gap, 3))
W('carrot before close:', carrot_during[0], ' after close:', carrot_during[-1])

# 5) 抬升 6cm（每步 5mm）
c0 = carrot_xyz()
for i in range(14):
    a = np.zeros(7)
    a[2] = 0.005
    env.step(a, render=False)
c1 = carrot_xyz()
flange = env.get_obs(render=False)["flange"]
W(f'LIFT: carrot {c0.tolist()} -> {c1.tolist()}  dz={round(float(c1[2]-c0[2]),4)}')
W(f'flange after lift z={round(float(flange[2]),3)}')
W('GRASP_VERDICT:', 'SUCCESS' if float(c1[2] - c0[2]) > 0.03 else 'FAIL')
W('PINCH_TEST_DONE')
env.close()
