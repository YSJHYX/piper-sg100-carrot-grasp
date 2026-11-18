"""P1.4 捏取实验 v2：活体胡萝卜瞄准 + 强手指增益 + 完整收敛验证"""
import os, sys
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
for _ in range(120):
    env.sim.step()
W('carrot@reset+120:', np.round(np.asarray(env.carrot_pos()), 3).tolist())

art = env._art["right"]
idx = env._dof_idx["right"]
npf = lambda x: np.asarray(x.numpy())

k = npf(art.get_dof_gains()[0]).reshape(-1).astype(np.float32).copy()
d = npf(art.get_dof_gains()[1]).reshape(-1).astype(np.float32).copy()
fidx = [idx[f] for f in FINGERS]
k[fidx] = 300.0
d[fidx] = 30.0
art.set_dof_gains(k, d)
W('finger gains set 300/30')

def set_hand(pose):
    tgt = npf(art.get_dof_position_targets())[0].astype(np.float32).copy()
    for f, v in pose.items():
        tgt[idx[f]] = v
    art.set_dof_position_targets(tgt[None])

def hand_q():
    q = npf(art.get_dof_positions())[0]
    return {f: round(float(np.degrees(q[idx[f]])), 1) for f in FINGERS}

def tip(name):
    return np.asarray(env._wpos(env._hand_prims['right'][name]))

def carrot_xyz():
    return np.asarray(env.carrot_pos())

def settle_hand(steps=480):
    for _ in range(steps):
        env.sim.step()

# 1) 张开爪（远离萝卜区域先完成小指外旋）
set_hand(POSE_OPEN)
settle_hand(480)
W('open pose q:', hand_q())
W('carrot@open done:', np.round(carrot_xyz(), 3).tolist())

# 2) 瞄准活体胡萝卜
MAXD = 0.010
c_live = carrot_xyz()
f0 = np.asarray(env.get_obs(render=False)["flange"], dtype=float)
OVER = np.array([c_live[0], c_live[1], f0[2]])

def goto(target, tag, tol=0.006, max_steps=400):
    for i in range(max_steps):
        obs = env.get_obs(render=False)
        dvec = target - np.asarray(obs["flange"], dtype=float)
        if np.linalg.norm(dvec) < tol:
            W(f'{tag}: reached {i} steps flange={np.round(obs["flange"],3).tolist()}')
            return True
        a = np.zeros(7)
        a[:3] = np.clip(dvec, -MAXD, MAXD)
        env.step(a, render=False)
    W(f'{tag}: TIMEOUT')
    return False

goto(OVER, 'over_carrot(live)')

# 3) 垂降（每步 4mm，指尖到萝卜中截面）
DESCEND_Z = c_live[2] + 0.008
for i in range(80):
    if tip('index_link3')[2] <= DESCEND_Z:
        W(f'descend: tip z reached in {i} steps')
        break
    a = np.zeros(7)
    a[2] = -0.004
    env.step(a, render=False)
W('after descend carrot:', np.round(carrot_xyz(), 3).tolist())
W('after descend tips index/thumb:', np.round(tip('index_link3'), 3).tolist(), np.round(tip('thumb_link3'), 3).tolist())

# 4) 动力学闭合 + 收敛验证（60 拍 × 10 步）
for k_i in range(1, 61):
    f = k_i / 60.0
    set_hand({jn: POSE_OPEN[jn] + (POSE_CLOSE[jn] - POSE_OPEN[jn]) * f for jn in POSE_OPEN})
    for _ in range(10):
        env.sim.step()
settle_hand(360)
q = hand_q()
W('close q:', q)
err_ok = all(abs(q[f] - float(np.degrees(POSE_CLOSE[f]))) < 8 for f in FINGERS)
W('close convergence (<8deg):', err_ok)
W('close tips index/thumb:', np.round(tip('index_link3'), 3).tolist(), np.round(tip('thumb_link3'), 3).tolist())
c_after_close = carrot_xyz()
W('carrot after close:', np.round(c_after_close, 3).tolist())

# 5) 抬升 6cm
c0 = carrot_xyz()
for i in range(15):
    a = np.zeros(7)
    a[2] = 0.004
    env.step(a, render=False)
c1 = carrot_xyz()
fl = env.get_obs(render=False)["flange"]
dz = float(c1[2] - c0[2])
W(f'LIFT carrot dz={round(dz,4)}  flange z={round(float(fl[2]),3)}  carrot xy drift={round(float(np.linalg.norm(c1[:2]-c0[:2])),4)}')
W('GRASP_VERDICT:', 'SUCCESS' if dz > 0.03 else 'FAIL')
W('PINCH_TEST_DONE')
env.close()
