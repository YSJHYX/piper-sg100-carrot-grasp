"""P1.4 捏取 v4：深闭合目标（接触即停，力矩限幅 1 N·m 持续施压）。
用户澄清：50° 是相对量非目标角——手指应往深处闭合，由胡萝卜物理挡住。
顺序：起始切开爪 → 自适应平移 → 降入捏取 → 深闭合 → 抬升判定。"""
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
# 深闭合：超过接触所需角度，胡萝卜物理挡住手指，力矩限幅防捏爆
POSE_CLOSE = {
    'thumb_j1':  90 * D2R, 'thumb_j2': -70 * D2R, 'thumb_j3': 30 * D2R,
    'index_j1':  0.0, 'index_j2': 110 * D2R, 'index_j3': 55 * D2R,
    'middle_j1': 110 * D2R, 'middle_j2': 55 * D2R,
    'little_j1': 179 * D2R, 'little_j2': 40 * D2R, 'little_j3': 40 * D2R,
}
POSE_PRECURL = {
    'thumb_j1':  90 * D2R, 'thumb_j2': -149 * D2R, 'thumb_j3': 0.0,
    'index_j1':  0.0, 'index_j2': 35 * D2R, 'index_j3': 25 * D2R,
    'middle_j1': 35 * D2R, 'middle_j2': 25 * D2R,
    'little_j1': 179 * D2R, 'little_j2': 20 * D2R, 'little_j3': 20 * D2R,
}
FINGERS = list(POSE_OPEN)

env = ie.PiperVLAEnv(render=False)
env.reset()
for _ in range(120):
    env.sim.step()

art = env._art["right"]
idx = env._dof_idx["right"]
npf = lambda x: np.asarray(x.numpy())

k = npf(art.get_dof_gains()[0]).reshape(-1).astype(np.float32).copy()
d = npf(art.get_dof_gains()[1]).reshape(-1).astype(np.float32).copy()
fidx = [idx[f] for f in FINGERS]
k[fidx] = 30.0
d[fidx] = 2.0
art.set_dof_gains(k, d)
W('finger gains set 30/2, maxForce=1.0 (USD)')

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

def goto(target, tag, tol=0.006, max_steps=400):
    for i in range(max_steps):
        obs = env.get_obs(render=False)
        dvec = target - np.asarray(obs["flange"], dtype=float)
        if np.linalg.norm(dvec) < tol:
            W(f'{tag}: reached {i}')
            return np.asarray(obs["flange"], dtype=float)
        a = np.zeros(7)
        a[:3] = np.clip(dvec, -MAXD, MAXD)
        env.step(a, render=False)
    W(f'{tag}: TIMEOUT')
    return np.asarray(env.get_obs(render=False)["flange"], dtype=float)

MAXD = 0.010

# 1) 起始切开爪
set_hand(POSE_OPEN)
for _ in range(480):
    env.sim.step()
set_hand(POSE_OPEN)
for _ in range(360):
    env.sim.step()
W('open q:', hand_q())
carrot = carrot_xyz()
W('carrot live:', np.round(carrot, 3).tolist())

# 2) 平移（自适应偏移）
f0 = np.asarray(env.get_obs(render=False)["flange"], dtype=float)
fl_over = np.array([carrot[0] + 0.05, carrot[1] - 0.17, f0[2]])
goto(fl_over, 'translate_over')
z_probe = f0[2] - 0.06
goto(np.array([fl_over[0], fl_over[1], z_probe]), 'probe_descend')
tips_mid = (tip('index_link3') + tip('thumb_link3')) / 2
fl_now = np.asarray(env.get_obs(render=False)["flange"], dtype=float)
offset_xy = tips_mid[:2] - fl_now[:2]
W('tip mid offset xy:', np.round(offset_xy, 3).tolist())
goto(np.array([fl_over[0], fl_over[1], f0[2]]), 'lift_back')
fl_target = np.array([carrot[0] - offset_xy[0], carrot[1] - offset_xy[1], f0[2]])
goto(fl_target, 'translate_corrected')

# 3) 预弯（指尖抬离桌面）→ 以拇指尖定义降深
set_hand(POSE_PRECURL)
for _ in range(240):
    env.sim.step()
W('precurl q:', hand_q())
c_now = carrot_xyz()
for i in range(100):
    if tip('thumb_link3')[2] <= c_now[2] + 0.004:
        W(f'descend: thumb tip z reached in {i} steps')
        break
    a = np.zeros(7)
    a[2] = -0.004
    env.step(a, render=False)
W('pre-close tips thumb/index:', np.round(tip('thumb_link3'), 3).tolist(), np.round(tip('index_link3'), 3).tolist())

# 4) 深闭合：60 拍斜坡 + 保持 360 步（接触后持续施压）
c_before = carrot_xyz()
for k_i in range(1, 61):
    f = k_i / 60.0
    set_hand({jn: POSE_OPEN[jn] + (POSE_CLOSE[jn] - POSE_OPEN[jn]) * f for jn in POSE_OPEN})
    for _ in range(10):
        env.sim.step()
for _ in range(360):
    env.sim.step()
W('close q (contact-limited):', hand_q())
W('close tips index/thumb:', np.round(tip('index_link3'), 3).tolist(), np.round(tip('thumb_link3'), 3).tolist())
c_squeezed = carrot_xyz()
W(f'carrot squeeze displacement: {round(float(np.linalg.norm(c_squeezed - c_before)), 4)}')

# 5) 抬升 6cm + 判定
c0 = carrot_xyz()
for i in range(15):
    a = np.zeros(7)
    a[2] = 0.004
    env.step(a, render=False)
c1 = carrot_xyz()
dz = float(c1[2] - c0[2])
W(f'LIFT carrot dz={round(dz,4)} xy_drift={round(float(np.linalg.norm(c1[:2]-c0[:2])),4)}')
W('GRASP_VERDICT:', 'SUCCESS' if dz > 0.03 else 'FAIL')
W('PINCH_TEST_DONE')
env.close()
