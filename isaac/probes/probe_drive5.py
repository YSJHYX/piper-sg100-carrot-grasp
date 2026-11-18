"""M1 探针5：手爪 DOF 清零增益 + 显式 effort PD（渲染环境）能否正常闭合"""
import os, sys, time
os.environ.setdefault("ISAAC_RTX_BYPASS_DRIVER_CHECK", "1")
sys.path.insert(0, "/root/autodl-tmp/piper-sg100-carrot-grasp")
import numpy as np
import isaac.env as ie

W = lambda *a: print(*a, flush=True)
npf = lambda x: np.asarray(x.numpy())

env = ie.PiperVLAEnv(render_res=(320, 180), render=True)
env.rt_subframes = 8
env.render_passes = 1
env.reset()
for _ in range(120):
    env.sim.step()

art = env._art["right"]
idx = env._dof_idx["right"]
n = art.num_dofs
FINGERS = ['thumb_j1', 'thumb_j2', 'thumb_j3', 'index_j1', 'index_j2', 'index_j3',
           'middle_j1', 'middle_j2', 'little_j1', 'little_j2', 'little_j3']
fidx = [idx[f] for f in FINGERS]

# 1) 手指 DOF 增益清零（effort 控制前提，FINDINGS 附注）
k = npf(art.get_dof_gains()[0]).reshape(-1).astype(np.float32).copy()
d = npf(art.get_dof_gains()[1]).reshape(-1).astype(np.float32).copy()
k[fidx] = 0.0
d[fidx] = 0.0
art.set_dof_gains(k, d)
k2, d2 = art.get_dof_gains()
W('gains now k[i2]=', float(npf(k2).reshape(-1)[idx['index_j2']]),
  ' d[i2]=', float(npf(d2).reshape(-1)[idx['index_j2']]),
  ' k[arm joint3]=', float(npf(k2).reshape(-1)[idx['joint3']]))

# 2) 手写 PD：index_j2 -> 50°，其余手指目标保持当前（0）
KP, KD, TMAX = 0.6, 0.02, 0.35     # N·m/rad, N·m·s/rad, N·m（=SG100 执行器 forcerange）
target = npf(art.get_dof_positions())[0].astype(np.float32).copy()
target[idx['index_j2']] = np.radians(50)

traj = []
t0 = time.time()
for tick in range(15):
    for _ in range(24):
        q = npf(art.get_dof_positions())[0].astype(np.float32)
        qd = npf(art.get_dof_velocities())[0].astype(np.float32)
        eff = np.zeros(n, dtype=np.float32)
        err = target[idx['index_j2']] - q[idx['index_j2']]
        eff[idx['index_j2']] = float(np.clip(KP * err - KD * qd[idx['index_j2']], -TMAX, TMAX))
        art.set_dof_efforts(eff[None])
        env.sim.step()
    traj.append(round(np.degrees(float(npf(art.get_dof_positions())[0][idx['index_j2']])), 1))
W('EFFORT_PD traj:', traj, 'wall %.2fs' % (time.time() - t0))
W('VERDICT:', 'WORKS' if traj[-1] > 40 else 'DEAD')
W('PROBE5_DONE')
env.close()
