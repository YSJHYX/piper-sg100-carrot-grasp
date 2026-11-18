"""策略测试：sim.step 与 app.update 交错是否恢复驱动速度 + 墙钟成本"""
import os, sys, time
os.environ.setdefault("ISAAC_RTX_BYPASS_DRIVER_CHECK", "1")
sys.path.insert(0, "/root/autodl-tmp/piper-sg100-carrot-grasp")
import numpy as np
import isaac.env as ie

W = lambda *a: print(*a, flush=True)
env = ie.PiperVLAEnv(render_res=(320, 180), render=True)
env.rt_subframes = 8
env.render_passes = 1
env.reset()
for _ in range(120):
    env.sim.step()

art = env._art["right"]
idx = env._dof_idx["right"]
i2 = idx["index_j2"]
npf = lambda x: np.asarray(x.numpy())

def set_t():
    tgt = npf(art.get_dof_position_targets())[0].astype(np.float32).copy()
    tgt[i2] = np.radians(50)
    art.set_dof_position_targets(tgt[None])

# A: 每物理步 sim.step + app.update 交错
set_t()
traj = []
t0 = time.time()
for t in range(10):
    for _ in range(24):
        env.sim.step()
        env.app.update()
    q = float(npf(art.get_dof_positions())[0][i2])
    traj.append(round(np.degrees(q), 1))
W('INTERLEAVE traj:', traj, 'wall %.2fs' % (time.time() - t0))

# 回零
tgt = npf(art.get_dof_position_targets())[0].astype(np.float32).copy()
tgt[i2] = 0.0
art.set_dof_position_targets(tgt[None])
for _ in range(240):
    env.sim.step()
    env.app.update()

# B: sim.step x24 后集中 app.update x24
set_t()
traj = []
t0 = time.time()
for t in range(10):
    for _ in range(24):
        env.sim.step()
    for _ in range(24):
        env.app.update()
    q = float(npf(art.get_dof_positions())[0][i2])
    traj.append(round(np.degrees(q), 1))
W('BATCH traj:', traj, 'wall %.2fs' % (time.time() - t0))
W('PROBE3_DONE')
env.close()
