"""决定性对照：同一 env 内 渲染 on/off 的 index_j2 收敛速度 + gains 回读"""
import os, sys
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

k, d = art.get_dof_gains()
W('gains shapes:', npf(k).shape, npf(d).shape,
  'k[i2]=', float(npf(k).reshape(-1)[i2]), 'd[i2]=', float(npf(d).reshape(-1)[i2]))

def run(tag, render_each_tick):
    tgt = npf(art.get_dof_position_targets())[0].astype(np.float32).copy()
    tgt[i2] = np.radians(50)
    art.set_dof_position_targets(tgt[None])
    traj = []
    for t in range(10):
        for _ in range(24):
            env.sim.step()
        if render_each_tick:
            env.get_obs()
        q = float(npf(art.get_dof_positions())[0][i2])
        traj.append(round(np.degrees(q), 1))
    W(tag, traj)
    # 回零
    tgt[i2] = 0.0
    art.set_dof_position_targets(tgt[None])
    for _ in range(120):
        env.sim.step()

run('RENDER_EACH_TICK', True)
run('NO_RENDER_TICKS', False)
W('PROBE2_DONE')
env.close()
