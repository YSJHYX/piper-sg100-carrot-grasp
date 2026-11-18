import sys
sys.path.insert(0, "/root/autodl-tmp/piper-sg100-carrot-grasp")
from isaac.env import PiperVLAEnv
import numpy as np

env = PiperVLAEnv(render=False)
env.reset()
art = env._art["right"]
idx = {n: i for i, n in enumerate(art.dof_names)}
n = art.num_dofs
i2 = idx["joint2"]

def cmd(t2, steps=240):
    tgt = np.zeros((1, n), dtype=np.float32)
    tgt[0, i2] = t2
    art.set_dof_position_targets(tgt)
    for _ in range(steps):
        env.sim.step()
    p = np.asarray(art.get_dof_positions()[0])
    print(f"目标joint2={t2:.2f} -> 实际={p[i2]:+.3f}  (垂 {t2-p[i2]:+.3f})", flush=True)
    return p[i2]

for t in (1.0, 1.5, 2.0, 2.5, 2.96):
    cmd(t)
print("BIAS_DONE", flush=True)
env.close()
