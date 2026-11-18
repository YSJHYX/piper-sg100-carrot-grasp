import sys
sys.path.insert(0, "/root/autodl-tmp/piper-sg100-carrot-grasp")
import isaac.env as ie

# 关键变量控制：把双臂基座抬高 0.4m，手远离桌面
LIFT = 0.4
for s in ("right", "left"):
    ie.CFG["arms"][s]["base_xyz_m"][2] += LIFT

import numpy as np
W = lambda *a: print(*a, flush=True)
npf = lambda x: np.asarray(x.numpy())

env = ie.PiperVLAEnv(render=False)
from isaacsim.core.experimental.prims import RigidPrim  # noqa: E402

env.reset()
art = env._art["right"]
names = list(art.dof_names)
n = art.num_dofs
i2 = names.index("joint2")
arm6 = [names.index(j) for j in env.JNAMES]

# stage 遍历找 flange / 指尖真实路径
targets = {}
for p in env.stage.Traverse():
    s = str(p.GetPath())
    for key in ("flange_link", "thumb_link3", "index_link3"):
        if s.endswith("/" + key) and "/Arm_right/" in s:
            targets.setdefault(key, s)
W("paths:", targets)
rps = {}
for k, path in targets.items():
    try:
        rps[k] = RigidPrim(path)
    except Exception as ex:
        W("wrap fail", k, repr(ex)[:60])

def run(steps=240):
    for _ in range(steps):
        env.sim.step()

def snap(tag):
    p = npf(art.get_dof_positions())[0]
    zs = {}
    for k, rp in rps.items():
        try:
            pos, _ = rp.get_world_poses()
            zs[k] = round(float(npf(pos)[0][2]), 3)
        except Exception:
            pass
    W(f"[{tag}] q:", {names[j]: round(float(p[j]), 3) for j in arm6}, "z:", zs)

run(120)
snap("settle")
for t in (1.0, 1.5, 2.0, 2.96):
    tgt = np.zeros((1, n), dtype=np.float32)
    tgt[0, i2] = t
    art.set_dof_position_targets(tgt)
    run(240)
    snap(f"t2={t}")
W("LIFT_DONE")
env.close()
