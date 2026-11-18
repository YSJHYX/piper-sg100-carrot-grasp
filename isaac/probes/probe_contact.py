import sys
sys.path.insert(0, "/root/autodl-tmp/piper-sg100-carrot-grasp")
from isaac.env import PiperVLAEnv
import numpy as np

W = lambda *a: print(*a, flush=True)
npf = lambda x: np.asarray(x.numpy())

env = PiperVLAEnv(render=False)  # 构造时创建 SimulationApp
from isaacsim.core.experimental.prims import RigidPrim  # noqa: E402
env.reset()
art = env._art["right"]
names = list(art.dof_names)
n = art.num_dofs
i2 = names.index("joint2")
arm6 = [names.index(j) for j in env.JNAMES]
links = list(art.link_names)
W("links:", links)

table = RigidPrim("/World/Table")
table.set_enabled_contact_tracking(True)

pose_prims = {}
for cand in links:
    try:
        rp = RigidPrim(f"/World/Arm_right/{cand}")
        pose_prims[cand] = rp
    except Exception as ex:
        W("wrap fail", cand, repr(ex)[:80])
W("wrapped:", list(pose_prims))

def run(steps=240):
    for _ in range(steps):
        env.sim.step()

def snap(tag):
    p = npf(art.get_dof_positions())[0]
    f = npf(table.get_net_contact_forces())[0]
    W(f"[{tag}] arm q:", {names[j]: round(float(p[j]), 3) for j in arm6})
    W(f"      table contact F = {f.round(2)}  |F|={float(np.linalg.norm(f)):.2f}")
    for k, rp in list(pose_prims.items())[:8]:
        try:
            pos, _ = rp.get_world_poses()
            z = float(npf(pos)[0][2])
            if z < 0.80:  # only report links near/below table top
                W(f"      {k}: z={z:.3f}")
        except Exception as ex:
            W(f"      pose fail {k}", repr(ex)[:60])

run(120)
snap("settle")

for t in (0.5, 1.0, 1.5, 2.0):
    tgt = np.zeros((1, n), dtype=np.float32)
    tgt[0, i2] = t
    art.set_dof_position_targets(tgt)
    run(240)
    snap(f"t2={t}")
W("CONTACT_DONE")
env.close()
