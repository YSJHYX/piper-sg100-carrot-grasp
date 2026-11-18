import sys
sys.path.insert(0, "/root/autodl-tmp/piper-sg100-carrot-grasp")
from isaac.env import PiperVLAEnv
import numpy as np

W = lambda *a: print(*a, flush=True)

env = PiperVLAEnv(render=False)
env.reset()
art = env._art["right"]
names = list(art.dof_names)
n = art.num_dofs
i2 = names.index("joint2")
arm6 = [names.index(j) for j in env.JNAMES]
W("arm6:", [(names[j], j) for j in arm6])

def run(steps=240):
    for _ in range(steps):
        env.sim.step()
    return np.asarray(art.get_dof_positions().numpy())[0]

def set_tgt(t2):
    tgt = np.zeros((1, n), dtype=np.float32)
    tgt[0, i2] = t2
    art.set_dof_position_targets(tgt)

run(120)  # settle

# ---- 1) readback: gains / max efforts / drive types / friction / armature ----
kk, dd = art.get_dof_gains()
kk = np.asarray(kk.numpy())[0]; dd = np.asarray(dd.numpy())[0]
me = np.asarray(art.get_dof_max_efforts().numpy())[0]
dtypes = art.get_dof_drive_types()[0]
fs, fd, fv = art.get_dof_friction_properties()
fs = np.asarray(fs.numpy())[0]; fd = np.asarray(fd.numpy())[0]; fv = np.asarray(fv.numpy())[0]
ar = np.asarray(art.get_dof_armatures().numpy())[0]
W("dof_names :", names)
W("stiffness :", kk.round(1))
W("damping   :", dd.round(1))
W("max_eff   :", me.round(1))
W("drive     :", dtypes)
W("fric s/d/v:", fs.round(2), "/", fd.round(2), "/", fv.round(2))
W("armature  :", ar.round(4))

# ---- 2) equilibrium at target 1.5: what torque is actually applied? ----
set_tgt(1.5)
run(240)
p = np.asarray(art.get_dof_positions().numpy())[0]
g = np.asarray(art.get_dof_gravity_compensation_forces().numpy())[0]
pj = np.asarray(art.get_dof_projected_joint_forces().numpy())[0]
e = np.asarray(art.get_dof_efforts().numpy())[0]
W(f"[t2=1.5] actual={p[i2]:+.3f} droop={1.5 - p[i2]:+.3f}")
W(f"         gcomp={g[i2]:+.2f}  drive_effort={e[i2]:+.2f}  proj_force={pj[i2]:+.2f}")
W("         gcomp(arm6)=", g[arm6].round(2))

# ---- 3) experiment A: max_effort sweep at target 1.5 ----
for mev in (100., 1000., 10000.):
    art.set_dof_max_efforts(np.full((1, n), mev, dtype=np.float32))
    run(240)
    p = np.asarray(art.get_dof_positions().numpy())[0]
    W(f"[A] max_eff={mev:>7.0f} -> j2={p[i2]:+.3f} droop={1.5 - p[i2]:+.3f}")

# ---- 4) experiment B: explicit PD + gravity feedforward, joint2 only, target 1.5 ----
art.set_dof_max_efforts(np.full((1, n), 10000., dtype=np.float32))
art.set_dof_gains(np.zeros((1, 1), dtype=np.float32), np.zeros((1, 1), dtype=np.float32), dof_indices=[i2])
kp, kd = 4000., 400.
for _ in range(240):
    q = np.asarray(art.get_dof_positions().numpy())[0]
    v = np.asarray(art.get_dof_velocities().numpy())[0]
    g = np.asarray(art.get_dof_gravity_compensation_forces().numpy())[0]
    tau = kp * (1.5 - q[i2]) - kd * v[i2] + g[i2]
    art.set_dof_efforts(np.array([[tau]], dtype=np.float32), dof_indices=[i2])
    env.sim.step()
p = np.asarray(art.get_dof_positions().numpy())[0]
W(f"[B explicit PD+gFF j2, t=1.5] j2={p[i2]:+.3f} droop={1.5 - p[i2]:+.3f}")

# ---- 5) experiment C: explicit PD + gFF on all 6 arm joints, hard case t2=2.5 ----
art.set_dof_gains(np.zeros((1, len(arm6)), dtype=np.float32), np.zeros((1, len(arm6)), dtype=np.float32),
                  dof_indices=arm6)
tq = np.zeros(n, dtype=np.float32)
tq[i2] = 2.5
for _ in range(240):
    q = np.asarray(art.get_dof_positions().numpy())[0]
    v = np.asarray(art.get_dof_velocities().numpy())[0]
    g = np.asarray(art.get_dof_gravity_compensation_forces().numpy())[0]
    tau = np.clip(kp * (tq[arm6] - q[arm6]) - kd * v[arm6] + g[arm6], -200., 200.)
    eff = np.zeros((1, n), dtype=np.float32)
    eff[0, arm6] = tau.astype(np.float32)
    art.set_dof_efforts(eff, dof_indices=arm6)
    env.sim.step()
p = np.asarray(art.get_dof_positions().numpy())[0]
W(f"[C 6-joint PD+gFF, t2=2.5] j2={p[i2]:+.3f} droop={2.5 - p[i2]:+.3f}")
W("    arm q:", {names[j]: round(float(p[j]), 3) for j in arm6})
W("DRIVE_DONE")
env.close()
