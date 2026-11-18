"""index_j2 单关节追踪探针：定位屈指 ~7° 卡死的真因"""
import os, sys
os.environ.setdefault("ISAAC_RTX_BYPASS_DRIVER_CHECK", "1")
sys.path.insert(0, "/root/autodl-tmp/piper-sg100-carrot-grasp")
import numpy as np
import isaac.env as ie

W = lambda *a: print(*a, flush=True)
env = ie.PiperVLAEnv(render=False)
env.reset()
for _ in range(120):
    env.sim.step()

art = env._art["right"]
idx = env._dof_idx["right"]
i2 = idx["index_j2"]

# 1) live 组合后的 drive 属性（含 env._setup_hand overs）
jp = env.stage.GetPrimAtPath('/World/Arm_right/Physics/index_j2')
for a in ('drive:angular:physics:stiffness', 'drive:angular:physics:damping',
          'drive:angular:physics:maxForce', 'drive:angular:physics:type'):
    attr = jp.GetAttribute(a)
    W('attr', a, '=', attr.Get() if attr.IsValid() else 'MISSING')

# 2) tensor 增益回读
try:
    k, d = art.get_dof_gains()
    W('tensor gains k[i2]=', float(np.asarray(k.numpy())[i2]), ' d[i2]=', float(np.asarray(d.numpy())[i2]))
except Exception as ex:
    W('gains read fail', repr(ex)[:80])

# 3) 轨迹：target 50°，每 24 物理步读一次
npf = lambda x: np.asarray(x.numpy())
tgt = npf(art.get_dof_position_targets())[0].astype(np.float32).copy()
tgt[i2] = np.radians(50)
art.set_dof_position_targets(tgt[None])
W('target readback deg:', round(float(np.degrees(npf(art.get_dof_position_targets())[0][i2])), 1))
traj = []
for s in range(10):
    for _ in range(24):
        env.sim.step()
    q = float(npf(art.get_dof_positions())[0][i2])
    traj.append(round(np.degrees(q), 1))
W('traj deg:', traj)

# 4) maxForce 运行时提升对照
attr = jp.GetAttribute('drive:angular:physics:maxForce')
attr.Set(1e4)
for s in range(10):
    for _ in range(24):
        env.sim.step()
q = float(npf(art.get_dof_positions())[0][i2])
W('after maxForce=1e4 deg:', round(np.degrees(q), 1))
W('PROBE_DONE')
env.close()
