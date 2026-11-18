"""M1 探针：渲染产品卸载是否恢复 Newton 手指驱动 + 臂/手关节 schema 差异"""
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
i2 = idx["index_j2"]
i_arm = idx["joint3"]

# ---------- schema 差异：臂 joint1 vs 手 index_j2 ----------
for path in ('/World/Arm_right/Physics/joint1', '/World/Arm_right/Physics/index_j2'):
    jp = env.stage.GetPrimAtPath(path)
    md = jp.GetMetadata('apiSchemas')
    apis = list(md.GetAddedOrExplicitItems()) if md is not None else []
    W(path.split('/')[-1], 'apis:', apis)
    for a in ('drive:angular:physics:type', 'drive:angular:physics:stiffness',
              'drive:angular:physics:damping', 'drive:angular:physics:maxForce'):
        at = jp.GetAttribute(a)
        W('   ', a.split(':')[-1], '=', at.Get() if at.IsValid() and at.Get() is not None else None)

def drive_test(tag, n_ticks=10):
    tgt = npf(art.get_dof_position_targets())[0].astype(np.float32).copy()
    tgt[i2] = np.radians(50)
    art.set_dof_position_targets(tgt[None])
    traj = []
    for _ in range(n_ticks):
        for _ in range(24):
            env.sim.step()
        traj.append(round(np.degrees(float(npf(art.get_dof_positions())[0][i2])), 1))
    W(tag, traj)
    return traj[-1]

# ---------- 基线：渲染产品存在 ----------
end = drive_test('BASELINE(products on):')
# 回零
tgt = npf(art.get_dof_position_targets())[0].astype(np.float32).copy()
tgt[i2] = 0.0
art.set_dof_position_targets(tgt[None])
for _ in range(240):
    env.sim.step()
W('after reset-to-0:', round(np.degrees(float(npf(art.get_dof_positions())[0][i2])), 1))

# ---------- 卸载渲染产品 ----------
try:
    env.rp_head.unload()
    W('rp_head.unload OK')
except Exception as ex:
    W('unload fail A:', repr(ex)[:80])
    try:
        import omni.replicator.core as rep
        rep.render_product.unload(env.rp_head)
        W('rep.render_product.unload OK')
    except Exception as ex2:
        W('unload fail B:', repr(ex2)[:80])

end2 = drive_test('AFTER_UNLOAD:')
W('VERDICT:', 'RECOVERED' if end2 > 40 else ('PARTIAL' if end2 > end else 'STILL_DEAD'))
W('PROBE4_DONE')
env.close()
