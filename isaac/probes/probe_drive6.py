"""M1 探针6：阶梯隔离 —— 渲染产品创建 / orchestrator 步进 各自对驱动的影响"""
import os, sys
os.environ.setdefault("ISAAC_RTX_BYPASS_DRIVER_CHECK", "1")
sys.path.insert(0, "/root/autodl-tmp/piper-sg100-carrot-grasp")
import numpy as np
import isaac.env as ie

W = lambda *a: print(*a, flush=True)
npf = lambda x: np.asarray(x.numpy())

env = ie.PiperVLAEnv(render_res=(320, 180), render=False)   # 无渲染产品基础环境
env.reset()
for _ in range(120):
    env.sim.step()

art = env._art["right"]
idx = env._dof_idx["right"]
i2 = idx["index_j2"]

def drive_test(tag):
    tgt = npf(art.get_dof_position_targets())[0].astype(np.float32).copy()
    tgt[i2] = np.radians(50)
    art.set_dof_position_targets(tgt[None])
    traj = []
    for _ in range(8):
        for _ in range(24):
            env.sim.step()
        traj.append(round(np.degrees(float(npf(art.get_dof_positions())[0][i2])), 1))
    # 回零
    tgt[i2] = 0.0
    art.set_dof_position_targets(tgt[None])
    for _ in range(240):
        env.sim.step()
    back = round(np.degrees(float(npf(art.get_dof_positions())[0][i2])), 1)
    W(tag, traj, '回零', back)

drive_test('A_无渲染产品:')

import omni.replicator.core as rep
rp = rep.create.render_product('/World/Cam_head', (320, 180))
W('rp type:', type(rp).__name__, 'methods:', [m for m in dir(rp) if 'unl' in m or 'load' in m or 'destroy' in m or 'dispose' in m])
ann = rep.AnnotatorRegistry.get_annotator('rgb')
ann.attach(rp)

drive_test('B_挂产品未step:')

rep.orchestrator.step(rt_subframes=4)
env.app.update()
data = ann.get_data()
W('frame shape:', None if data is None else np.asarray(data).shape)

drive_test('C_产品+1次step:')

# 销毁渲染产品再试
try:
    rp.destroy()
    W('rp.destroy OK')
except Exception as ex:
    W('destroy fail:', repr(ex)[:80])
try:
    ann.detach()
except Exception:
    pass

drive_test('D_销毁产品后:')
W('PROBE6_DONE')
env.close()
