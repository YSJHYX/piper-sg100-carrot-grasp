"""专家 v5：多起点全局 IK + 关节空间插值执行
1. 对悬停/抓取/抬升三个笛卡尔位姿各解全局 IK（30 随机重启）
2. 关节空间线性插值执行（10 物理 step/段）
3. 闭合 → 抬升 → 判定
"""
import sys, faulthandler
faulthandler.dump_traceback_later(120, exit=True)   # 120秒无进展则转储栈退出
sys.path.insert(0, '/root/autodl-tmp/piper-sg100-carrot-grasp')
from isaac.env import PiperVLAEnv, GRIP_CLOSE
import numpy as np
from scipy.spatial.transform import Rotation
from scipy.optimize import least_squares
from geometry import transform as mk_T

SEED = int(sys.argv[1]) if len(sys.argv) > 1 else 0
PITCH_DEG = float(sys.argv[2]) if len(sys.argv) > 2 else -75
ENV_OFF = np.array([0.02, 0.13, 0.05])

env = PiperVLAEnv(render=False)

def bind_grip_material(prim):
    from pxr import UsdShade, Sdf
    mat = UsdShade.Material.Define(env.stage, '/World/Looks/GripMat')
    sh = UsdShade.Shader.Define(env.stage, '/World/Looks/GripMat/Shader')
    sh.CreateIdAttr('Physics')
    sh.CreateInput('constant:staticFriction', Sdf.ValueTypeNames.Float).Set(1.2)
    sh.CreateInput('constant:dynamicFriction', Sdf.ValueTypeNames.Float).Set(1.0)
    sh.CreateInput('constant:restitution', Sdf.ValueTypeNames.Float).Set(0.1)
    mat.CreateSurfaceOutput().ConnectToSource(sh.ConnectableAPI(), 'outputs:out')
    UsdShade.MaterialBindingAPI.Apply(prim).Bind(mat)

def ik_global(T_target, n_restart=30, seed=1):
    lo = [env.jlim[k][0] for k in env.JNAMES]
    hi = [env.jlim[k][1] for k in env.JNAMES]
    rng = np.random.default_rng(seed)

    def residual(q):
        T = env._fk_flange('right', q)
        return np.concatenate([T[:3, 3] - T_target[:3, 3],
                               (T[:3, :3] - T_target[:3, :3]).ravel() * 0.4])

    best, best_cost = None, 1e9
    for _ in range(n_restart):
        q0 = np.array([rng.uniform(l, h) for l, h in zip(lo, hi)])
        try:
            sol = least_squares(residual, q0, bounds=(lo, hi), max_nfev=200)
        except Exception:
            continue
        c = np.linalg.norm(residual(sol.x))
        if c < best_cost:
            best, best_cost = sol.x, c
    return best, best_cost

def run_joints(q_seq, grip=None, steps_per_seg=10):
    for q_t in q_seq:
        env._targets('right', q_arm=q_t, grip=grip)
        for _ in range(steps_per_seg):
            env.sim.step()

def close_grip(max_steps=300):
    env._targets('right', grip=1.0)
    prev = None; still = 0
    for i in range(max_steps):
        env.sim.step()
        if i % 30 == 29:
            cur = env._dof_read('right', ['thumb_j1', 'index_j2'])
            if prev is not None and abs(cur - prev).max() < 0.005:
                still += 1
                if still >= 3: break
            else:
                still = 0
            prev = cur

import time
t0 = time.time()
obs = env.reset(randomize=True, seed=SEED)
print(f"[T] reset {time.time()-t0:.1f}s", flush=True)
bind_grip_material(env.carrot_prim.GetPrim())
bind_grip_material(env.stage.GetPrimAtPath('/World/Table'))
from pxr import Usd
t0 = time.time()
for name, prim in env._hand_prims['right'].items():
    for q in Usd.PrimRange(prim):
        if q.GetTypeName() == 'Mesh':
            bind_grip_material(q)
print(f"[T] 材质绑定 {time.time()-t0:.1f}s", flush=True)

cp = env.carrot_pos().copy()
R = env._wpos_mat(env.carrot_prim)[:3, :3]
ax = R @ np.array([0, 1, 0]); ax[2] = 0; ax /= np.linalg.norm(ax)
yaw = np.arctan2(ax[1], ax[0])
pitch = np.radians(PITCH_DEG)
R_rot = Rotation.from_euler('xyz', [0, 0, yaw]).as_matrix() @ Rotation.from_euler('xyz', [pitch, 0, 0]).as_matrix()
R0 = env._fk_flange('right', np.zeros(6))[:3, :3]   # 零位法兰姿态（世界系）

fl_grasp = cp - R_rot @ ENV_OFF
fl_grasp[2] = max(fl_grasp[2] - 0.04, 0.76)   # 补偿关节斜坡的稳态跟踪滞后(~4cm)
T_g = np.eye(4); T_g[:3, :3] = R_rot @ R0
T_g[:3, 3] = fl_grasp
T_h = T_g.copy(); T_h[2, 3] += 0.18
T_l = T_g.copy(); T_l[2, 3] += 0.12

t0 = time.time()
print("[T] IK开始", flush=True)
q_hover, c1 = ik_global(T_h)
print(f"[T] IK hover {time.time()-t0:.1f}s", flush=True)
t0 = time.time()
q_grasp, c2 = ik_global(T_g, seed=2)
print(f"[T] IK grasp {time.time()-t0:.1f}s", flush=True)
q_lift, c3 = ik_global(T_l, seed=3)
print(f"IK 代价: hover={c1:.4f} grasp={c2:.4f} lift={c3:.4f}")
print(f"法兰目标 {fl_grasp.round(3)} q_grasp={q_grasp.round(2)}")
if min(c1, c2, c3) > 0.05:
    print("IK_FAIL（代价过高）")

# 关节空间执行：当前(≈0) -> hover -> grasp
q_now = env._dof_read('right', env.JNAMES)
seg1 = [q_now + (q_hover - q_now) * (i + 1) / 10 for i in range(10)]
seg2 = [q_hover + (q_grasp - q_hover) * (i + 1) / 16 for i in range(16)]
run_joints(seg1, grip=0.0)
push1 = np.linalg.norm(env.carrot_pos() - cp)
run_joints(seg2, grip=0.0)
qa = env.hold_until('right', q_grasp, grip=0.0)   # 积分保持消除重力垂
push2 = np.linalg.norm(env.carrot_pos() - cp)
qa = env._dof_read('right', env.JNAMES)
print(f"就位 法兰(FK) {env._fk_flange('right', qa)[:3,3].round(3)} 扰动 {push1*1000:.0f}/{push2*1000:.0f}mm")
print(f"q_grasp {q_grasp.round(3)}")
print(f"q_actual {qa.round(3)}  (差 {np.abs(qa - q_grasp).max():.3f} rad)")

close_grip()
c_cl = env.carrot_pos().copy()
j = env._dof_read('right', ['thumb_j1', 'index_j2'])
print(f"闭合 扰动 {np.linalg.norm(c_cl-cp)*1000:.0f}mm 指节 {j.round(2)}")

seg3 = [q_grasp + (q_lift - q_grasp) * (i + 1) / 16 for i in range(16)]
run_joints(seg3, grip=1.0)
qa = env.hold_until('right', q_lift, grip=1.0)
c_end = env.carrot_pos()
dz = c_end[2] - cp[2]
tag = 'GRASP_OK' if dz > 0.05 else ('GRASP_DRAG' if np.linalg.norm(c_end-cp) > 0.05 else 'GRASP_FAIL')
print(f"结果 pitch={PITCH_DEG}°: dz={dz*1000:+.0f}mm 位移 {np.linalg.norm(c_end-cp)*1000:.0f}mm -> {tag}")
for P in (-75, -90):
    import subprocess
print('V5_DONE')
env.close()
