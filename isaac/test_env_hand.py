"""SG100 集成冒烟测试
A. reset 基础 + qpos 形状(7)
B. 夹爪驱动跟踪：张开->捏合，拇指/食指尖 prim 世界坐标实测接近量（预期 ~95->40mm）
C. 臂动作回归：末端 +X 5cm 法兰到位（原 env 冒烟标准）
D. 抓取尝试：接近萝卜 -> 下降 -> 捏合 -> 抬升，检查萝卜位移
"""
import sys
sys.path.insert(0, '/root/autodl-tmp/piper-sg100-carrot-grasp')
from isaac.env import PiperVLAEnv, GRIP_CLOSE
import numpy as np
from PIL import Image

env = PiperVLAEnv(render_res=(224, 224))
np.save('/root/autodl-tmp/_none.npy', np.zeros(1))  # 确保 autodl-tmp 可写

print('=== A. reset ===')
obs = env.reset()
print('qpos(7):', obs['qpos'], ' head 非黑:', float((obs['head'] > 10).mean()))

def tip(name):
    return env._wpos(env._hand_prims['right'][name])

def save_img(arr, path):
    if arr is not None and arr.size and np.isfinite(arr).any() and float((arr > 10).mean()) > 0:
        Image.fromarray(arr).save(path)
        print('已存', path)
    else:
        print('跳过渲染图（渲染不可用）:', path)

def joint_pos(jname):
    return float(env._dof_read('right', [jname])[0])

print('=== B. 夹爪驱动跟踪 ===')
d0 = np.linalg.norm(tip('thumb_link3') - tip('index_link3'))
j0 = env._dof_read('right', ['thumb_j1', 'index_j2'])
env._set_gripper('right', 1.0)
for _ in range(30):
    env.sim.step()
d1 = np.linalg.norm(tip('thumb_link3') - tip('index_link3'))
j1 = env._dof_read('right', ['thumb_j1', 'index_j2'])
print(f'捏距: 张开 {d0*1000:.1f}mm -> 捏合 {d1*1000:.1f}mm')
print(f'关节角(DOF真实): thumb_j1 {j0[0]:.3f}->{j1[0]:.3f} (目标1.379)  index_j2 {j0[1]:.3f}->{j1[1]:.3f} (目标1.80)')
a1 = joint_pos('thumb_j1'); a2 = joint_pos('index_j2')
print('关节角(物理态) thumb_j1:', None if a1 is None else round(a1,3), '(目标1.379)  index_j2:', None if a2 is None else round(a2,3), '(目标1.80)')
save_img(env.get_obs()['head'], '/root/autodl-tmp/hand_smoke_close.png')
env._set_gripper('right', 0.0)
for _ in range(30):
    env.sim.step()
d2 = np.linalg.norm(tip('thumb_link3') - tip('index_link3'))
print(f'重新张开: {d2*1000:.1f}mm（应回到 ~{d0*1000:.0f}）')

print('=== C. 臂动作回归（+X 5cm）===')
qa0 = env._dof_read('right', env.JNAMES).copy()
f0 = env.get_obs()['flange']
obs, rew, done, info = env.step(np.array([0.05, 0, 0, 0, 0, 0, 0.0]))
err = np.linalg.norm(env.get_obs()['flange'] - f0 - [0.05, 0, 0])
qa1 = env._dof_read('right', env.JNAMES)
print(f'法兰位移误差 {err*1000:.1f}mm  info={info}')
print(f'真实臂关节角变化: {qa1 - qa0}  (应有非零变化)')
print(f'真实关节角: {qa1.round(3)}')

print('=== D. 抓取尝试 ===')
env.reset()
cp = env.carrot_pos().copy()
print('萝卜:', cp.round(3))
# 目标：法兰到萝卜正上方（手在法兰 +Z 前方 0.14m 处，指尖朝下需要 pitch=-90°）
hover = cp + np.array([0, 0, 0.30])
def go(target, n=8, grip=None):
    cur = env.get_obs()['flange']
    for _ in range(n):
        d = (target - env.get_obs()['flange']) / n
        env.step(np.array([*d, 0, 0, 0, grip if grip is not None else 0.0]))
go(hover)
pre = env.carrot_pos().copy()
print('悬停后萝卜位移(应~0):', float(np.linalg.norm(env.carrot_pos() - pre)))
# 下降到捏取高度（指尖接触萝卜体）
go(cp + np.array([0, 0, 0.14]), n=8)
# 捏合 + 短暂等待
for _ in range(6):
    env.step(np.array([0, 0, 0, 0, 0, 0, 1.0]))
save_img(env.get_obs()['head'], '/root/autodl-tmp/hand_smoke_grasp.png')
print('捏合后萝卜位移:', float(np.linalg.norm(env.carrot_pos() - pre)))
# 抬升 15cm
go(env.get_obs()['flange'] + np.array([0, 0, 0.15]), n=8, grip=1.0)
lifted = env.carrot_pos()[2] - pre[2]
print(f'抬升后萝卜 dz = {lifted*1000:.1f}mm（>50mm = 抓起；>0 = 有接触拖动）')
save_img(env.get_obs()['head'], '/root/autodl-tmp/hand_smoke_lift.png')
print('SMOKE_HAND_DONE')
env.close()
