"""几何探针：hold 位下手各部位的真实世界坐标 vs 萝卜"""
import sys
sys.path.insert(0, '/root/autodl-tmp/piper-sg100-carrot-grasp')
from isaac.env import PiperVLAEnv
import numpy as np
from scipy.spatial.transform import Rotation

env = PiperVLAEnv(render=False)
env.reset(randomize=True, seed=0)
cp = env.carrot_pos().copy()
R = env._wpos_mat(env.carrot_prim)[:3, :3]
ax = R @ np.array([0, 1, 0]); ax[2] = 0; ax /= np.linalg.norm(ax)
yaw_ax = np.arctan2(ax[1], ax[0])
print(f"萝卜 {cp.round(3)} 长轴 {ax.round(2)}")

from isaacsim.core.experimental.prims import RigidPrim
arm = env._arms['right']['prim']
names = {}
for p in env.Usd.PrimRange(arm):
    n = p.GetName()
    if n in ('SG100', 'thumb_link1', 'thumb_link3', 'index_link1', 'index_link3',
             'middle_link2', 'little_link3', 'flange_link', 'link6'):
        names[n] = str(p.GetPath())
views = {n: RigidPrim(path) for n, path in names.items()}

def dump(tag):
    print(f"--- {tag} ---")
    print(f"  萝卜中心: {env.carrot_pos().round(3)}")
    for n in ('flange_link', 'link6', 'SG100', 'thumb_link1', 'thumb_link3',
              'index_link1', 'index_link3', 'middle_link2', 'little_link3'):
        if n in views:
            pos, _ = views[n].get_world_poses()
            print(f"  {n:13s} {np.asarray(pos)[0].round(3)}")

def flange():
    return env.get_obs()['flange']

def move_to(pos, rpy_total=None, grip=None, n=8, cap=0.025):
    for i in range(n):
        d = np.clip((np.asarray(pos) - flange()) / max(1, n - i), -cap, cap)
        drot = np.zeros(3) if rpy_total is None else np.asarray(rpy_total) / n
        env.step(np.concatenate([d, drot, [grip if grip is not None else env._grip]]))

dump('零位')
FWD = 0.10
hold = np.array([cp[0] - ax[0]*FWD, cp[1] - ax[1]*FWD, cp[2] + 0.015])
back = -ax * (FWD + 0.06)
move_to(np.array([cp[0]+back[0], cp[1]+back[1], cp[2]+0.10]), rpy_total=[0,0,yaw_ax], grip=0.0, n=12)
move_to(np.array([hold[0], hold[1], cp[2]+0.10]), grip=0.0, n=6)
move_to(hold, grip=0.0, n=6)
dump('hold位(fwd=0.10 h=0.015)')
print('GEOM_DONE')
env.close()
