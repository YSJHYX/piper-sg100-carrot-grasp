"""零位手爪特写 + 关节读回 + 渲染/物理耗时分解"""
import os, sys, time
os.environ["ISAAC_RTX_BYPASS_DRIVER_CHECK"] = "1"
sys.path.insert(0, "/root/autodl-tmp/piper-sg100-carrot-grasp")
import numpy as np
from PIL import Image
import isaac.env as ie

W = lambda *a: print(*a, flush=True)

env = ie.PiperVLAEnv(render_res=(960, 540), render=True)
W("render_dead:", env._render_dead)
if env._render_dead:
    sys.exit(1)
env.reset()
for _ in range(120):
    env.sim.step()

# --- 手指关节读回（看零位是否有垂坠/偏移） ---
art = env._art["right"]
names = list(art.dof_names)
pos = np.asarray(art.get_dof_positions().numpy())[0]
W("right_dof:", {n: round(float(p), 3) for n, p in zip(names, pos)})

# --- 零位手爪特写相机 ---
from scipy.spatial.transform import Rotation
from pxr import UsdGeom, Gf
import omni.replicator.core as rep

def lookat(p, t):
    f = np.asarray(t, float) - np.asarray(p, float); f /= np.linalg.norm(f)
    r = np.cross(f, [0, 0, 1.0]); r /= np.linalg.norm(r)
    u = np.cross(r, f)
    return np.column_stack([r, u, -f])

p = np.array([0.40, 0.06, 1.10]); t = np.array([0.20, -0.13, 0.93])
R = lookat(p, t)
cam = UsdGeom.Camera.Define(env.stage, '/World/Cam_close')
x = UsdGeom.Xformable(cam); x.ClearXformOpOrder()
x.AddTranslateOp().Set(Gf.Vec3d(*p))
q = Rotation.from_matrix(R).as_quat()
x.AddOrientOp().Set(Gf.Quatf(float(q[3]), Gf.Vec3f(*q[:3])))
cam.CreateFocalLengthAttr().Set(26.0)
rp = rep.create.render_product('/World/Cam_close', (960, 540))
ann = rep.AnnotatorRegistry.get_annotator('rgb'); ann.attach(rp)
rep.orchestrator.step(rt_subframes=24)
img = np.asarray(ann.get_data())[..., :3]
Image.fromarray(np.ascontiguousarray(img)).save('/root/autodl-tmp/hand_closeup.png')
W('CLOSEUP_OK')

# --- 耗时分解 ---
t0 = time.time()
for _ in range(50):
    env.sim.step()
W("physics: %.1f ms/step" % ((time.time() - t0) / 50 * 1000))
for sf in (4, 8, 16):
    t0 = time.time()
    for _ in range(5):
        rep.orchestrator.step(rt_subframes=sf)
        ann.get_data()
    W("render sf=%d: %.0f ms/frame" % (sf, (time.time() - t0) / 5 * 1000))
W("PROBE_DONE")
env.close()
