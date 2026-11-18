import sys
sys.path.insert(0, "/root/autodl-tmp/piper-sg100-carrot-grasp")
import isaac.env as ie
import numpy as np
from PIL import Image
env = ie.PiperVLAEnv(render_res=(960, 540), render=True)
env.reset()
for _ in range(120):
    env.sim.step()
obs = env.get_obs()
Image.fromarray(np.ascontiguousarray(obs["head"])).save("/root/autodl-tmp/visual_check.png")
print("VISUAL_OK")
env.close()
