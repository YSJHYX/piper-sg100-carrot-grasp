import os
import io
import json
import time
import threading

os.environ["ISAAC_RTX_BYPASS_DRIVER_CHECK"] = "1"
import sys
sys.path.insert(0, "/root/autodl-tmp/piper-sg100-carrot-grasp")

import numpy as np
from PIL import Image
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

W = lambda *a: print(*a, flush=True)

# ---------- 共享状态（HTTP 线程读，主线程写） ----------
STATE = {"frame": b"", "seq": 0, "lock": threading.Lock(),
         "phase": "booting", "t0": time.time(), "fps": 0.0, "rtf": 0.0,
         "flange": None, "target": None, "err": ""}

def push(arr):
    img = Image.fromarray(np.ascontiguousarray(arr))
    buf = io.BytesIO()
    img.save(buf, "JPEG", quality=80)
    with STATE["lock"]:
        STATE["frame"] = buf.getvalue()
        STATE["seq"] += 1

PAGE = b"""<html><head><title>PiperX + SG100 gripper live</title>
<style>body{background:#161616;color:#ddd;font-family:system-ui,sans-serif;text-align:center;margin:0;padding:12px}
img{max-width:100%;border:1px solid #444;border-radius:4px}h3{margin:6px 0}p{font-size:14px;color:#9ab}</style></head>
<body><h3>PiperX + SG100 gripper demo (Isaac Sim 6.2)</h3>
<img src="/frame.jpg"><p id="s">connecting...</p>
<script>
async function up(){try{const s=await(await fetch('/status')).json();
document.getElementById('s').textContent=
 'seq '+s.seq+' | '+s.phase+' | render '+s.fps+' fps | RTF '+s.rtf+
 ' | flange ['+(s.flange||[]).map(v=>v.toFixed(2))+'] -> ['+(s.target||[]).map(v=>v.toFixed(2))+']';
}catch(e){}}up();setInterval(up,1000);
let cur=null;(async function loop(){try{const b=await(await fetch('/frame.jpg?n='+Math.random())).blob();if(cur)URL.revokeObjectURL(cur);cur=URL.createObjectURL(b);document.images[0].src=cur;}catch(e){}setTimeout(loop,150);})();
</script></body></html>"""

class H(BaseHTTPRequestHandler):
    def log_message(self, *a):
        pass

    def _send(self, code, ctype, body):
        self.send_response(code)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store, no-cache, must-revalidate")
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        try:
            if self.path == "/":
                self._send(200, "text/html; charset=utf-8", PAGE)
            elif self.path.startswith("/frame.jpg"):
                with STATE["lock"]:
                    body = STATE["frame"]
                if body:
                    self._send(200, "image/jpeg", body)
                else:
                    self._send(503, "text/plain", b"no frame yet (still booting)")
            elif self.path == "/status":
                with STATE["lock"]:
                    st = {"seq": STATE["seq"], "phase": STATE["phase"],
                          "fps": round(STATE["fps"], 1), "rtf": round(STATE["rtf"], 2),
                          "flange": STATE["flange"], "target": STATE["target"],
                          "err": STATE["err"],
                          "uptime_s": round(time.time() - STATE["t0"], 1)}
                self._send(200, "application/json", json.dumps(st).encode())
            else:
                self._send(404, "text/plain", b"not found")
        except BrokenPipeError:
            pass

srv = ThreadingHTTPServer(("127.0.0.1", 8093), H)
threading.Thread(target=srv.serve_forever, daemon=True).start()
W("HTTP server on 127.0.0.1:8093 (tunnel: ssh -L 127.0.0.1:8093:127.0.0.1:8093 -p 33434 root@connect.nmb1.seetacloud.com)")

# ---------- Isaac 启动（慢，~2min） ----------
from isaac.env import PiperVLAEnv, CFG

env = PiperVLAEnv(render_res=(960, 540), render=True)
W("render_dead after init:", env._render_dead)
env.rt_subframes = 8   # 直播降采样换帧率（16->8, ~2x）
env.render_passes = 1  # 单遍渲染（3->1，防黑屏保护已在别处验证过）
if env._render_dead:
    STATE["phase"] = "render-dead"
    W("RENDERER DEAD - abort")
    sys.exit(1)
env.reset()
STATE["phase"] = "idle"

top = CFG["table"]["top_z_m"]
cx, cy = CFG["carrot"]["center_xy_m"]
HOVER_Z = top + 0.03 + 0.25          # 萝卜上方 25cm（指尖外旋需净空）

obs = env.get_obs()
f0 = np.asarray(obs["flange"], dtype=float)
HOME = np.array([f0[0], f0[1], f0[2] + 0.05])   # 零位微抬：法兰姿态保持水平（手指朝前）
OVER = np.array([cx, cy, f0[2] + 0.05])          # 平移到萝卜上方，同样保持姿态
HOVER = np.array([cx, cy, HOVER_Z])              # 下降到悬停高度
W("flange0:", f0.round(3).tolist(), "home:", HOME.round(3).tolist())

MAXD = 0.012       # 每动作最大平移 12mm（0.02 会引发 IK 失稳/物理爆）
TOL = 0.012

# ---------- SG100 夹爪化（语义表 joint_order J1..J11）----------
# J1=thumb_j1 J2=thumb_j2 J3=thumb_j3 J4=index_j1 J5=index_j2 J6=index_j3
# J7=middle_j1 J8=middle_j2 J9=little_j1 J10=little_j2 J11=little_j3
# 冻结：J1=90°、J9=-180°（拇指与小指外摆成两爪）、J4=0（index 机械锁定）。
# 张开爪：J2=-149°（机械端点，用户参考 -150）；闭合：J2=-90°，屈指关节 50°
# （J7 为负方向屈指 -> -50°，其余 +50°）。
D2R = np.pi / 180.0
POSE_OPEN = {
    'thumb_j1':  90 * D2R, 'thumb_j2': -149 * D2R, 'thumb_j3': 0.0,
    'index_j1':  0.0, 'index_j2': 0.0, 'index_j3': 0.0,
    'middle_j1': 0.0, 'middle_j2': 0.0,
    'little_j1': 179 * D2R, 'little_j2': 0.0, 'little_j3': 0.0,
}
POSE_CLOSE = {
    'thumb_j1':  90 * D2R, 'thumb_j2': -90 * D2R, 'thumb_j3': 50 * D2R,
    'index_j1':  0.0, 'index_j2': 50 * D2R, 'index_j3': 50 * D2R,
    'middle_j1': 50 * D2R, 'middle_j2': 50 * D2R,
    'little_j1': 179 * D2R, 'little_j2': 50 * D2R, 'little_j3': 50 * D2R,
}
env.hand_pose_override = dict(POSE_OPEN)   # approach/retract 期间 step() 维持张开爪

art_r = env._art["right"]
idx_r = env._dof_idx["right"]

def apply_pose(pose):
    # 运动学直写：渲染环境下 Newton 驱动力只在 orchestrator 调用时生效且速率受限，
    # 视觉演示用 set_dof_positions 斜坡（真抓取需要动力学时再切回驱动物理）
    pos = np.asarray(art_r.get_dof_positions().numpy())[0].astype(np.float32).copy()
    for n, v in pose.items():
        pos[idx_r[n]] = v
    art_r.set_dof_positions(pos[None])

def blend(a, b, f):
    return {k: a[k] + (b[k] - a[k]) * f for k in a}

def ticks(n):
    global sim_t, obs
    for _ in range(n):
        for _ in range(env.PHYS_STEPS_PER_ACTION):
            env.sim.step()
        sim_t += env.PHYS_STEPS_PER_ACTION / 240.0
        obs = env.get_obs()
        push(np.asarray(obs["head"]))
        STATE["flange"] = [round(float(v), 3) for v in obs["flange"]]

def dof_readback(tag):
    q = np.asarray(art_r.get_dof_positions().numpy())[0]
    W(tag, {n: round(float(q[idx_r[n]] * 180 / np.pi), 1) for n in POSE_OPEN})

sim_t = 0.0
wall_t0 = time.time()
fps_n, fps_t = 0, time.time()
cycle = 0

# 开场：从零位平滑张开成夹爪
STATE["phase"] = "claw-open"
zero = {n: 0.0 for n in POSE_OPEN}
for k in range(1, 25):
    apply_pose(blend(zero, POSE_OPEN, k / 24.0))
    ticks(1)
dof_readback("claw OPEN dofs(deg):")

def goto(obs, target):
    """返回 (action, 是否到达)"""
    d = target - np.asarray(obs["flange"], dtype=float)
    if np.linalg.norm(d) < TOL:
        return np.zeros(7), True
    a = np.zeros(7)
    a[:3] = np.clip(d, -MAXD, MAXD)
    return a, False

while True:
    try:
        # --- 循环演示：夹爪张开接近 -> 悬停闭合(夹) -> 张开 -> 原路返回 ---
        cycle += 1
        W(f"=== cycle {cycle}: approach ===")
        for wp, name in ((HOME, "lift"), (OVER, "over"), (HOVER, "descend")):
            STATE["phase"] = name
            STATE["target"] = [round(float(v), 3) for v in wp]
            while True:
                action, done = goto(obs, wp)
                obs, _, _, _ = env.step(action)
                sim_t += env.PHYS_STEPS_PER_ACTION / 240.0
                push(np.asarray(obs["head"]))
                STATE["flange"] = [round(float(v), 3) for v in obs["flange"]]
                fps_n += 1
                now = time.time()
                if now - fps_t >= 2.0:
                    STATE["fps"] = fps_n / (now - fps_t)
                    STATE["rtf"] = sim_t / (now - wall_t0)
                    fps_n, fps_t = 0, now
                    W(f"[{STATE['phase']}] seq={STATE['seq']} fps={STATE['fps']:.1f} rtf={STATE['rtf']:.2f} flange={STATE['flange']}")
                if done:
                    break
        STATE["phase"] = "hover"
        W(f"HOVER reached: {STATE['flange']}")
        Image.fromarray(np.ascontiguousarray(obs["head"])).save("/root/autodl-tmp/stream_snap.png")
        # 闭合（不到底），保持，再张开 —— 夹爪动作
        STATE["phase"] = "claw-close"
        for k in range(1, 21):
            apply_pose(blend(POSE_OPEN, POSE_CLOSE, k / 20.0))
            ticks(1)
        dof_readback("claw CLOSE dofs(deg):")
        STATE["phase"] = "pose-hold"
        ticks(10)
        STATE["phase"] = "claw-open2"
        for k in range(1, 13):
            apply_pose(blend(POSE_CLOSE, POSE_OPEN, k / 12.0))
            ticks(1)
        W(f"=== cycle {cycle}: retract ===")
        for wp, name in ((OVER, "retract-up"), (HOME, "retract-home")):
            STATE["phase"] = name
            STATE["target"] = [round(float(v), 3) for v in wp]
            while True:
                action, done = goto(obs, wp)
                obs, _, _, _ = env.step(action)
                sim_t += env.PHYS_STEPS_PER_ACTION / 240.0
                push(np.asarray(obs["head"]))
                STATE["flange"] = [round(float(v), 3) for v in obs["flange"]]
                if done:
                    break
        STATE["phase"] = "rest"
        for _ in range(10):
            obs, _, _, _ = env.step(np.zeros(7))
            push(np.asarray(obs["head"]))
            time.sleep(0.2)
    except KeyboardInterrupt:
        W("interrupted, closing")
        break
    except Exception as e:
        STATE["err"] = repr(e)[:200]
        W("LOOP ERROR:", repr(e))
        break

env.close()
W("STREAM_EXIT")
