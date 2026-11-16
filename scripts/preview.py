"""Shared CPU software z-buffer rasterizer and procedural carrot mesh."""
import os
from pathlib import Path

os.environ.setdefault("NUMBA_NUM_THREADS", "2")
os.environ.setdefault("OMP_NUM_THREADS", "2")
import numpy as np
from numba import njit
import trimesh

ROOT = Path(__file__).resolve().parents[1]


@njit(cache=True)
def rasterize(triangles, depths, colors, width, height):
    """Orthographic barycentric z-buffer, compiled for the CPU only."""
    rgb = np.full((height, width, 3), 242, dtype=np.uint8)
    zbuffer = np.full((height, width), np.inf)
    for k in range(len(triangles)):
        t = triangles[k]
        x0, y0 = t[0]; x1, y1 = t[1]; x2, y2 = t[2]
        determinant = (y1-y2)*(x0-x2) + (x2-x1)*(y0-y2)
        if abs(determinant) < 1e-8:
            continue
        left = max(0, int(np.floor(min(x0, x1, x2))))
        right = min(width-1, int(np.ceil(max(x0, x1, x2))))
        top = max(0, int(np.floor(min(y0, y1, y2))))
        bottom = min(height-1, int(np.ceil(max(y0, y1, y2))))
        for y in range(top, bottom+1):
            for x in range(left, right+1):
                a = ((y1-y2)*(x+.5-x2) + (x2-x1)*(y+.5-y2))/determinant
                b = ((y2-y0)*(x+.5-x2) + (x0-x2)*(y+.5-y2))/determinant
                c = 1-a-b
                if a >= -1e-7 and b >= -1e-7 and c >= -1e-7:
                    z = a*depths[k, 0]+b*depths[k, 1]+c*depths[k, 2]
                    if z < zbuffer[y, x]:
                        zbuffer[y, x] = z
                        rgb[y, x] = colors[k]
    return rgb


def make_carrot(spec: dict, table_z: float):
    """CC0 胡萝卜模型（poly.pizza 59muuwqSsq），身体缩放至 spec 长度，带叶。
    返回 (身体mesh, 叶mesh)；叶可能为 None。"""
    import numpy as _np
    scene = trimesh.load(str(ROOT / 'assets/objects/carrot_cc0.glb'), force='scene')
    body = scene.geometry['carrot_1'].copy()
    leaf = scene.geometry['carrot_2'].copy()
    scale = (spec['length_m'] - 0.08) / 0.4  # 身体占大头，叶约 0.08 余量
    body.apply_scale(scale); leaf.apply_scale(scale)
    cx, cy = spec['center_xy_m']
    b = body.bounds
    # 轴沿 +Y 横放：对齐到 (cx, cy)，身体从 cy-len/2 延伸，最低点贴桌面
    body.apply_translation([cx - (b[0][0] + b[1][0]) / 2, cy - spec['length_m'] / 2 - b[0][1], table_z - b[0][2]])
    lb = leaf.bounds
    leaf.apply_translation([cx - (lb[0][0] + lb[1][0]) / 2, cy + spec['length_m'] / 2 - lb[0][1], table_z - lb[0][2]])
    return body, leaf
