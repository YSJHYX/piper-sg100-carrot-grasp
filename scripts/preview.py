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
    """Sketchfab CC-BY Realistic Carrot (Ati/azripxd)，长轴沿+Y 横放，总长约 0.22。"""
    import numpy as _np
    mesh = trimesh.load(str(ROOT / 'assets/objects/carrot_ati/scene.gltf'), force='scene').to_mesh()
    L = mesh.bounds[1][1] - mesh.bounds[0][1]
    mesh.apply_scale(0.22 / L)
    cx, cy = spec['center_xy_m']
    b = mesh.bounds
    yv = mesh.vertices[:, 1]
    yth = yv.min() + 0.8 * (yv.max() - yv.min())
    leaf_mask = mesh.triangles_center[:, 1] > yth
    body = mesh.copy(); body.update_faces(~leaf_mask)
    leaf = mesh.copy(); leaf.update_faces(leaf_mask)
    for m2 in (body, leaf):
        b = m2.bounds
        pass
    b = body.bounds  # 用合并前 bounds 平移两段（同一变换）
    off = [cx - (b[0][0] + b[1][0]) / 2, cy - (b[0][1] + b[1][1]) / 2, table_z - mesh.bounds[0][2]]
    body.apply_translation(off); leaf.apply_translation(off)
    return body, (leaf if len(leaf.faces) else None)
