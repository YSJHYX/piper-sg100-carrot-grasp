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
    """CC-BY 扫描级胡萝卜（Objaverse 50412b64），合并两段，长轴沿+Y，底端贴桌面。"""
    import numpy as _np
    scene = trimesh.util.concatenate([g.copy() for g in trimesh.load(str(ROOT / 'assets/objects/carrot_scan.glb'), force='scene').geometry.values()])
    mesh = scene.duplicate() if hasattr(scene, 'duplicate') else scene.copy()
    axis = mesh.principal_inertia_vectors[0]  # 最小惯性方向=长轴
    mesh.apply_transform(trimesh.geometry.align_vectors(axis, [0, 0, 1.0]))
    L = mesh.bounds[1][2] - mesh.bounds[0][2]
    mesh.apply_scale((spec['length_m'] - 0.05) / L)
    R = trimesh.transformations.rotation_matrix(-_np.pi / 2, [1, 0, 0])  # 长轴 Z→Y
    mesh.apply_transform(R)
    cx, cy = spec['center_xy_m']
    b = mesh.bounds
    mesh.apply_translation([cx - (b[0][0] + b[1][0]) / 2, cy - (b[0][1] + b[1][1]) / 2, table_z - b[0][2]])
    return mesh, None
