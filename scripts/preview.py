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


def make_carrot(spec: dict, table_z: float) -> trimesh.Trimesh:
    vertices, faces = [], []
    segments = 48
    # Six rings form a simple carrot-like, convex tapered solid, axis world +Y.
    for y, r in [(-.5, .80), (-.40, 1.0), (-.12, .90), (.15, .67), (.39, .38), (.5, spec["tip_radius_m"]/spec["base_radius_m"])]:
        for angle in np.arange(segments)*2*np.pi/segments:
            vertices.append([r*spec["base_radius_m"]*np.cos(angle), y*spec["length_m"], r*spec["base_radius_m"]*np.sin(angle)])
    for ring in range(5):
        for j in range(segments):
            a=ring*segments+j; b=ring*segments+(j+1)%segments
            faces.extend([[a,b,b+segments],[a,b+segments,a+segments]])
    mesh = trimesh.Trimesh(vertices=vertices, faces=faces, process=False).convex_hull
    mesh.apply_translation([*spec["center_xy_m"], table_z-mesh.bounds[0,2]])
    return mesh
