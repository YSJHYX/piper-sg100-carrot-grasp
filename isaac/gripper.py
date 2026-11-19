"""Right SG100 gripper angles in model radians (not SDK motor radians)."""
import numpy as np

JOINTS = ('thumb_j1', 'thumb_j2', 'thumb_j3', 'index_j1', 'index_j2',
          'index_j3', 'middle_j1', 'middle_j2', 'little_j1', 'little_j2', 'little_j3')
OPEN_DEG = np.array([90, -150, 0, 0, 0, 0, 0, 0, 180, 0, 0.], dtype=float)
REFERENCE_DEG = np.array([90, -90, 50, 0, 50, 50, 50, 50, 180, 50, 50.], dtype=float)
# 50 degrees is an intermediate pose. Full closure stays within model limits.
CLOSED_DEG = np.array([90, -65, 75, 0, 100, 75, 100, 75, 180, 100, 75.], dtype=float)
FROZEN = {'thumb_j1': np.pi/2, 'index_j1': 0., 'little_j1': np.pi}

def pose(closure):
    g = float(closure)
    if not np.isfinite(g):
        raise ValueError('Non-finite gripper command')
    g = np.clip(g, 0., 1.)
    deg = OPEN_DEG + min(g * 2, 1.) * (REFERENCE_DEG - OPEN_DEG)
    if g > .5:
        deg = REFERENCE_DEG + (g * 2 - 1) * (CLOSED_DEG - REFERENCE_DEG)
    return dict(zip(JOINTS, np.deg2rad(deg)))

def axis_frame(axis):
    """Proper rotation taking USD joint +Z to the MJCF signed axis."""
    from scipy.spatial.transform import Rotation
    a = np.asarray(axis, dtype=float)
    a /= np.linalg.norm(a)
    if np.allclose(a, [0, 0, -1]):
        return np.diag([1., -1., -1.])  # Rx(pi), NOT Rz(pi)
    v = np.cross([0., 0., 1.], a)
    n = np.linalg.norm(v)
    return np.eye(3) if n < 1e-10 else Rotation.from_rotvec(v/n*np.arctan2(n, a[2])).as_matrix()
