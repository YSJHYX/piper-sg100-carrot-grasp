"""Shared rigid-transform primitives; CPU static geometry only, no runtime."""
import numpy as np
from scipy.spatial.transform import Rotation


def vec(text: str | None, default: str = "0 0 0") -> np.ndarray:
    return np.fromstring(text or default, sep=" ")


def transform(xyz=None, rpy=None, quat=None) -> np.ndarray:
    result = np.eye(4)
    if xyz is not None:
        result[:3, 3] = xyz
    if quat is not None:
        w, x, y, z = quat
        result[:3, :3] = Rotation.from_quat([x, y, z, w]).as_matrix()
    elif rpy is not None:
        result[:3, :3] = Rotation.from_euler("xyz", rpy).as_matrix()
    return result


def origin(element) -> np.ndarray:
    if element is None:
        return np.eye(4)
    return transform(vec(element.get("xyz")), vec(element.get("rpy")))


def motion(axis: np.ndarray, angle: float) -> np.ndarray:
    result = np.eye(4)
    result[:3, :3] = Rotation.from_rotvec(axis / np.linalg.norm(axis) * angle).as_matrix()
    return result


def points(matrix: np.ndarray, vertices: np.ndarray) -> np.ndarray:
    return vertices @ matrix[:3, :3].T + matrix[:3, 3]
