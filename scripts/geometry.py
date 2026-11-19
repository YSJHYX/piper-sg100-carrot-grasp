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


def hand_fk(source, joints, world):
    """SG100 hand FK over corrected MJCF body/geom frames, original STL triangles."""
    import xml.etree.ElementTree as ET
    import trimesh
    root = ET.parse(source / "hand.xml").getroot()
    mesh_paths = {m.get("name"): source / "meshes" / m.get("file")
                  for m in root.findall("asset/mesh") if not m.get("name").startswith("right_photo_")}
    poses, visuals = {}, []

    def visit(body, parent):
        pose = parent @ transform(vec(body.get("pos")),
                                  quat=vec(body.get("quat"), "1 0 0 0"))
        for joint in body.findall("joint"):
            q = joints[joint.get("name")]
            lower, upper = vec(joint.get("range"))
            if joint.get('name') == 'little_j1' and upper > 3.13: upper = np.pi
            if joint.get('name') == 'thumb_j2': lower = -np.deg2rad(150)
            if not lower - 1e-7 <= q <= upper + 1e-7:
                raise ValueError(f"SG100 joint out of limits: {joint.get('name')}")
            pivot = vec(joint.get("pos"))
            pose = pose @ transform(pivot) @ motion(vec(joint.get("axis")), q) @ transform(-pivot)
        poses[body.get("name")] = pose
        for geom in body.findall("geom"):
            if geom.get("mesh") not in mesh_paths or "_collision_" not in geom.get("name", ""):
                continue
            mesh = trimesh.load_mesh(mesh_paths[geom.get("mesh")], process=False)
            local = transform(vec(geom.get("pos")), quat=vec(geom.get("quat"), "1 0 0 0"))
            mesh.vertices = points(pose @ local, mesh.vertices)
            visuals.append(("sg100/" + body.get("name"), mesh))
        for child in body.findall("body"):
            visit(child, pose)

    visit(root.find("worldbody/body"), world)
    return poses, visuals
