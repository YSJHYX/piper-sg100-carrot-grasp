"""CPU-only FK and original triangle mesh loading; no physics/graphics runtime."""
from pathlib import Path
import xml.etree.ElementTree as ET

import numpy as np
from scipy.spatial.transform import Rotation
import trimesh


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


def piper_fk(package: Path, joints: dict, world: np.ndarray, load_meshes: bool = True) -> tuple:
    root = ET.parse(package / "urdf/piper_description.urdf").getroot()
    poses = {"dummy_link": world}
    for joint in root.findall("joint"):
        child = joint.find("child").get("link")
        if child in ["gripper_base", "link7", "link8"]:
            continue
        parent = joint.find("parent").get("link")
        pose = poses[parent] @ origin(joint.find("origin"))
        if joint.get("type") == "revolute":
            angle = joints[joint.get("name")]
            limit = joint.find("limit")
            if not float(limit.get("lower")) <= angle <= float(limit.get("upper")):
                raise ValueError(f"PiPER joint out of limits: {joint.get('name')}")
            pose = pose @ motion(vec(joint.find("axis").get("xyz")), angle)
        poses[child] = pose
    visuals = []
    for link in root.findall("link") if load_meshes else []:
        name = link.get("name")
        if name not in poses:
            continue
        for visual in link.findall("visual"):
            spec = visual.find("geometry/mesh")
            if spec is None:
                continue
            path = package / "meshes" / Path(spec.get("filename")).name
            scale = vec(spec.get("scale"), "1 1 1")
            mesh = trimesh.load_mesh(path, process=False)
            mesh.vertices = points(poses[name] @ origin(visual.find("origin")), mesh.vertices * scale)
            visuals.append(("piper/" + name, mesh))
    return poses, visuals


def hand_fk(source: Path, joints: dict, world: np.ndarray) -> tuple:
    """Use corrected MJCF body/geom frames, original STL triangles, named angles."""
    root = ET.parse(source / "hand.xml").getroot()
    mesh_paths = {m.get("name"): source / "meshes" / m.get("file")
                  for m in root.findall("asset/mesh") if not m.get("name").startswith("right_photo_")}
    poses, visuals = {}, []

    def visit(body, parent):
        pose = parent @ transform(vec(body.get("pos")),
                                 quat=vec(body.get("quat"), "1 0 0 0"))
        for joint in body.findall("joint"):
            name = joint.get("name")
            q = joints[name]
            lower, upper = vec(joint.get("range"))
            if not lower <= q <= upper:
                raise ValueError(f"SG100 joint out of limits: {name}")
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
