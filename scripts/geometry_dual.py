"""PiperX URDF FK and exact-mirror helpers; CPU static geometry only, no runtime."""
from pathlib import Path
import xml.etree.ElementTree as ET

import numpy as np
import trimesh

from geometry import vec, origin, motion, transform, points

# Exact reflection across the vertical plane x=0 (det=-1, M@M=I). Used to derive the
# left arm and its wrist camera from the right arm for this static preview.
MIRROR_X = np.diag([-1.0, 1.0, 1.0, 1.0])


def mirror_pose(pose: np.ndarray) -> np.ndarray:
    return MIRROR_X @ pose


def mirror_mesh(mesh: trimesh.Trimesh) -> trimesh.Trimesh:
    """Reflect vertices across x=0 and flip winding so normals stay outward."""
    vertices = points(MIRROR_X, mesh.vertices)
    faces = mesh.faces[:, ::-1]
    return trimesh.Trimesh(vertices=vertices, faces=faces, process=False)


def mirror_meshes(visuals: list) -> list:
    return [(name, mirror_mesh(mesh)) for name, mesh in visuals]


def piperx_fk(package: Path, joints: dict, world: np.ndarray) -> tuple:
    """FK over the pinned PiperX URDF, revolute + prismatic, original STL triangles."""
    root = ET.parse(package / "piper_x.urdf").getroot()
    poses = {"world": world}
    visuals = []
    for joint in root.findall("joint"):
        parent = joint.find("parent").get("link")
        child = joint.find("child").get("link")
        pose = poses[parent] @ origin(joint.find("origin"))
        jtype = joint.get("type")
        if jtype in ("revolute", "prismatic"):
            value = joints[joint.get("name")]
            limit = joint.find("limit")
            if not float(limit.get("lower")) <= value <= float(limit.get("upper")):
                raise ValueError(f"PiperX joint out of limits: {joint.get('name')}")
            axis = vec(joint.find("axis").get("xyz"))
            pose = pose @ (motion(axis, value) if jtype == "revolute" else transform(axis * value))
        poses[child] = pose
    for link in root.findall("link"):
        name = link.get("name")
        if name not in poses:
            continue
        for visual in link.findall("visual"):
            spec = visual.find("geometry/mesh")
            if spec is None:
                continue
            path = package / "meshes" / Path(spec.get("filename")).name
            mesh = trimesh.load_mesh(path, process=False)
            scale = vec(spec.get("scale"), "1 1 1")
            mesh.vertices = points(poses[name] @ origin(visual.find("origin")), mesh.vertices * scale)
            visuals.append(("piperx/" + name, mesh))
    return poses, visuals
