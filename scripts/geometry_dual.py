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


_CHAIN_CACHE = {}


def _chain(package):
    """解析一次 URDF 关节链并缓存（piperx_fk 每次重解析+加载网格，IK 循环下慢 100 倍）"""
    key = str(package)
    if key not in _CHAIN_CACHE:
        root = ET.parse(Path(package) / "piper_x.urdf").getroot()
        out = []
        for joint in root.findall("joint"):
            axis_el = joint.find("axis")
            lim = joint.find("limit")
            out.append((
                joint.find("parent").get("link"), joint.find("child").get("link"),
                origin(joint.find("origin")), joint.get("type"), joint.get("name"),
                (vec(axis_el.get("xyz")) if axis_el is not None else None),
                ((float(lim.get("lower")), float(lim.get("upper"))) if lim is not None else None),
            ))
        _CHAIN_CACHE[key] = out
    return _CHAIN_CACHE[key]


def piperx_fk_poses(package, joints: dict, world: np.ndarray) -> dict:
    """纯位姿 FK（无网格），供 IK/控制循环高频调用"""
    poses = {"world": world}
    for parent, child, org, jtype, name, axis, lim in _chain(package):
        pose = poses[parent] @ org
        if jtype in ("revolute", "prismatic"):
            value = joints[name]
            lo, hi = lim
            if not lo <= value <= hi:
                raise ValueError(f"PiperX joint out of limits: {name}")
            pose = pose @ (motion(axis, value) if jtype == "revolute" else transform(axis * value))
        poses[child] = pose
    return poses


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
