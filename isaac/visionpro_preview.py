"""Make a lightweight USDZ-ready scene driven by recorded PhysX transforms."""

from collections import defaultdict

import numpy as np

# AVP applies Rx(-90 degrees) AFTER this Z-up placement: (x,y,z)->(x,z,-y).
# Preserve the scene's physical floor height and put its origin 1.4 m ahead.
DEFAULT_PLACEMENT = (0., 1.4, 0., 0.)


class VisionProPreview:
    def __init__(self, source_stage, body_paths, triangles_per_mesh):
        from pxr import Gf, Sdf, Usd, UsdGeom, UsdShade
        from trimesh import Trimesh
        from trimesh.util import concatenate

        self.Gf = Gf
        self.stage = Usd.Stage.CreateInMemory()
        UsdGeom.SetStageUpAxis(self.stage, UsdGeom.Tokens.z)
        UsdGeom.SetStageMetersPerUnit(self.stage, 1.0)
        world = UsdGeom.Xform.Define(self.stage, '/World')
        self.stage.SetDefaultPrim(world.GetPrim())
        root = '/World/envs/env_0/LiveScene'
        UsdGeom.Xform.Define(self.stage, root)
        cache = UsdGeom.XformCache()
        body_ids = {path: index for index, path in enumerate(body_paths)}
        meshes = defaultdict(list)
        colors = {
            'arm': (0.26, 0.29, 0.33),
            'hand': (0.6, 0.7, 0.8),
            'carrot': (1.0, 0.32, 0.04),
            'table': (0.38, 0.31, 0.24),
            'tray': (0.20, 0.35, 0.36),
        }
        materials = {}
        self.source_triangles = 0
        self.preview_triangles = 0
        for prim in Usd.PrimRange.Stage(source_stage, Usd.TraverseInstanceProxies()):
            if not prim.IsA(UsdGeom.Mesh):
                continue
            mesh = UsdGeom.Mesh(prim)
            if mesh.ComputeVisibility() == 'invisible' or mesh.ComputePurpose() in ('guide', 'proxy'):
                continue
            path = str(prim.GetPath())
            owner = next((str(p) for p in prim.GetPath().GetPrefixes()[::-1] if str(p) in body_ids), None)
            if owner is not None:
                color = 'carrot' if owner == '/World/Carrot' else 'hand' if '/SG100' in path else 'arm'
                key = body_ids[owner]
            elif path.startswith(('/World/Table', '/World/TrayBody/')):
                color = 'table' if path.startswith('/World/Table') else 'tray'
                key = color
            else:
                continue
            points = np.asarray(mesh.GetPointsAttr().Get(), dtype=float)
            counts = np.asarray(mesh.GetFaceVertexCountsAttr().Get())
            indices = np.asarray(mesh.GetFaceVertexIndicesAttr().Get())
            if len(points) == 0 or len(counts) == 0:
                continue
            faces = triangulate(counts, indices)
            if len(faces) == 0:
                continue
            local = cache.GetLocalToWorldTransform(prim)
            if owner is not None:
                local *= cache.GetLocalToWorldTransform(source_stage.GetPrimAtPath(owner)).GetInverse()
            transform = np.asarray(local).T
            points = points @ transform[:3, :3].T + transform[:3, 3]
            if (mesh.GetOrientationAttr().Get() == 'leftHanded') != (np.linalg.det(transform[:3, :3]) < 0):
                faces = faces[:, ::-1]
            original = len(faces)
            simplified = Trimesh(vertices=points, faces=faces, process=True)
            if len(simplified.faces) > triangles_per_mesh:
                simplified = simplify_mesh(simplified, triangles_per_mesh)
            meshes[key].append((color, simplified))
            self.source_triangles += original
        self.body_ops = {}
        self.pose_names = {}
        self.static_pose_names = []
        self.body_paths = list(body_paths)
        if '/World/Carrot' not in body_ids or body_ids['/World/Carrot'] not in meshes:
            raise RuntimeError('Preview scene is missing the moving carrot')
        for key, parts in meshes.items():
            moving = isinstance(key, int)
            name = f'body_{key:02d}' if moving else key
            mesh = UsdGeom.Mesh.Define(self.stage, f'{root}/{name}')
            combined = concatenate([part for _, part in parts])
            mesh.CreatePointsAttr(np.asarray(combined.vertices, dtype=np.float32))
            mesh.CreateFaceVertexCountsAttr([3] * len(combined.faces))
            mesh.CreateFaceVertexIndicesAttr(combined.faces.ravel().tolist())
            mesh.CreateSubdivisionSchemeAttr(UsdGeom.Tokens.none)
            color = 'hand' if any(c == 'hand' for c, _ in parts) else parts[0][0]
            if color not in materials:
                material = UsdShade.Material.Define(self.stage, f'/World/Looks/{color}')
                shader = UsdShade.Shader.Define(self.stage, f'/World/Looks/{color}/Surface')
                shader.CreateIdAttr('UsdPreviewSurface')
                shader.CreateInput('diffuseColor', Sdf.ValueTypeNames.Color3f).Set(Gf.Vec3f(*colors[color]))
                shader.CreateInput('roughness', Sdf.ValueTypeNames.Float).Set(0.7)
                material.CreateSurfaceOutput().ConnectToSource(shader.ConnectableAPI(), 'surface')
                materials[color] = material
            UsdShade.MaterialBindingAPI.Apply(mesh.GetPrim()).Bind(materials[color])
            if moving:
                self.body_ops[key] = (mesh.AddTranslateOp(), mesh.AddOrientOp())
                # RealityKit can retain or collapse empty USD parents. A unique
                # basename matches either hierarchy in the AVP entity mapper.
                self.pose_names[key] = name
            else:
                # Static geometry is already in simulation world coordinates.
                # Identity pose updates apply the SAME AVP placement as the robot.
                self.static_pose_names.append(name)
            self.preview_triangles += len(combined.faces)

    def place(self, positions, quaternions):
        for index, (translate, orient) in self.body_ops.items():
            translate.Set(self.Gf.Vec3d(*map(float, positions[index])))
            w, x, y, z = map(float, quaternions[index])
            orient.Set(self.Gf.Quatf(w, self.Gf.Vec3f(x, y, z)))

    def export_package(self, path):
        """Export identity body nodes: the receiver applies measured world poses.

        AVP multiplies a received pose by the imported local transform. Saving the
        initial world pose here applies it twice and misaligns articulated links.
        """
        import json
        from pathlib import Path
        from pxr import UsdUtils
        path = Path(path)
        for translate, orient in self.body_ops.values():
            translate.Set(self.Gf.Vec3d(0, 0, 0))
            orient.Set(self.Gf.Quatf(1, self.Gf.Vec3f(0, 0, 0)))
        scene = path.with_suffix('.usdc')
        self.stage.GetRootLayer().Export(str(scene))
        if not UsdUtils.CreateNewUsdzPackage(str(scene), str(path)):
            raise RuntimeError('Could not package headset preview')
        manifest = {self.pose_names[i]:dict(source_body=self.body_paths[i],
                    preview_prim=f'/World/envs/env_0/LiveScene/{self.pose_names[i]}') for i in self.body_ops}
        path.with_suffix('.manifest.json').write_text(json.dumps(manifest, indent=2)+'\n')


def triangulate(counts, indices):
    if np.all(counts == 3):
        return indices.reshape(-1, 3)
    faces = []
    for polygon in np.split(indices, np.cumsum(counts)[:-1]):
        faces.extend((polygon[0], polygon[i], polygon[i + 1]) for i in range(1, len(polygon) - 1))
    return np.asarray(faces, dtype=int).reshape(-1, 3)


def simplify_mesh(mesh, budget):
    from trimesh import Trimesh
    from trimesh.creation import box

    try:
        reduced = mesh.simplify_quadric_decimation(face_count=budget, aggression=8)
    except ModuleNotFoundError as error:
        if error.name != 'fast_simplification':
            raise
        # Keep the existing environment: fall through to NumPy vertex clustering.
        reduced = mesh
    if 0 < len(reduced.faces) <= budget:
        return reduced

    # Photo scans can contain disconnected islands that edge collapse cannot join.
    # Cluster nearby vertices and keep the finest result that meets the budget.
    grid = (mesh.vertices - mesh.bounds[0]) / mesh.extents.max()
    for cells in (32, 24, 18, 12, 8, 6, 4, 3, 2):
        _, groups, counts = np.unique(np.floor(grid * cells).astype(int), axis=0,
                                      return_inverse=True, return_counts=True)
        points = np.zeros((len(counts), 3))
        np.add.at(points, groups, mesh.vertices)
        faces = groups[mesh.faces]
        clustered = Trimesh(vertices=points / counts[:, None], faces=faces, process=False)
        clustered.update_faces(clustered.nondegenerate_faces() & clustered.unique_faces())
        if 0 < len(clustered.faces) <= budget:
            clustered.remove_unreferenced_vertices()
            return clustered

    proxy = box(extents=np.maximum(mesh.extents, 0.005 * mesh.extents.max()))
    proxy.apply_translation(mesh.bounds.mean(axis=0))
    return proxy
