"""Isaac 5.1 canonical PhysX asset from the pinned URDF, using USD only.

Matches the Geometry/Physics layer layout consumed by the existing SG100 bakers.
URDF transforms, signed joint axes, mass, full inertia tensors and finite limits
are preserved. This is a new local asset build, not a copy of the 6.2 solver run.
"""
from pathlib import Path
import math
import xml.etree.ElementTree as ET
import numpy as np
import trimesh
from scipy.spatial.transform import Rotation
from pxr import Usd, UsdGeom, UsdPhysics, Gf
from gripper import axis_frame


def vector(element, key, default='0 0 0'):
    return np.fromstring(element.get(key, default) if element is not None else default, sep=' ')


def origin(element):
    return vector(element, 'xyz'), Rotation.from_euler('xyz', vector(element, 'rpy')).as_matrix()


def quat(matrix):
    q = Rotation.from_matrix(matrix).as_quat()
    return Gf.Quatf(float(q[3]), Gf.Vec3f(*map(float, q[:3])))


def transform(prim, xyz, rotation):
    x = UsdGeom.Xformable(prim)
    x.AddTranslateOp().Set(Gf.Vec3d(*map(float, xyz)))
    q = Rotation.from_matrix(rotation).as_quat()
    x.AddOrientOp(precision=UsdGeom.XformOp.PrecisionDouble).Set(
        Gf.Quatd(float(q[3]), Gf.Vec3d(*map(float, q[:3]))))


def import_arm(urdf, destination):
    urdf, destination = Path(urdf), Path(destination)
    root = ET.parse(urdf).getroot()
    links = {e.get('name'): e for e in root.findall('link')}
    joints = root.findall('joint')
    parents = {j.find('child').get('link'): j for j in joints}
    if set(links) - set(parents) != {'world'}:
        raise ValueError('Pinned asset must have one world root')
    paths = {'world': '/piper_x/Geometry/world'}
    def path(name):
        if name not in paths:
            paths[name] = path(parents[name].find('parent').get('link')) + '/' + name
        return paths[name]
    for name in links:
        path(name)
    physics_file = destination / 'piper_x/payloads/Physics/physics.usda'
    top_file = destination / 'piper_x/piper_x.usda'
    if physics_file.exists() or top_file.exists():
        raise FileExistsError('Refusing to replace existing arm assets: ' + str(destination))
    # Validate all meshes before creating any output layers.
    for collision in root.findall('link/collision'):
        spec = collision.find('geometry/mesh')
        if spec is None:
            raise ValueError('Pinned PiperX collision must be a mesh')
        file = urdf.parent / 'meshes' / Path(spec.get('filename')).name
        if not file.is_file():
            raise FileNotFoundError(file)
    physics_file.parent.mkdir(parents=True, exist_ok=True)
    stage = Usd.Stage.CreateNew(str(physics_file))
    UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)
    UsdGeom.SetStageMetersPerUnit(stage, 1.)
    asset = UsdGeom.Xform.Define(stage, '/piper_x').GetPrim()
    stage.SetDefaultPrim(asset)
    asset.SetCustomDataByKey('piper_local_layout', 'canonical_physx_v2')
    UsdPhysics.ArticulationRootAPI.Apply(asset)
    UsdGeom.Scope.Define(stage, '/piper_x/Physics')
    for name, link in links.items():
        body = UsdGeom.Xform.Define(stage, paths[name]).GetPrim()
        xyz, R = origin(parents[name].find('origin')) if name in parents else (np.zeros(3), np.eye(3))
        transform(body, xyz, R)
        if name == 'world':
            continue
        UsdPhysics.RigidBodyAPI.Apply(body)
        inertial = link.find('inertial')
        if inertial is None:
            raise ValueError('Missing source mass/inertia: ' + name)
        mass = float(inertial.find('mass').get('value'))
        i = inertial.find('inertia')
        tensor = np.array([[float(i.get(a)) for a in row] for row in
                           [('ixx','ixy','ixz'), ('ixy','iyy','iyz'), ('ixz','iyz','izz')]])
        values, axes = np.linalg.eigh(tensor)
        if mass <= 0 or np.any(values <= 0):
            raise ValueError('Source inertia is not positive definite: ' + name)
        if np.linalg.det(axes) < 0:
            axes[:, -1] *= -1
        com, inertial_R = origin(inertial.find('origin'))
        api = UsdPhysics.MassAPI.Apply(body)
        api.CreateMassAttr(mass)
        api.CreateCenterOfMassAttr(Gf.Vec3f(*map(float, com)))
        api.CreateDiagonalInertiaAttr(Gf.Vec3f(*map(float, values)))
        api.CreatePrincipalAxesAttr(quat(inertial_R @ axes))
        for index, collision in enumerate(link.findall('collision')):
            spec = collision.find('geometry/mesh')
            file = urdf.parent / 'meshes' / Path(spec.get('filename')).name
            mesh = trimesh.load_mesh(file, process=False)
            mesh.apply_scale(vector(spec, 'scale', '1 1 1'))
            shape = UsdGeom.Mesh.Define(stage, paths[name] + f'/collision_{index}')
            shape.CreatePointsAttr([Gf.Vec3f(*map(float, v)) for v in mesh.vertices])
            shape.CreateFaceVertexCountsAttr([3] * len(mesh.faces))
            shape.CreateFaceVertexIndicesAttr(mesh.faces.ravel().astype(int).tolist())
            cpos, cR = origin(collision.find('origin'))
            transform(shape.GetPrim(), cpos, cR)
            UsdPhysics.CollisionAPI.Apply(shape.GetPrim())
            UsdPhysics.MeshCollisionAPI.Apply(shape.GetPrim()).CreateApproximationAttr('convexHull')
            shape.MakeInvisible()
    for source in joints:
        name, kind = source.get('name'), source.get('type')
        parent, child = source.find('parent').get('link'), source.find('child').get('link')
        cls = {'fixed': UsdPhysics.FixedJoint, 'revolute': UsdPhysics.RevoluteJoint,
               'prismatic': UsdPhysics.PrismaticJoint}.get(kind)
        if cls is None:
            raise ValueError('Unsupported or unbounded URDF joint: ' + name)
        joint = cls.Define(stage, '/piper_x/Physics/' + name)
        if parent != 'world':
            joint.CreateBody0Rel().SetTargets([paths[parent]])
        joint.CreateBody1Rel().SetTargets([paths[child]])
        xyz, R = origin(source.find('origin'))
        M = np.eye(3) if kind == 'fixed' else axis_frame(vector(source.find('axis'), 'xyz', '1 0 0'))
        joint.CreateLocalPos0Attr(Gf.Vec3f(*map(float, xyz)))
        joint.CreateLocalRot0Attr(quat(R @ M))
        joint.CreateLocalPos1Attr(Gf.Vec3f(0, 0, 0))
        joint.CreateLocalRot1Attr(quat(M))
        if parent == 'world':
            joint.GetPrim().SetCustomDataByKey('urdf_anchor_xyz', Gf.Vec3d(*map(float, xyz)))
            joint.GetPrim().SetCustomDataByKey('urdf_anchor_xyzw', Gf.Vec4d(*map(float, Rotation.from_matrix(R).as_quat())))
        if kind != 'fixed':
            limit = source.find('limit')
            lo, hi = float(limit.get('lower')), float(limit.get('upper'))
            if not math.isfinite(lo + hi) or lo >= hi:
                raise ValueError('Invalid finite limits: ' + name)
            unit = 180 / math.pi if kind == 'revolute' else 1.
            joint.CreateAxisAttr('Z')
            joint.CreateLowerLimitAttr(lo * unit)
            joint.CreateUpperLimitAttr(hi * unit)
            drive = UsdPhysics.DriveAPI.Apply(joint.GetPrim(), 'angular' if kind == 'revolute' else 'linear')
            drive.CreateTypeAttr('force')
            drive.CreateStiffnessAttr(4000.)
            drive.CreateDampingAttr(400.)
            drive.CreateMaxForceAttr(float(limit.get('effort')))
            drive.CreateTargetPositionAttr(0.)
    from compat import reset_nested_rigid_bodies, validate_rigid_body_joints
    reset_nested_rigid_bodies(stage, asset)
    validate_rigid_body_joints(stage, asset)
    stage.GetRootLayer().Save()
    stage = None
    top = Usd.Stage.CreateNew(str(top_file))
    asset = UsdGeom.Xform.Define(top, '/piper_x').GetPrim()
    top.SetDefaultPrim(asset)
    UsdGeom.SetStageUpAxis(top, UsdGeom.Tokens.z)
    UsdGeom.SetStageMetersPerUnit(top, 1.)
    asset.GetReferences().AddReference('payloads/Physics/physics.usda', '/piper_x')
    variants = asset.GetVariantSets().AddVariantSet('Physics')
    variants.AddVariant('physx')
    variants.SetVariantSelection('physx')
    top.GetRootLayer().Save()
    print('ARM_PHYSX51_BUILT', top_file, flush=True)
    return top_file
