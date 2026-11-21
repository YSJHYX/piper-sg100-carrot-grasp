"""Small Isaac 5.1/6.2 differences; no runtime or GPU starts on import."""
import inspect
from importlib.metadata import version
import numpy as np


def require_dof_indices(actual, expected, side):
    """Reject an incomplete PhysX articulation before setting gains or targets."""
    actual = list(actual)
    missing = sorted(set(expected) - set(actual))
    duplicates = sorted({name for name in actual if actual.count(name) > 1})
    if missing or duplicates:
        raise RuntimeError(
            f'{side} articulation is incomplete: missing={missing}, duplicate={duplicates}; '
            f'actual_dof_names={actual}. Check rigid-body hierarchy and joint body targets, '
            'then rebuild through isaac/rebuild_assets.py.')
    return {name: i for i, name in enumerate(actual)}


def set_world_matrix(prim, matrix):
    """Author a world-space rigid pose; descendants keep their local geometry."""
    from pxr import Gf, UsdGeom
    xform = UsdGeom.Xformable(prim)
    op = xform.MakeMatrixXform()
    xform.SetResetXformStack(True)
    op.Set(Gf.Matrix4d(np.asarray(matrix, dtype=float).T.tolist()))


def reset_nested_rigid_bodies(stage, root):
    """Legalize nested rigid bodies without changing any initial world poses.

    Snapshot the entire subtree before changing a parent. Existing reset bodies
    are included, so repeat rebuilds and newly baked fingers are both supported.
    Call only while authoring assets / before physics starts.
    """
    from pxr import Usd, UsdGeom, UsdPhysics
    changes = []
    for prim in Usd.PrimRange(root):
        if not prim.HasAPI(UsdPhysics.RigidBodyAPI):
            continue
        parent = prim.GetParent()
        while parent and not parent.IsPseudoRoot():
            if parent.HasAPI(UsdPhysics.RigidBodyAPI):
                world = UsdGeom.Xformable(prim).ComputeLocalToWorldTransform(Usd.TimeCode.Default())
                changes.append((prim, np.asarray(world).T.copy()))
                break
            parent = parent.GetParent()
    for prim, matrix in changes:
        set_world_matrix(prim, matrix)
    return len(changes)


def validate_rigid_body_joints(stage, root, expected=(), check_frames=True):
    """Validate hierarchy, resolved joint targets and zero-pose joint frames."""
    from pxr import Usd, UsdGeom, UsdPhysics
    movable = []
    for prim in Usd.PrimRange(root):
        if prim.HasAPI(UsdPhysics.RigidBodyAPI):
            current = prim
            while current and not current.IsPseudoRoot():
                xf = UsdGeom.Xformable(current)
                if xf and xf.GetResetXformStack():
                    break
                current = current.GetParent()
                if current and current.HasAPI(UsdPhysics.RigidBodyAPI):
                    raise ValueError(f'Nested rigid body without resetXformStack: {prim.GetPath()}')
        if not prim.IsA(UsdPhysics.Joint):
            continue
        joint = UsdPhysics.Joint(prim)
        frames, bodies = [], []
        for index, rel in enumerate((joint.GetBody0Rel(), joint.GetBody1Rel())):
            targets = rel.GetTargets()
            if len(targets) > 1:
                raise ValueError(f'Multiple body{index} targets: {prim.GetPath()}')
            world = np.eye(4)
            if targets:
                body = stage.GetPrimAtPath(targets[0])
                if not body or not body.HasAPI(UsdPhysics.RigidBodyAPI):
                    raise ValueError(f'Invalid body{index}: {prim.GetPath()} -> {targets}')
                world = np.asarray(UsdGeom.Xformable(body).ComputeLocalToWorldTransform(Usd.TimeCode.Default())).T
                bodies.append(targets[0])
            else:
                bodies.append(None)
            if check_frames:
                pos = prim.GetAttribute(f'physics:localPos{index}').Get()
                q = prim.GetAttribute(f'physics:localRot{index}').Get()
                from scipy.spatial.transform import Rotation
                frame = np.eye(4)
                frame[:3, 3] = pos
                frame[:3, :3] = Rotation.from_quat([*q.GetImaginary(), q.GetReal()]).as_matrix()
                frames.append(world @ frame)
        if bodies == [None, None] or bodies[0] == bodies[1]:
            raise ValueError(f'Invalid joint body pair: {prim.GetPath()} -> {bodies}')
        if check_frames and not np.allclose(frames[0], frames[1], atol=2e-6, rtol=0):
            raise ValueError(f'Joint rest frames do not coincide: {prim.GetPath()}')
        if prim.IsA(UsdPhysics.RevoluteJoint) or prim.IsA(UsdPhysics.PrismaticJoint):
            movable.append(prim.GetName())
            limits = [prim.GetAttribute('physics:' + key + 'Limit').Get() for key in ('lower', 'upper')]
            if not np.isfinite(limits).all() or limits[0] >= limits[1]:
                raise ValueError(f'Invalid finite joint limits: {prim.GetPath()}')
    require_dof_indices(movable, expected, str(root.GetPath()))
    return movable


def isaac_major():
    return int(version('isaacsim').split('.')[0])


def physics_engine():
    from isaacsim.core.simulation_manager import SimulationManager
    query = getattr(SimulationManager, 'get_active_physics_engine', None)
    if query is not None:
        return query()
    if isaac_major() == 5:
        # 5.1 only has the PhysX simulation backend. Its get_backend() selects
        # numpy/torch/warp tensors; that is NOT a physics-engine selector.
        return 'physx'
    raise RuntimeError('Unsupported Isaac version: missing physics engine query')


def require_physx():
    if physics_engine() == 'physx':
        return
    from isaacsim.core.simulation_manager import SimulationManager
    if not SimulationManager.switch_physics_engine('physx'):
        raise RuntimeError('This environment requires the PhysX backend')


def close_sim(app, exit_code=0):
    if 'exit_code' in inspect.signature(app.close).parameters:
        app.close(exit_code=exit_code)
    else:
        app.close()


def place_fixed_base(stage, arm_prim, base_position, base_rotation):
    """Move the arm, reset bodies and canonical world anchor as one rigid unit.

    A reset body ignores ancestor transforms. Capture its old world pose and
    apply the mount delta explicitly, including on repeated placement calls.
    """
    from pxr import Gf, Usd, UsdGeom, UsdPhysics
    from scipy.spatial.transform import Rotation
    xform = UsdGeom.Xformable(arm_prim)
    previous = np.asarray(xform.ComputeLocalToWorldTransform(Usd.TimeCode.Default())).T.copy()
    reset_bodies = [(prim, np.asarray(UsdGeom.Xformable(prim).ComputeLocalToWorldTransform(
        Usd.TimeCode.Default())).T.copy()) for prim in Usd.PrimRange(arm_prim)
        if prim != arm_prim and prim.HasAPI(UsdPhysics.RigidBodyAPI)
        and UsdGeom.Xformable(prim).GetResetXformStack()]
    xform.ClearXformOpOrder()
    xform.AddTranslateOp().Set(Gf.Vec3d(*map(float, base_position)))
    q = Rotation.from_matrix(base_rotation).as_quat()
    xform.AddOrientOp(precision=UsdGeom.XformOp.PrecisionDouble).Set(
        Gf.Quatd(float(q[3]), Gf.Vec3d(*map(float, q[:3]))))
    current = np.asarray(xform.ComputeLocalToWorldTransform(Usd.TimeCode.Default())).T.copy()
    delta = current @ np.linalg.inv(previous)
    for prim, world in reset_bodies:
        set_world_matrix(prim, delta @ world)
    if arm_prim.GetCustomDataByKey('piper_local_layout') not in ('canonical_physx_v1', 'canonical_physx_v2'):
        return
    R = current[:3, :3]
    for prim in Usd.PrimRange(arm_prim):
        if not prim.IsA(UsdPhysics.FixedJoint):
            continue
        joint = UsdPhysics.FixedJoint(prim)
        if joint.GetBody0Rel().GetTargets():
            continue
        # Initial root-to-base origin is stored separately, so repeated placement
        # never accumulates the previous world-space mount transform.
        origin = np.asarray(prim.GetCustomDataByKey('urdf_anchor_xyz'))
        quat = np.asarray(prim.GetCustomDataByKey('urdf_anchor_xyzw'))
        p = current[:3, 3] + R @ origin
        q = Rotation.from_matrix(R @ Rotation.from_quat(quat).as_matrix()).as_quat()
        joint.CreateLocalPos0Attr(Gf.Vec3f(*map(float, p)))
        joint.CreateLocalRot0Attr(Gf.Quatf(float(q[3]), Gf.Vec3f(*map(float, q[:3]))))
