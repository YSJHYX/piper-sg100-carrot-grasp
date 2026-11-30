"""Project numerical IK over the pinned PiperX URDF, not a vendor SDK solver.

SO(3) orientation error, a small continuity penalty, and optional per-control-step
joint bounds keep a live wrist command from selecting a distant IK branch.
"""
import numpy as np
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation

BACKEND = 'piperx_urdf'


def pose_error(actual, target):
    return (float(np.linalg.norm(actual[:3, 3]-target[:3, 3])),
            float(Rotation.from_matrix(target[:3, :3] @ actual[:3, :3].T).magnitude()))


def solve_flange(fk, target, q0, limits, *, max_nfev=40, rotation_weight=.4,
                 max_joint_step=None, diagnostics=None):
    target = np.asarray(target, dtype=float)
    q0 = np.asarray(q0, dtype=float)
    bounds = np.asarray(limits, dtype=float)
    if (target.shape != (4,4) or q0.shape != (6,) or bounds.shape != (6,2)
            or not np.isfinite(target).all() or not np.isfinite(q0).all()
            or not np.isfinite(bounds).all() or np.any(bounds[:,0] >= bounds[:,1])
            or not np.allclose(target[3], [0,0,0,1])
            or not np.allclose(target[:3,:3].T @ target[:3,:3], np.eye(3), atol=1e-5)
            or np.linalg.det(target[:3,:3]) < .999):
        raise ValueError('PiperX IK requires a finite rigid target, six joints, and finite ordered limits')
    if not np.isfinite(rotation_weight) or rotation_weight <= 0:
        raise ValueError('Orientation weight must be positive and finite')
    lo, hi = bounds.T.copy()
    seed = np.clip(q0, lo+1e-7, hi-1e-7)
    if max_joint_step is not None:
        if not np.isfinite(max_joint_step) or max_joint_step <= 0:
            raise ValueError('Joint step must be positive and finite')
        lo = np.maximum(lo, seed-max_joint_step)
        hi = np.minimum(hi, seed+max_joint_step)
    # Regularize live steps only; startup/diagnostic absolute solves stay exact.
    damping = .002 if max_joint_step is not None else 0.

    def task_residual(q):
        flange = fk(q)
        return np.r_[flange[:3,3]-target[:3,3],
                     Rotation.from_matrix(target[:3,:3] @ flange[:3,:3].T).as_rotvec()*rotation_weight]

    def residual(q):
        return np.r_[task_residual(q), (q-seed)*damping]

    result = least_squares(residual, seed, bounds=(lo,hi), max_nfev=max_nfev)
    candidate = result.x
    before = np.linalg.norm(task_residual(seed))
    after = np.linalg.norm(task_residual(candidate))
    accepted = bool(np.isfinite(candidate).all() and after <= before+1e-9)
    if max_joint_step is not None:
        accepted &= bool(np.max(np.abs(candidate-seed)) <= max_joint_step+1e-8)
    q = candidate if accepted else seed
    position, angle = pose_error(fk(q), target)
    if diagnostics is not None:
        diagnostics.update(accepted=bool(accepted), converged=bool(result.success),
            position_error_m=position, orientation_error_rad=angle,
            joint_step_rad=float(np.max(np.abs(q-seed))), nfev=int(result.nfev),
            limited=max_joint_step is not None,
            at_step_limit=bool(max_joint_step is not None and np.max(np.abs(q-seed)) >= .99*max_joint_step))
    return q
