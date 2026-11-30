"""Right SG100 gripper angles in model radians (not SDK motor radians)."""
import numpy as np

JOINTS = ('thumb_j1', 'thumb_j2', 'thumb_j3', 'index_j1', 'index_j2',
          'index_j3', 'middle_j1', 'middle_j2', 'little_j1', 'little_j2', 'little_j3')
OPEN_DEG = np.array([90, -150, 0, 0, 0, 0, 0, 0, 180, 0, 0.], dtype=float)
REFERENCE_DEG = np.array([90, -90, 50, 0, 50, 50, 50, 50, 180, 50, 50.], dtype=float)
# 50 degrees is an intermediate pose. Full closure stays within model limits.
CLOSED_DEG = np.array([90, -65, 75, 0, 100, 75, 100, 75, 180, 100, 75.], dtype=float)
FROZEN = {'thumb_j1': np.pi/2, 'index_j1': 0., 'little_j1': np.pi}

# Biyi canonical -> this project's original MJCF joint axes. This is a model
# coordinate conversion, not the SDK's motor/user-angle conversion.
BIYI_MODES = {1: 'FREE', 2: 'HAND', 3: 'CLAW', 5: 'PINCH'}
BIYI_REFERENCE = 'https://github.com/YSJHYX/AVP-SG100/tree/fc81a48a1812a32f89be146a791aaa1b19507c87'
BIYI_MODEL_SIGNS = np.array([1, 1, 1, -1, 1, 1, -1, 1, -1, 1, 1.])


def biyi_pose(mode, candidate, closure, limits=None):
    """Apply Biyi 1/2/3/5 semantics, then convert to the installed MJCF domain.

    ``candidate`` is the complete Biyi retargeter's canonical 11D result.
    Modes 3/5 use calibrated index flexion, not thumb/index tip distance.
    """
    if mode not in BIYI_MODES:
        raise ValueError('Hand mode must be 1, 2, 3 or 5')
    q = np.asarray(candidate, dtype=float).copy()
    if q.shape != (11,) or not np.isfinite(q).all() or not np.isfinite(closure):
        raise ValueError('Expected finite canonical hand joints and closure')
    c = float(np.clip(closure, 0., 1.))
    if mode == 2:
        q[[3, 8]] = 0.
    elif mode == 3:
        travel = np.deg2rad(90) * c
        q = np.array([np.pi/2, np.deg2rad(-149)+travel, np.deg2rad(50),
                      0., travel, np.deg2rad(50), -travel, np.deg2rad(50),
                      -3.14, travel, np.deg2rad(50)])
    elif mode == 5:
        travel = (2. - np.deg2rad(30)) * c
        q = np.array([np.pi/2, -2.+travel, np.deg2rad(50), 0., travel,
                      np.deg2rad(50), 0., 0., 0., 0., 0.])
    signs = BIYI_MODEL_SIGNS.copy()
    if limits is not None:
        # Left-hand assets may already use canonical signs on these three
        # one-sided axes. Resolve against their actual finite model ranges.
        for i in (3, 6, 8):
            lo, hi = limits[JOINTS[i]]
            if not np.isfinite([lo, hi]).all() or lo > hi:
                raise ValueError('Invalid model limits: ' + JOINTS[i])
            canonical_direction = 1 if i == 3 else -1
            if lo >= -1e-8:
                signs[i] = canonical_direction
            elif hi <= 1e-8:
                signs[i] = -canonical_direction
    q *= signs
    if limits is not None:
        lo, hi = np.asarray([limits[j] for j in JOINTS]).T
        q = np.clip(q, lo, hi)
    return dict(zip(JOINTS, q))


def slew_pose(current, target, dt, speed=3.):
    """Bound every model-joint target change, including morphology switches."""
    start = np.asarray(current, dtype=float)
    goal = np.array([target[j] for j in JOINTS], dtype=float)
    if start.shape != (11,) or not np.isfinite(start).all() or not np.isfinite(goal).all():
        raise ValueError('Expected eleven finite hand angles')
    if not np.isfinite([dt, speed]).all() or dt <= 0 or speed <= 0:
        raise ValueError('Hand slew time and speed must be positive and finite')
    return dict(zip(JOINTS, start + np.clip(goal-start, -speed*dt, speed*dt)))


class BiyiHandMapper:
    """Use the reference project's feature extraction, calibration and retargeter.

    Only pure hand-mapping modules are imported; no real robot backend is used.
    The source checkout supplies YAML files omitted by upstream's wheel.
    """
    def __init__(self, source=None, calibration=None):
        import hashlib
        from pathlib import Path
        import sys

        if source is not None:
            source = Path(source).resolve()
            if not (source / 'sg100_teleop').is_dir():
                raise FileNotFoundError('Expected an AVP-SG100 source checkout: ' + str(source))
            sys.path.insert(0, str(source))
        try:
            import sg100_teleop
            from sg100_teleop.calibration.io import load_calibration
            from sg100_teleop.control.closure_conditioner import ClosureSignalConditioner
            from sg100_teleop.hand.canonical_hand import CanonicalHandState
            from sg100_teleop.retargeting.sg100_retargeter import SG100Retargeter
            from sg100_teleop.tracking.avp_adapter import AVPHandAdapter
        except ImportError as exc:
            raise RuntimeError('Install AVP-SG100 Biyi and pass --avp-sg100-root /path/to/AVP-SG100') from exc
        root = source or Path(sg100_teleop.__file__).resolve().parents[1]
        self.calibration_path = Path(calibration).resolve() if calibration else root / 'sg100_teleop/config/avp_right_calibration.yaml'
        self.semantics_path = root / 'sg100_teleop/config/sg100_joint_semantics.yaml'
        for path in (self.calibration_path, self.semantics_path):
            if not path.is_file():
                raise FileNotFoundError('Missing Biyi configuration; pass its source checkout and your calibration: ' + str(path))
        self.adapter = AVPHandAdapter(load_calibration(self.calibration_path))
        self.retargeter = SG100Retargeter(self.semantics_path)
        if tuple(self.retargeter.joint_order) != JOINTS:
            raise ValueError('Biyi SG100 joint order differs from this project')
        self.conditioner = ClosureSignalConditioner()
        self.neutral_candidate = self.retargeter.retarget(CanonicalHandState.neutral())
        self.metadata = dict(reference=BIYI_REFERENCE, input='calibrated canonical.index_flexion',
                             canonical_to_default_model_signs=BIYI_MODEL_SIGNS.tolist(),
                             calibration_sha256=hashlib.sha256(self.calibration_path.read_bytes()).hexdigest(),
                             semantics_sha256=hashlib.sha256(self.semantics_path.read_bytes()).hexdigest())
        self.metadata['source_sha256'] = {
            name: hashlib.sha256((root / name).read_bytes()).hexdigest()
            for name in ('sg100_teleop/tracking/avp_hand_adapter.py',
                         'sg100_teleop/tracking/avp_adapter.py',
                         'sg100_teleop/hand/hand_calibration.py',
                         'sg100_teleop/retargeting/sg100_retargeter.py',
                         'sg100_teleop/control/closure_conditioner.py')}

    def neutral(self, mode, limits=None):
        return biyi_pose(mode, self.neutral_candidate, 0., limits)

    def update(self, hand, mode, limits=None):
        canonical = self.adapter.convert(hand)
        features = canonical.as_dict()
        if not np.isfinite(list(features.values())).all():
            raise ValueError('Nonfinite calibrated hand features')
        closure = self.conditioner.update(canonical.index_flexion)
        candidate = self.retargeter.retarget(canonical)
        return biyi_pose(mode, candidate, closure, limits), closure

    def reset(self):
        self.conditioner.reset()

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
