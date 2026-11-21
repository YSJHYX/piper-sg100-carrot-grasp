"""CPU-only arm target control and Manus admission; no Kit/SDK or hardware imports."""
import json
import math
from pathlib import Path
import xml.etree.ElementTree as ET

import numpy as np
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation


def pose_matrix(xyz, rpy_deg):
    values = np.asarray([*xyz, *rpy_deg], dtype=float)
    if values.shape != (6,) or not np.isfinite(values).all():
        raise ValueError('Expected finite XYZ metres and XYZ Euler angles in degrees')
    result = np.eye(4)
    result[:3, 3] = values[:3]
    result[:3, :3] = Rotation.from_euler('xyz', values[3:], degrees=True).as_matrix()
    return result


def checked_pose(value):
    T = np.asarray(value, dtype=float)
    if T.shape != (4, 4) or not np.isfinite(T).all():
        raise ValueError('Invalid target transform')
    R = T[:3, :3]
    if (not np.allclose(T[3], [0, 0, 0, 1], atol=1e-7)
            or not np.allclose(R.T @ R, np.eye(3), atol=1e-6)
            or abs(np.linalg.det(R)-1) > 1e-6):
        raise ValueError('Target must be a rigid pose (unit scale, no shear)')
    return T.copy()


class ArmControl:
    """Explicit preview/commit, bounded IK, smooth joint targets and tracking stop.

    IK checks reachability and limits. This is NOT collision-free path planning;
    PhysX contacts remain enabled. A blocked servo invalidates the active move.
    """
    def __init__(self, fk, limits, initial, velocity=.35):
        self.fk = fk
        self.limits = np.asarray(limits, dtype=float)
        self.velocity = float(velocity)
        if (self.limits.shape != (6, 2) or not np.isfinite(self.limits).all()
                or np.any(self.limits[:, 0] >= self.limits[:, 1]) or not 0 < self.velocity <= 1):
            raise ValueError('Invalid arm limits/velocity')
        self.target = self._joints(initial)
        self.preview = None
        self.moving = False
        self.elapsed = self.duration = self.lag_time = 0.
        self.message = 'WAITING: preview a target, then Move'

    def _joints(self, value):
        q = np.asarray(value, dtype=float)
        if q.shape != (6,) or not np.isfinite(q).all():
            raise ValueError('Expected six finite joint angles')
        return np.clip(q, self.limits[:, 0], self.limits[:, 1])

    def preview_pose(self, value, measured):
        # An unsuccessful/new preview must never leave an old move armed.
        self.preview = None
        T = checked_pose(value)
        # Absolute world envelope for this tabletop; reachability still requires IK.
        if np.any(np.abs(T[:2, 3]) > 1.2) or not .74 <= T[2, 3] <= 1.8:
            raise ValueError('Target outside tabletop preview envelope: |X/Y| <=1.2m, Z=0.74..1.8m')
        q0 = self._joints(measured)
        lo, hi = self.limits[:, 0]+1e-5, self.limits[:, 1]-1e-5
        def residual(q):
            actual = self.fk(q)
            return np.r_[actual[:3, 3]-T[:3, 3],
                         .16*Rotation.from_matrix(T[:3, :3] @ actual[:3, :3].T).as_rotvec()]
        sols = [least_squares(residual, np.clip(seed, lo, hi), bounds=(lo, hi), max_nfev=180)
                for seed in (q0, [0, .6, -1.4, 0, .8, 0], [0, 1.3, -1.8, 0, .5, 0])]
        candidates = []
        for sol in sols:
            actual = self.fk(sol.x)
            pos = float(np.linalg.norm(actual[:3, 3]-T[:3, 3]))
            rot = float(Rotation.from_matrix(T[:3, :3] @ actual[:3, :3].T).magnitude())
            if pos <= .003 and rot <= np.deg2rad(2):
                candidates.append((float(np.linalg.norm(sol.x-q0)), sol.x, pos, rot))
        if not candidates:
            raise ValueError('IK unreachable within 3mm / 2deg; current arm target retained')
        _, q, pos, rot = min(candidates, key=lambda entry: entry[0])
        self.preview = dict(pose=T, q=q.copy(), start=q0.copy(), position_error_m=pos, rotation_error_rad=rot)
        self.message = f'PREVIEW: error {pos*1000:.2f}mm / {np.rad2deg(rot):.2f}deg; click Move'
        return self.preview

    def commit(self, value, measured):
        if self.preview is None:
            raise ValueError('Preview this target before Move')
        T = checked_pose(value)
        if not np.allclose(T, self.preview['pose'], atol=1e-7, rtol=0):
            self.preview = None
            raise ValueError('Target changed; preview again')
        q = self._joints(measured)
        if np.max(np.abs(q-self.preview['start'])) > .04:
            self.preview = None
            raise ValueError('Arm moved after preview; preview again')
        self.start = q.copy()
        self.goal = self.preview['q'].copy()
        # Quintic interpolation max normalized speed=1.875, max acceleration<6.
        distance = float(np.max(np.abs(self.goal-self.start)))
        self.duration = max(.25, 1.875*distance/self.velocity, math.sqrt(6*distance/.7))
        self.elapsed = self.lag_time = 0.
        self.target = q.copy()
        self.moving = True
        self.preview = None
        self.message = 'MOVING'

    def hold(self, measured, reason='HOLD'):
        self.target = self._joints(measured)
        self.moving = False
        self.preview = None
        self.lag_time = 0.
        self.message = reason
        return self.target.copy()

    def tick(self, dt, measured):
        if not math.isfinite(dt) or not 0 < dt <= .05:
            raise ValueError('Invalid control timestep')
        q = self._joints(measured)
        if self.moving or self.message.startswith('TARGET SENT'):
            self.lag_time = self.lag_time+dt if np.max(np.abs(q-self.target)) > .18 else 0.
            if self.lag_time > .25:
                return self.hold(q, 'HOLD: tracking lag/contact; preview again')
            if not self.moving and np.max(np.abs(q-self.target)) < .02:
                self.message = 'ARRIVED: actual joints within tolerance'
        if self.moving:
            self.elapsed = min(self.duration, self.elapsed+dt)
            u = self.elapsed/self.duration
            f = u*u*u*(10+u*(-15+6*u))
            self.target = self.start+(self.goal-self.start)*f
            if self.elapsed >= self.duration:
                self.moving = False
                self.message = 'TARGET SENT: check actual pose/contact'
        return self.target.copy()


class HandAdmission:
    """No retargeting here: admit only the upstream receiver's fresh LIVE targets.

    Explicit enable after startup/dropout. No automatic arm resume on recovery.
    The upstream Commands receiver validates schema, limits and sequence.
    """
    def __init__(self):
        self.enabled = False
        self.status = 'DISABLED'

    def command(self, packet, now_ns):
        if not self.enabled:
            self.status = 'DISABLED'
            return None
        if packet is None:
            self.status = 'WAITING'
            self.enabled = False
            return None
        age = (now_ns-packet['created_monotonic_ns'])/1e9
        state = packet['hands']['right']
        self.status = state['status'] if 0 <= age < .5 else 'STALE'
        if self.status != 'LIVE':
            self.enabled = False
            return None
        return np.asarray(state['positions_rad'], dtype=float).copy()


def check_hand_model(manus_root, local_hand):
    """The same joint/body frames and signed axes are required for target reuse."""
    remote = Path(manus_root)/'simulation/shared/sg100/sg100_hands/right/hand.xml'
    def specs(path):
        return {j.get('name'): (b, j) for b in ET.parse(path).getroot().iter('body') for j in b.findall('joint')}
    a, b = specs(remote), specs(Path(local_hand)/'hand.xml')
    if set(a) != set(b) or len(a) != 11:
        raise ValueError('Manus and scene hand joint sets differ')
    for name in a:
        for i, key, default in [(0, 'pos', '0 0 0'), (0, 'quat', '1 0 0 0'), (1, 'axis', '0 0 1'), (1, 'range', '0 0')]:
            x = np.fromstring(a[name][i].get(key, default), sep=' ')
            y = np.fromstring(b[name][i].get(key, default), sep=' ')
            if x.shape != y.shape or not np.allclose(x, y, atol=1e-7, rtol=0):
                raise ValueError(f'Manus/scene hand mismatch: {name} {key}')
    return list(a)
