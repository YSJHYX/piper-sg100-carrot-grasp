"""Geometry checks use occupied mesh vertices, never rotated empty AABB corners."""
import numpy as np

def tray_containment(vertices, position, rotation, tray_world, tray_size, tolerance=.002):
    local=(np.asarray(vertices)@rotation.T+position-tray_world[:3,3])@tray_world[:3,:3]
    half=np.asarray(tray_size)/2
    lo,hi=local.min(axis=0),local.max(axis=0)
    wall=.008
    inside=bool(np.all(np.abs(local[:,:2])<=half[:2]-wall+tolerance)
                and lo[2]>=-half[2]+wall-tolerance and hi[2]<=half[2]+tolerance)
    return inside, {'local_min_m':lo.tolist(),'local_max_m':hi.tolist()}

def horizontal_carrot_rotation(vertices):
    """Align the asset principal longitudinal axis with world +X, without Rx(90)."""
    from scipy.spatial.transform import Rotation
    _,axes=np.linalg.eigh(np.cov(np.asarray(vertices).T))
    axis=axes[:,-1]
    if axis[1]<0:axis=-axis
    R=Rotation.align_vectors([[1.,0.,0.]],[axis])[0].as_matrix()
    return R,axis

def sample_layout(cfg,randomize=False,seed=None):
    rng=np.random.default_rng(seed)
    jitter=cfg['carrot'].get('position_jitter_m',.015) if randomize else 0.
    centre=np.asarray(cfg['carrot']['center_xy_m'])+rng.uniform(-jitter,jitter,size=2)
    return {'carrot_xy_m':centre.tolist(),'tray_xy_m':cfg['box']['center_xy_m'],
            'carrot_axis_world':[1.,0.,0.],'seed':seed,'position_randomized':bool(randomize)}
