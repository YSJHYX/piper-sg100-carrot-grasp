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

def horizontal_carrot_rotation(vertices,yaw_deg=0.):
    """Align the asset principal longitudinal axis with world +X, without Rx(90)."""
    from scipy.spatial.transform import Rotation
    _,axes=np.linalg.eigh(np.cov(np.asarray(vertices).T))
    axis=axes[:,-1]
    if axis[1]<0:axis=-axis
    R=Rotation.align_vectors([[1.,0.,0.]],[axis])[0].as_matrix()
    R=Rotation.from_euler('z',float(yaw_deg),degrees=True).as_matrix()@R
    return R,axis

def sample_layout(cfg,randomize=False,seed=None,pose_override=None):
    rng=np.random.default_rng(seed)
    jitter=np.asarray(cfg['carrot'].get('position_jitter_m',.015)) if randomize else 0.
    centre=np.asarray(cfg['carrot']['center_xy_m'])+rng.uniform(-jitter,jitter,size=2)
    yaw_range=cfg['carrot'].get('yaw_range_deg',[0.,0.])
    yaw=float(rng.uniform(*yaw_range)) if randomize else 0.
    if pose_override is not None:
        centre=np.asarray(pose_override['carrot_xy_m'],dtype=float)
        yaw=float(pose_override['carrot_yaw_deg'])
    if not np.isfinite(centre).all() or not np.isfinite(yaw):raise ValueError('Nonfinite spawn pose')
    if yaw<yaw_range[0]-1e-8 or yaw>yaw_range[1]+1e-8:raise ValueError('Yaw outside configured domain')
    bounds=cfg['carrot'].get('centre_bounds_xy_m')
    if bounds is not None and (np.any(centre<np.asarray(bounds)[:,0]) or np.any(centre>np.asarray(bounds)[:,1])):
        raise ValueError('Carrot centre outside right workspace')
    angle=np.deg2rad(yaw)
    return {'carrot_xy_m':centre.tolist(),'tray_xy_m':cfg['box']['center_xy_m'],
            'carrot_axis_world':[float(np.cos(angle)),float(np.sin(angle)),0.],
            'carrot_yaw_deg':yaw,'seed':seed,'position_randomized':bool(randomize),
            'orientation_randomized':bool(randomize and yaw_range[1]>yaw_range[0]),
            'layout_source':'explicit_stratified_plan' if pose_override is not None else 'seeded_uniform'}
