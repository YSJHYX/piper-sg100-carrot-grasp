"""Grip monitoring in the flange frame; no change to release height or physics."""
import json
from pathlib import Path
import numpy as np
from scipy.spatial.transform import Rotation


def smooth_progress(u):
    u=np.asarray(u)
    return u*u*u*(10+u*(-15+6*u))


def body_transform(position,quat_wxyz):
    q=np.asarray(quat_wxyz);T=np.eye(4)
    T[:3,:3]=Rotation.from_quat(q[[1,2,3,0]]).as_matrix();T[:3,3]=position
    return T


def relative_grip_transform(object_position,object_quat,flange_position,flange_quat):
    C=body_transform(object_position,object_quat);F=body_transform(flange_position,flange_quat)
    T=np.eye(4);T[:3,:3]=F[:3,:3].T@C[:3,:3];T[:3,3]=F[:3,:3].T@(C[:3,3]-F[:3,3])
    return T


def grip_error(current,reference):
    slip=float(np.linalg.norm(current[:3,3]-reference[:3,3]))
    angle=float(Rotation.from_matrix(current[:3,:3]@reference[:3,:3].T).magnitude())
    return slip,angle


def select_grasp_frame(object_yaw,neutral_rotation,pad_local,carrot_position,solve):
    """Change wrist yaw only if joint limits prevent the unchanged object pose."""
    failures=[]
    for degrees in [0,-5,5,-10,10,-15,15]:
        R=Rotation.from_euler('z',object_yaw+np.deg2rad(degrees)).as_matrix()@neutral_rotation
        try:
            seed=None
            for height in [.12,.085,.20]:
                seed=solve(np.asarray(carrot_position)-R@pad_local+[0,0,height],R,seed)
            return R,float(degrees),failures
        except RuntimeError as ex:failures.append(dict(wrist_yaw_offset_deg=degrees,error=str(ex)))
    raise RuntimeError('No safe wrist frame for the unchanged object pose: '+str(failures))


def recorded_grip_quality(folder,write=True):
    """Audit every 240-Hz step from test-lift start until intentional release."""
    import h5py
    folder=Path(folder);m=json.loads((folder/'manifest.json').read_text())
    with np.load(folder/'trace.npz') as t:
        paths=list(t['paths']);ci=paths.index('/World/Carrot')
        fi=next(i for i,p in enumerate(paths) if '/Arm_right/' in p and p.endswith('/flange_link'))
        mask=np.isin(t['phases'][:-1],['lift_attempt','transfer_to_tray'])
        first=int(np.flatnonzero(mask)[0])
        reference=relative_grip_transform(t['positions'][first,ci],t['quaternions'][first,ci],t['positions'][first,fi],t['quaternions'][first,fi])
    slips=[];angles=[];steps=[]
    with h5py.File(folder/m['hdf5'],'r') as f:
        pos=f['raw/physics_240hz/positions'];quat=f['raw/physics_240hz/quaternions']
        for start in range(0,len(pos),256):
            indexes=np.arange(start,min(start+256,len(pos)));select=mask[indexes//10]
            if not select.any():continue
            p=pos[start:start+256][select];q=quat[start:start+256][select]
            F=Rotation.from_quat(q[:,fi][:,[1,2,3,0]]).as_matrix();C=Rotation.from_quat(q[:,ci][:,[1,2,3,0]]).as_matrix()
            offsets=np.einsum('nji,nj->ni',F,p[:,ci]-p[:,fi]);relative=F.transpose(0,2,1)@C
            slips.extend(np.linalg.norm(offsets-reference[:3,3],axis=1).tolist())
            angles.extend(np.rad2deg(Rotation.from_matrix(relative@reference[:3,:3].T).magnitude()).tolist());steps.extend(indexes[select].tolist())
    j=int(np.argmax(slips));k=int(np.argmax(angles))
    result=dict(method='actual object/flange relative rigid transform; all 240Hz poses; reference before the test lift',samples=len(slips),reference_observation=first,max_translation_m=max(slips),p95_translation_m=float(np.percentile(slips,95)),max_rotation_deg=max(angles),max_translation_physics_step=steps[j],max_rotation_physics_step=steps[k],intentional_release_excluded=True)
    if write:(folder/'grip_quality_240hz.json').write_text(json.dumps(result,indent=2))
    return result
