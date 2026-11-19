"""Physical quality checks on recorded collision geometry and 240 Hz poses."""
import json
from pathlib import Path
import h5py,numpy as np
from scipy.spatial import ConvexHull,QhullError
from scipy.spatial.transform import Rotation

def hull_vertices(points):
    points=np.unique(np.asarray(points),axis=0)
    if len(points)<5:return points
    try:return points[ConvexHull(points).vertices]
    except QhullError:return points

def recorded_geometry_quality(folder):
    from pxr import Usd,UsdGeom,UsdPhysics
    folder=Path(folder);m=json.loads((folder/'manifest.json').read_text());t=np.load(folder/'trace.npz');paths=list(t['paths']);stage=Usd.Stage.Open(str(folder/'scene.usdc'))
    cfg=json.loads((folder/'scene_config.json').read_text());top=cfg['table']['top_z_m'];hand={}
    for p in stage.Traverse():
        if not p.IsA(UsdGeom.Mesh) or not p.HasAPI(UsdPhysics.CollisionAPI):continue
        if p.GetAttribute('physics:collisionEnabled').Get() is False:continue
        owner=p
        while owner and not owner.HasAPI(UsdPhysics.RigidBodyAPI):owner=owner.GetParent()
        name=str(owner.GetPath()) if owner else ''
        if '/Arm_right/' not in name or ('/SG100/' not in name and not name.endswith('flange_link')):continue
        B=np.asarray(UsdGeom.Xformable(owner).ComputeLocalToWorldTransform(Usd.TimeCode.Default())).T
        T=np.asarray(UsdGeom.Xformable(p).ComputeLocalToWorldTransform(Usd.TimeCode.Default())).T
        v=np.asarray(UsdGeom.Mesh(p).GetPointsAttr().Get());M=np.linalg.inv(B)@T
        hand.setdefault(name,[]).append(v@M[:3,:3].T+M[:3,3])
    hand={k:hull_vertices(np.concatenate(v)) for k,v in hand.items()}
    if not hand:raise RuntimeError('No actual right-hand collision mesh data')
    minimum=float('inf');where=None
    with h5py.File(folder/m['hdf5'],'r') as f:
        for start in range(0,len(f['raw/physics_240hz/positions']),128):
            ps=f['raw/physics_240hz/positions'][start:start+128];qs=f['raw/physics_240hz/quaternions'][start:start+128]
            for name,v in hand.items():
                i=paths.index(name);q=qs[:,i];R=Rotation.from_quat(q[:,[1,2,3,0]]).as_matrix()
                z=np.einsum('ni,vi->nv',R[:,2,:],v)+ps[:,i,2,None]
                gap=z.min(1)-top;j=int(np.argmin(gap))
                if gap[j]<minimum:minimum=float(gap[j]);where={'body':name,'physics_step':start+j}
    ci=paths.index('/World/Carrot');v=hull_vertices(np.asarray(UsdGeom.Mesh(stage.GetPrimAtPath('/World/Carrot')).GetPointsAttr().Get()))
    q=t['quaternions'][:,ci];R=Rotation.from_quat(q[:,[1,2,3,0]]).as_matrix()
    z=np.einsum('ni,vi->nv',R[:,2,:],v)+t['positions'][:,ci,2,None]
    transfer=t['phases']=='transfer_to_tray';held_clear=float((z.min(1)-top)[transfer].min())
    initial=v@R[0].T+t['positions'][0,ci];table_c=np.asarray(cfg['table']['center_m'][:2]);half=np.asarray(cfg['table']['size_m'][:2])/2
    lo=initial[:,:2].min(0);hi=initial[:,:2].max(0)
    inside_right=bool(lo[0]>=.02 and np.all(lo>=table_c-half+.02) and np.all(hi<=table_c+half-.02))
    result=json.loads((folder/'result.json').read_text())
    result.update(min_actual_right_hand_table_gap_m=minimum,min_table_gap_location=where,
                  table_gap_method='actual collision-mesh convex support vertices, all 240Hz rigid poses; not rotated empty AABB corners',
                  min_carrot_bottom_transfer_clearance_m=held_clear,spawn_whole_mesh_in_right_half_table=inside_right)
    freeze=max(result['frozen_joint_max_error_deg'].values())
    result['expert_quality_passed']=bool(result['task_success'] and result['finite_trace'] and inside_right and minimum>=-.002 and held_clear>.02 and freeze<.1 and result['min_right_hand_left_arm_aabb_clearance_m']>.03)
    m['result']=result;(folder/'result.json').write_text(json.dumps(result,indent=2));(folder/'manifest.json').write_text(json.dumps(m,indent=2))
    return result
