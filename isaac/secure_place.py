"""Geometry and motion helpers for physically supported low-height release."""
import numpy as np
from scipy.spatial.transform import Rotation


def smooth_progress(u):
    u=np.asarray(u)
    return u*u*u*(10+u*(-15+6*u))


def body_transform(position,quat_wxyz):
    q=np.asarray(quat_wxyz);T=np.eye(4)
    T[:3,:3]=Rotation.from_quat(q[[1,2,3,0]]).as_matrix();T[:3,3]=position
    return T


def local_object_offset(object_position,flange_position,flange_quat):
    T=body_transform(flange_position,flange_quat)
    return T[:3,:3].T@(np.asarray(object_position)-T[:3,3])


def select_grasp_frame(object_yaw,neutral_rotation,pad_local,carrot_position,solve):
    """Preserve object pose; adapt only wrist yaw when joint limits block alignment."""
    failures=[]
    for degrees in [0,-5,5,-10,10,-15,15]:
        R=Rotation.from_euler('z',object_yaw+np.deg2rad(degrees)).as_matrix()@neutral_rotation
        try:
            seed=None
            for height in [.12,.085,.20]:
                seed=solve(np.asarray(carrot_position)-R@pad_local+[0,0,height],R,seed)
            return R,float(degrees),failures
        except RuntimeError as ex:failures.append(dict(wrist_yaw_offset_deg=degrees,error=str(ex)))
    raise RuntimeError('No safe grasp/lift wrist frame for the unchanged object pose: '+str(failures))


def safe_lowering(carrot_world,hand_world,tray_world,tray_size,target_gap=.006,safety=.003):
    """Conservatively keep hand links above the floor/rim while lowering the object.

    The link XY bounds are a conservative collision-planning envelope, not the
    object-containment success test. All supplied points are actual collision
    hull vertices at measured rigid-body poses.
    """
    T=np.asarray(tray_world);half=np.asarray(tray_size)/2;wall=.008
    def local(v):return (np.asarray(v)-T[:3,3])@T[:3,:3]
    cv=local(carrot_world);bottom=float(cv[:,2].min());floor=-half[2]+wall
    desired=floor+target_gap-bottom;minimum=desired;constraints=[]
    hx,hy=half[:2]
    walls=[[-hx,-hx+wall,-hy,hy],[hx-wall,hx,-hy,hy],[-hx,hx,-hy,-hy+wall],[-hx,hx,hy-wall,hy]]
    for name,points in hand_world.items():
        v=local(points);lo=v.min(0);hi=v.max(0)
        overlap_floor=lo[0]<=hx and hi[0]>=-hx and lo[1]<=hy and hi[1]>=-hy
        if overlap_floor:
            cap=floor+safety-lo[2]
            if cap>minimum:minimum=float(cap);constraints.append(dict(body=name,obstacle='floor',cap_dz_m=float(cap)))
        for x0,x1,y0,y1 in walls:
            if lo[0]<=x1+safety and hi[0]>=x0-safety and lo[1]<=y1+safety and hi[1]>=y0-safety:
                cap=half[2]+safety-lo[2]
                if cap>minimum:minimum=float(cap);constraints.append(dict(body=name,obstacle='rim',cap_dz_m=float(cap)))
    dz=min(0.,float(minimum))
    return T[:3,2]*dz,dict(initial_object_floor_gap_m=bottom-floor,target_gap_m=target_gap,planned_object_floor_gap_m=bottom+dz-floor,translation_m=dz,limiting_contacts=constraints)


def collision_hulls_local(stage):
    from pxr import Usd,UsdGeom,UsdPhysics
    from scipy.spatial import ConvexHull,QhullError
    out={}
    for p in stage.Traverse():
        if not p.IsA(UsdGeom.Mesh) or not p.HasAPI(UsdPhysics.CollisionAPI):continue
        if p.GetAttribute('physics:collisionEnabled').Get() is False:continue
        owner=p
        while owner and not owner.HasAPI(UsdPhysics.RigidBodyAPI):owner=owner.GetParent()
        name=str(owner.GetPath()) if owner else ''
        if '/Arm_right/' not in name or ('/SG100/' not in name and not name.endswith('/flange_link')):continue
        B=np.asarray(UsdGeom.Xformable(owner).ComputeLocalToWorldTransform(Usd.TimeCode.Default())).T
        M=np.asarray(UsdGeom.Xformable(p).ComputeLocalToWorldTransform(Usd.TimeCode.Default())).T
        A=np.linalg.inv(B)@M;v=np.asarray(UsdGeom.Mesh(p).GetPointsAttr().Get())
        out.setdefault(name,[]).append(v@A[:3,:3].T+A[:3,3])
    for name,parts in out.items():
        v=np.unique(np.concatenate(parts),axis=0)
        try:v=v[ConvexHull(v).vertices]
        except QhullError:pass
        out[name]=v
    if not out:raise RuntimeError('No recorded right-hand collision geometry')
    return out
