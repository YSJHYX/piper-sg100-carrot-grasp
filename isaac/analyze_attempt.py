"""Audit a recorded attempt from actual transforms, including airborne clearance."""
import argparse
import json
from pathlib import Path
import numpy as np
from scipy.spatial.transform import Rotation
from pxr import Usd,UsdGeom

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--input',type=Path,default=Path(__file__).resolve().parents[1]/'outputs/review_attempt')
    args=ap.parse_args()
    import fcntl
    export_lock=(args.input/'.sensor_export.lock').open('a')
    fcntl.flock(export_lock,fcntl.LOCK_EX)
    t=np.load(args.input/'trace.npz')
    report=json.loads((args.input/'result.json').read_text())
    stage=Usd.Stage.Open(str(args.input/'scene.usdc'))
    cfg=json.loads((Path(__file__).resolve().parents[1]/'config/scene_dual.json').read_text())
    ci=list(t['paths']).index('/World/Carrot')
    v=np.array(UsdGeom.Mesh(stage.GetPrimAtPath('/World/Carrot')).GetPointsAttr().Get())
    q=t['quaternions'][:,ci]
    R=Rotation.from_quat(q[:,[1,2,3,0]]).as_matrix()
    z=np.einsum('nj,vj->nv',R[:,2,:],v)+t['positions'][:,ci,2,None]
    bottom=z.min(axis=1)
    phase=t['phases']
    frozen=np.isin(phase,['orient_gripper','approach_carrot','descend','close_reference_50deg','close_deeper',
                           'lift_attempt','transfer_to_tray','release','return_home_with_frozen_J1_J9'])
    if 'claw_mode' in t:frozen=np.asarray(t['claw_mode'],dtype=bool)
    deg=np.degrees(t['hand_qpos'])
    errors=np.max(np.abs(deg[frozen][:,[0,3,8]]-[90,0,180]),axis=0)
    hold=np.where(phase=='lift_attempt')[0][-24:]
    clearance=float(bottom[hold].min()-cfg['table']['top_z_m'])
    report['airborne_bottom_clearance_m']=clearance
    report['lifted']=bool(report['carrot_lift_m']>.03 and clearance>.02 and report.get('hold_relative_drift_m',1)<.015)
    from task_geometry import tray_containment
    tray=UsdGeom.Xformable(stage.GetPrimAtPath('/World/TrayBody')).ComputeLocalToWorldTransform(Usd.TimeCode.Default())
    T=np.asarray(tray).T
    configpath=args.input/'scene_config.json'
    episodecfg=json.loads(configpath.read_text()) if configpath.exists() else cfg
    inside=np.array([tray_containment(v,t['positions'][i,ci],R[i],T,episodecfg['box']['size_m'])[0] for i in range(len(R))])
    held=0
    for valid in inside[::-1]:
        if not valid:break
        held+=1
    report['inside_tray']=bool(inside[-1])
    report['success_hold_frames']=held
    report['task_success']=bool(report['lifted'] and held>=12)
    report['containment_method']='actual occupied mesh vertices in actual tray frame; no rotated empty-box corners'
    report['containment_contact_tolerance_m']=.002
    report['final_tray_bounds']=tray_containment(v,t['positions'][-1,ci],R[-1],T,episodecfg['box']['size_m'])[1]
    manifestpath=args.input/'manifest.json'
    if manifestpath.exists():
        manifest=json.loads(manifestpath.read_text());manifest['result']=report
        (args.input/'manifest.json').write_text(json.dumps(manifest,indent=2)+'\n')
        import h5py
        with h5py.File(args.input/manifest.get('hdf5',f"episode_{manifest.get('episode_index',0):06d}.hdf5"),'r+') as f:
            if 'analysis/inside_tray' in f:del f['analysis/inside_tray']
            f.create_dataset('analysis/inside_tray',data=inside)
            f['analysis'].attrs['method']='actual vertices, 8mm walls, 2mm contact tolerance; online raw flags preserved'
    report['frozen_joint_max_error_deg']=dict(zip(['J1','J4','J9'],map(float,errors)))
    report['actual_hand_min_deg']=dict(zip([f'J{i}' for i in range(1,12)],map(float,deg.min(axis=0))))
    report['actual_hand_max_deg']=dict(zip([f'J{i}' for i in range(1,12)],map(float,deg.max(axis=0))))
    report['finite_trace']=bool(np.isfinite(t['positions']).all() and np.isfinite(t['quaternions']).all() and np.isfinite(deg).all())
    (args.input/'result.json').write_text(json.dumps(report,indent=2)+'\n')
    print(json.dumps(report,indent=2))

if __name__=='__main__':main()
