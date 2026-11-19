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
    deg=np.degrees(t['hand_qpos'])
    errors=np.max(np.abs(deg[frozen][:,[0,3,8]]-[90,0,180]),axis=0)
    hold=np.where(phase=='lift_attempt')[0][-24:]
    clearance=float(bottom[hold].min()-cfg['table']['top_z_m'])
    report['airborne_bottom_clearance_m']=clearance
    report['lifted']=bool(report['carrot_lift_m']>.03 and clearance>.02 and report.get('hold_relative_drift_m',1)<.015)
    report['task_success']=bool(report['lifted'] and report['inside_tray'])
    report['frozen_joint_max_error_deg']=dict(zip(['J1','J4','J9'],map(float,errors)))
    report['actual_hand_min_deg']=dict(zip([f'J{i}' for i in range(1,12)],map(float,deg.min(axis=0))))
    report['actual_hand_max_deg']=dict(zip([f'J{i}' for i in range(1,12)],map(float,deg.max(axis=0))))
    report['finite_trace']=bool(np.isfinite(t['positions']).all() and np.isfinite(t['quaternions']).all() and np.isfinite(deg).all())
    (args.input/'result.json').write_text(json.dumps(report,indent=2)+'\n')
    print(json.dumps(report,indent=2))

if __name__=='__main__':main()
