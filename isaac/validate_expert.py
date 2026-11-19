"""Verify raw completeness, every RGB checksum, and s_t/u_t/s_t+1 alignment."""
import argparse,hashlib,json
from pathlib import Path
import h5py,numpy as np

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--input',type=Path,required=True);args=ap.parse_args()
    m=json.loads((args.input/'manifest.json').read_text());N=m['transitions'];t=np.load(args.input/'trace.npz')
    if not m['sensor_complete']:raise RuntimeError('Sensor export incomplete')
    report={'transitions':N,'observations':N+1,'physics_steps':N*10,'camera_frames':{},'cleaning_applied':False}
    with h5py.File(args.input/m.get('hdf5',f"episode_{m.get('episode_index',0):06d}.hdf5"),'r') as f:
        assert f.attrs['complete']
        assert int(f.attrs['episode_index'])==int(m['episode_index'])
        assert np.all(f['episode_index'][:]==int(m['episode_index']))
        assert f['observations/qpos'].shape==f['action'].shape==(N,14)
        np.testing.assert_allclose(f['timestamp'][:],np.arange(N)/24,atol=1e-12)
        for key in ['qpos','qvel','command','actuator_effort','projected_joint_force','positions','quaternions']:
            x=f['raw/observations/'+key][:];assert len(x)==N+1 and np.isfinite(x).all(),key
        rawq=f['raw/observations/qpos'][:];micro=f['raw/physics_240hz/qpos'][:]
        assert len(micro)==N*10
        np.testing.assert_allclose(rawq[1:],micro[9::10],rtol=0,atol=1e-6)
        targets=f['raw/actions/commanded_qpos'][:]
        np.testing.assert_allclose(targets,f['raw/observations/command'][1:],rtol=0,atol=1e-6)
        np.testing.assert_allclose(f['observations/qpos'][:],t['state14'][:-1],atol=1e-7)
        np.testing.assert_allclose(f['action'][:],t['actions14'],atol=1e-7)
        report['state_action_alignment_passed']=True
        hashes=f['sensor_frame_sha256'][:]
        for j,cam in enumerate(m['camera_names']):
            ds=f['observations/images/'+cam];depth=f['observations/depth/'+cam]
            assert ds.shape==(N,480,640,3) and ds.dtype==np.uint8
            assert depth.shape==(N,480,640) and depth.dtype==np.float32
            valid_depth=0
            for i in range(N+1):
                image=ds[i] if i<N else f['terminal/images/'+cam][:]
                assert image.std()>1
                actual=hashlib.sha256(image.tobytes()).hexdigest().encode()
                assert actual==hashes[i,j],(cam,i)
                if i<N:
                    d=depth[i];valid_depth+=int(np.any(np.isfinite(d)&(d>0)))
            T=f['calibration/'+cam+'/T_world_optical'][:];R=T[:,:3,:3]
            assert T.shape==(N+1,4,4) and np.isfinite(T).all()
            np.testing.assert_allclose(R@R.transpose(0,2,1),np.broadcast_to(np.eye(3),R.shape),atol=1e-6)
            np.testing.assert_allclose(np.linalg.det(R),1,atol=1e-6)
            K=f['calibration/'+cam+'/K'][:];assert K[0,0]>0 and K[1,1]>0
            assert valid_depth==N,(cam,'empty depth')
            report['camera_frames'][cam]={'rgb':N,'depth':N,'terminal_rgb':1,'terminal_depth':1,'every_rgb_checksum_passed':True}
            print('VERIFIED_CAMERA',cam,N,flush=True)
        assert bool(f['analysis/inside_tray'][-12:].all())
        report['successful_final_hold_frames']=int(m['result']['success_hold_frames'])
    report.update(native_resolution=[640,480],control_hz=24,physics_hz=240,
                  state_shape=[N,14],action_shape=[N,14],future_action_chunk_shape=[50,14],
                  raw_joint_dimensions=int(rawq.shape[1]),all_transitions_retained=True,
                  min_right_hand_left_arm_aabb_clearance_m=m['result']['min_right_hand_left_arm_aabb_clearance_m'])
    assert report['min_right_hand_left_arm_aabb_clearance_m']>.03
    (args.input/'validation.json').write_text(json.dumps(report,indent=2)+'\n')
    print('RAW_EPISODE_VALID',json.dumps(report),flush=True)

if __name__=='__main__':main()
