"""Export all raw transitions via the exact LeRobot revision pinned by OpenPI."""
import argparse,json
from pathlib import Path
import h5py,numpy as np

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--input',type=Path,required=True);ap.add_argument('--output',type=Path,required=True)
    args=ap.parse_args()
    if args.output.exists():ap.error('Output must be a new directory; raw data is never overwritten')
    from lerobot.common.datasets.lerobot_dataset import LeRobotDataset
    m=json.loads((args.input/'manifest.json').read_text());cams=m['camera_names'];N=m['transitions']
    if not m['sensor_complete']:raise RuntimeError('Sensors incomplete')
    names=[f'{s}_joint{i}' for s in ('left','right') for i in range(1,8)]
    names[6]='left_closure';names[13]='right_closure'
    features={'observation.state':{'dtype':'float32','shape':(14,),'names':[names]},
              'action':{'dtype':'float32','shape':(14,),'names':[names]}}
    for cam in cams:features['observation.images.'+cam]={'dtype':'image','shape':(3,480,640),'names':['channels','height','width']}
    with h5py.File(args.input/'episode_000000.hdf5','r') as f:
        rawdim=f['raw/observations/qpos'].shape[1]
        for key in ('raw_qpos','raw_qvel','raw_command','raw_actuator_effort','raw_projected_joint_force'):
            features['observation.'+key]={'dtype':'float32','shape':(rawdim,),'names':None}
        ds=LeRobotDataset.create(repo_id='local/piper_sg100_carrot',root=args.output,fps=24,
             robot_type='piperx_sg100',features=features,use_videos=False,image_writer_threads=4)
        rawmap={'raw_qpos':'qpos','raw_qvel':'qvel','raw_command':'command','raw_actuator_effort':'actuator_effort',
                'raw_projected_joint_force':'projected_joint_force'}
        for i in range(N):
            row={'observation.state':f['observations/qpos'][i].astype(np.float32),
                 'action':f['action'][i].astype(np.float32),'task':m['task']}
            for cam in cams:row['observation.images.'+cam]=f['observations/images/'+cam][i].transpose(2,0,1).copy()
            for dest,source in rawmap.items():row['observation.'+dest]=f['raw/observations/'+source][i].astype(np.float32)
            ds.add_frame(row)
            if i%120==0:print('LEROBOT_ADD',i,'/',N,flush=True)
        ds.save_episode()
    loaded=LeRobotDataset('local/piper_sg100_carrot',root=args.output,download_videos=False,
                           delta_timestamps={'action':[i/24 for i in range(50)]})
    row=loaded[min(100,N-51)]
    if tuple(row['observation.state'].shape)!=(14,) or tuple(row['action'].shape)!=(50,14):
        raise RuntimeError('LeRobot action chunk shape mismatch')
    result={'episodes':loaded.num_episodes,'frames':len(loaded),'fps':loaded.fps,
            'state_shape':list(row['observation.state'].shape),'action_chunk_shape':list(row['action'].shape),
            'camera_shapes':{c:list(row['observation.images.'+c].shape) for c in cams},
            'task':row['task'],'all_transitions_exported':len(loaded)==N,
            'lerobot_revision':'0cf864870cf29f4738d3ade893e6fd13fbd7cdb5',
            'cleaning_applied':False}
    (args.output/'conversion_validation.json').write_text(json.dumps(result,indent=2)+'\n')
    print('LEROBOT_EXPORT_DONE',json.dumps(result),flush=True)

if __name__=='__main__':main()
