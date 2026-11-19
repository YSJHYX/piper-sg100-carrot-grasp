"""Export all raw transitions via the exact LeRobot revision pinned by OpenPI."""
import argparse,json,os,gc,shutil
from pathlib import Path
import h5py,numpy as np

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--input',type=Path,required=True);ap.add_argument('--output',type=Path,required=True)
    ap.add_argument('--prune-cache',action='store_true',help='Release reconstructible Arrow caches between loads on limited disks')
    args=ap.parse_args()
    cache=args.output.resolve().parent.parent/'cache/huggingface_datasets'
    cache.mkdir(parents=True,exist_ok=True)
    os.environ.setdefault('HF_DATASETS_CACHE',str(cache))
    def prune():
        if not args.prune_cache:return
        actual=Path(os.environ['HF_DATASETS_CACHE']).resolve()
        for info in list(actual.glob('parquet/**/dataset_info.json')):
            meta=json.loads(info.read_text());sources=list(meta.get('download_checksums',{}))
            if sources and all(Path(x).resolve().is_relative_to(args.output.resolve()/'data') for x in sources):
                target=info.parent.resolve();assert target.is_relative_to(actual);shutil.rmtree(target)
    # Existing datasets are appended in episode-index order; previous episode files stay unchanged.
    from lerobot.common.datasets.lerobot_dataset import LeRobotDataset
    m=json.loads((args.input/'manifest.json').read_text());cams=m['camera_names'];N=m['transitions']
    ep=int(m.get('episode_index',0))
    if not m['sensor_complete']:raise RuntimeError('Sensors incomplete')
    names=[f'{s}_joint{i}' for s in ('left','right') for i in range(1,8)]
    names[6]='left_closure';names[13]='right_closure'
    features={'observation.state':{'dtype':'float32','shape':(14,),'names':[names]},
              'action':{'dtype':'float32','shape':(14,),'names':[names]}}
    for cam in cams:features['observation.images.'+cam]={'dtype':'image','shape':(3,480,640),'names':['channels','height','width']}
    with h5py.File(args.input/m.get('hdf5',f'episode_{ep:06d}.hdf5'),'r') as f:
        rawdim=f['raw/observations/qpos'].shape[1]
        for key in ('raw_qpos','raw_qvel','raw_command','raw_actuator_effort','raw_projected_joint_force'):
            features['observation.'+key]={'dtype':'float32','shape':(rawdim,),'names':None}
        if args.output.exists():
            ds=LeRobotDataset('local/piper_sg100_carrot',root=args.output,download_videos=False)
            if ds.meta.total_episodes<ep:raise RuntimeError('Append episodes in increasing index order')
            append=ds.meta.total_episodes==ep
            if append:
                ds.episode_buffer=ds.create_episode_buffer()
                ds.start_image_writer(0,4)
            else:
                if ds.meta.episodes[ep]['length']!=N:raise RuntimeError('Existing episode length mismatch')
        else:
            if ep!=0:raise RuntimeError('Dataset must start with episode zero')
            ds=LeRobotDataset.create(repo_id='local/piper_sg100_carrot',root=args.output,fps=24,
                 robot_type='piperx_sg100',features=features,use_videos=False,image_writer_threads=4)
            append=True
        start=sum(ds.meta.episodes[i]['length'] for i in range(ep))
        rawmap={'raw_qpos':'qpos','raw_qvel':'qvel','raw_command':'command','raw_actuator_effort':'actuator_effort',
                'raw_projected_joint_force':'projected_joint_force'}
        for i in range(N if append else 0):
            row={'observation.state':f['observations/qpos'][i].astype(np.float32),
                 'action':f['action'][i].astype(np.float32),'task':m['task']}
            for cam in cams:row['observation.images.'+cam]=f['observations/images/'+cam][i].transpose(2,0,1).copy()
            for dest,source in rawmap.items():row['observation.'+dest]=f['raw/observations/'+source][i].astype(np.float32)
            ds.add_frame(row)
            if i%120==0:print('LEROBOT_ADD',i,'/',N,flush=True)
        if append:ds.save_episode()
    if args.prune_cache:
        if getattr(ds,'image_writer',None) is not None:ds.stop_image_writer()
        del ds;gc.collect();prune()
    loaded=LeRobotDataset('local/piper_sg100_carrot',root=args.output,download_videos=False,
                           delta_timestamps={'action':[i/24 for i in range(50)]})
    row=loaded[start+min(100,N-51)]
    if tuple(row['observation.state'].shape)!=(14,) or tuple(row['action'].shape)!=(50,14):
        raise RuntimeError('LeRobot action chunk shape mismatch')
    checked=[]
    with h5py.File(args.input/m.get('hdf5',f'episode_{ep:06d}.hdf5'),'r') as f:
        for i in sorted(set([0,min(100,N-1),N-1])):
            sample=loaded[start+i]
            assert int(sample['episode_index'])==ep
            np.testing.assert_array_equal(sample['observation.state'].numpy(),f['observations/qpos'][i].astype(np.float32))
            np.testing.assert_array_equal(sample['action'][0].numpy(),f['action'][i].astype(np.float32))
            for cam in cams:
                pixels=np.rint(sample['observation.images.'+cam].numpy().transpose(1,2,0)*255).astype(np.uint8)
                np.testing.assert_array_equal(pixels,f['observations/images/'+cam][i])
            checked.append(i)
    result={'episode_index':ep,'episode_frames':N,'episodes':loaded.num_episodes,'frames':len(loaded),'fps':loaded.fps,
            'state_shape':list(row['observation.state'].shape),'action_chunk_shape':list(row['action'].shape),
            'camera_shapes':{c:list(row['observation.images.'+c].shape) for c in cams},
            'task':row['task'],'all_transitions_exported':loaded.meta.episodes[ep]['length']==N,
            'lerobot_revision':'0cf864870cf29f4738d3ade893e6fd13fbd7cdb5',
            'cleaning_applied':False,'bitexact_sample_frames':checked}
    (args.input/'lerobot_validation.json').write_text(json.dumps(result,indent=2)+'\n')
    (args.output/f'conversion_validation_{ep:06d}.json').write_text(json.dumps(result,indent=2)+'\n')
    (args.output/'conversion_validation.json').write_text(json.dumps(result,indent=2)+'\n')
    print('LEROBOT_EXPORT_DONE',json.dumps(result),flush=True)
    if args.prune_cache:
        del loaded;gc.collect();prune()

if __name__=='__main__':main()
