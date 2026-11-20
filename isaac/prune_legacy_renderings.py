"""Remove superseded render payloads while preserving every recorded physical value.

Capture manifests/scene/trace are immutable inputs to the live renderer. Current
storage status goes in storage_manifest.json and the registry, not those inputs.
"""
import argparse
import json
import os
from pathlib import Path
import shutil
import signal
import sys
import time

import h5py
import numpy as np
import render_offline20 as replay

IMAGE_GROUPS={'observations/images','observations/depth','terminal/images','terminal/depth'}


def removable(key):
    return key in IMAGE_GROUPS or key.split('/')[0].startswith('sensor_')


def inventory(h):
    result={}
    def visit(group,prefix=''):
        result[prefix]=dict(kind='group',attrs={k:np.asarray(v) for k,v in group.attrs.items()})
        for name,obj in group.items():
            key=prefix+'/'+name if prefix else name
            if removable(key):continue
            if isinstance(obj,h5py.Group):visit(obj,key)
            else:result[key]=dict(kind='dataset',shape=obj.shape,dtype=str(obj.dtype),sha256=replay.dataset_digest(obj),attrs={k:np.asarray(v) for k,v in obj.attrs.items()})
    visit(h)
    return result


def assert_equal(before,after):
    if set(before)!=set(after):raise RuntimeError('Retained HDF5 object list changed')
    for key,a in before.items():
        b=after[key]
        for field in ('kind','shape','dtype','sha256'):
            if a.get(field)!=b.get(field):raise RuntimeError(f'Physical/calibration value mismatch: {key}/{field}')
        if set(a['attrs'])!=set(b['attrs']):raise RuntimeError('Attribute names changed: '+key)
        for name,v in a['attrs'].items():
            w=b['attrs'][name]
            if v.dtype!=w.dtype or not np.array_equal(v,w):raise RuntimeError('Attribute changed: '+key+'/'+name)


def stage_compact(source,target,expected_numeric):
    """Create and verify a new container; never change the original here."""
    if replay.numeric_audit(source)!=expected_numeric:raise RuntimeError('Source numeric values disagree with accepted capture')
    with h5py.File(source,'r',locking=False) as src:
        removed=[]
        before=inventory(src)
        def copy_group(a,b,prefix=''):
            for k,v in a.attrs.items():b.attrs[k]=v
            for name,obj in a.items():
                key=prefix+'/'+name if prefix else name
                if removable(key):removed.append(key);continue
                if isinstance(obj,h5py.Group):copy_group(obj,b.create_group(name),key)
                else:a.copy(obj,b,name=name)
        with h5py.File(target,'w') as dst:copy_group(src,dst);dst.flush()
    with h5py.File(target,'r') as check:assert_equal(before,inventory(check))
    if replay.numeric_audit(target)!=expected_numeric:raise RuntimeError('Compacted numeric values changed')
    with target.open('rb') as f:os.fsync(f.fileno())
    return removed


def safe(path,root):
    path=Path(path)
    if path.is_symlink():raise RuntimeError('Refusing symlink: '+str(path))
    q=path.resolve();root=root.resolve()
    if root not in q.parents:raise RuntimeError('Path outside permitted root: '+str(q))
    return q


def allocated(path):
    if path.is_file():return path.stat().st_blocks*512
    return sum(f.stat().st_blocks*512 for f in path.rglob('*') if f.is_file() and not f.is_symlink())


def retired_processes(root,sources):
    """Only stopped obsolete four-camera processes, never current replay workers."""
    found={}
    for p in Path('/proc').iterdir():
        if not p.name.isdigit():continue
        try:
            argv=(p/'cmdline').read_bytes().split(bytes([0]));argv=[a.decode() for a in argv if a]
            if not argv:continue
            entry=any(a in ('isaac/export_expert.py','isaac/collect_batch.py',str(root/'isaac/export_expert.py'),str(root/'isaac/collect_batch.py')) for a in argv[1:])
            legacy_video='ffmpeg' in Path(argv[0]).name and any(str(d)+'/' in argv[-1] for d in sources) and argv[-1].endswith('.mp4')
            if not (entry or legacy_video):continue
            if (p/'cwd').resolve()!=root:continue
            state=(p/'status').read_text().split('State:')[1].splitlines()[0].strip()
            if not state.startswith('T'):raise RuntimeError('Legacy task is not stopped; refusing to touch it: '+str(p))
            found[int(p.name)]=dict(argv=argv,state=state)
        except (FileNotFoundError,ProcessLookupError,PermissionError):continue
    return found


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--project',type=Path,default=Path(__file__).resolve().parents[1])
    ap.add_argument('--apply',action='store_true',help='Explicitly authorize the verified cleanup')
    args=ap.parse_args();root=args.project.resolve();base=root/'datasets/piper_sg100'
    current=root/'outputs/offline_rgb2_32spp_20';audit=root/'outputs/render_cleanup_32';audit.mkdir(exist_ok=True)
    import fcntl
    lock=(audit/'.cleanup.lock').open('a');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    plan=json.loads((current/'plan.json').read_text());episodes=plan['episodes']
    if len(episodes)!=20 or plan['settings']['spp']!=32:raise RuntimeError('Expected the approved twenty-episode 32-SPP job')
    controller=int((current/'controller.pid').read_text())
    if not Path(f'/proc/{controller}').exists():raise RuntimeError('Expected live production controller')
    source_dirs=[safe(e['source'],base) for e in episodes]
    for e,d in zip(episodes,source_dirs):
        for name,h in e['hashes'].items():
            if replay.sha(d/name)!=h:raise RuntimeError('Protected input fingerprint changed: '+str(d/name))
        if replay.numeric_audit(Path(e['numeric_file']))!=e['numeric_records']:raise RuntimeError('Physical input hash mismatch')
    obsolete=[root/'outputs/offline_rgb2_256spp_20',root/'outputs/spp_comparison']
    # Every physical copy in the old derived roots must be reproducible from protected sources.
    trace_hashes={e['hashes']['trace.npz'] for e in episodes};scene_hashes={e['hashes']['scene.usdc'] for e in episodes}
    for old in obsolete:
        if not old.exists():continue
        safe(old,root/'outputs')
        for f in old.rglob('*'):
            if f.is_symlink():raise RuntimeError('Unexpected symlink in obsolete export')
            if f.suffix=='.npz' and replay.sha(f) not in trace_hashes:raise RuntimeError('Unique physical trace in obsolete directory')
            if f.suffix=='.usdc' and replay.sha(f) not in scene_hashes:raise RuntimeError('Unique scene in obsolete directory')
            if f.suffix=='.hdf5' and not any(replay.numeric_audit(f)==e['numeric_records'] for e in episodes):raise RuntimeError('Unique physical HDF5 in obsolete directory')
    processes=retired_processes(root,source_dirs)
    media=[];staged=[]
    for e,d in zip(episodes,source_dirs):
        with np.load(d/'trace.npz') as t:phases=set(map(str,t['phases']))
        names=[phase+'.jpg' for phase in phases]+[f"expert_{e['index']:06d}.mp4",'rig_preview.mp4']
        media.extend(d/n for n in names if (d/n).is_file())
        h5=safe(e['numeric_file'],base)
        with h5py.File(h5,'r',locking=False) as h:
            has_render=any(k in h for k in IMAGE_GROUPS) or any(k.startswith('sensor_') for k in h)
        if has_render:staged.append((e,h5))
    before_free=shutil.disk_usage(root).free
    report=dict(status='planned',protected_job_hash=plan['job_hash'],controller_pid=controller,source_files_immutable=True,legacy_processes=processes,hdf5_to_compact=[str(h) for e,h in staged],obsolete_roots=[str(p) for p in obsolete if p.exists()],legacy_media=[str(p) for p in media],source_episodes=20,initial_free_bytes=before_free,compacted=[],deleted=[],estimated_render_payload_gb=sum(h.stat().st_size for e,h in staged)/1e9)
    replay.atomic_json(audit/'report.json',report)
    print(json.dumps({k:report[k] for k in ('status','source_episodes','estimated_render_payload_gb','hdf5_to_compact','obsolete_roots')},indent=2),flush=True)
    if not args.apply:return
    registry_path=base/'registry.json';registry=json.loads(registry_path.read_text())
    if not (audit/'registry_before.json').exists():shutil.copyfile(registry_path,audit/'registry_before.json')
    # Stage all replacements and compare all values/attributes before any source is replaced.
    prepared=[]
    for e,h5 in staged:
        tmp=h5.with_name(h5.name+'.physics_compact.tmp')
        removed=stage_compact(h5,tmp,e['numeric_records'])
        prepared.append((e,h5,tmp,removed))
        replay.log('COMPACT_VERIFIED',episode=e['index'],before_bytes=h5.stat().st_size,after_bytes=tmp.stat().st_size,removed=removed)
    # Frozen legacy writers hold old media handles. They cannot flush over a verified replacement.
    for pid in processes:
        q=Path(f'/proc/{pid}/cmdline')
        if q.exists() and [a.decode() for a in q.read_bytes().split(bytes([0])) if a]!=processes[pid]['argv']:raise RuntimeError('Legacy PID changed')
    for pid in processes:
        try:os.kill(pid,signal.SIGKILL)
        except ProcessLookupError:pass
    time.sleep(.2)
    reclaimed=0
    for e,h5,tmp,removed in prepared:
        old_bytes=h5.stat().st_size;old_blocks=allocated(h5);parent=audit/f"episode_{e['index']:06d}.hdf5_parent"
        if parent.exists():raise RuntimeError('Unfinished previous replacement needs inspection: '+str(parent))
        os.link(h5,parent)
        try:
            os.replace(tmp,h5)
            if replay.numeric_audit(h5)!=e['numeric_records']:raise RuntimeError('Post-publication physical hash mismatch')
            new_hash=replay.sha(h5)
            row=dict(episode=e['index'],hdf5=str(h5),old_bytes=old_bytes,new_bytes=h5.stat().st_size,sha256=new_hash,physical_values_unchanged=True,calibration_retained=True,removed_paths=removed)
            storage=dict(schema='physics_preserved_external_rgb32_v1',numeric_complete=True,legacy_image_depth_payload_present=False,capture_manifest_is_immutable_historical_record=True,capture_manifest_sha256=e['hashes']['manifest.json'],numeric_dataset_hashes=e['numeric_records'],calibration_retained=True,hdf5_sha256=new_hash,active_rgb_export=str(current/f"episode_{e['index']:06d}"),active_rgb_camera_names=list(replay.CAMERAS),active_rgb_spp=32,completion_status='See referenced RGB export manifest.json')
            replay.atomic_json(h5.parent/'storage_manifest.json',storage)
            for entry in registry['episodes']:
                if entry['episode_index']==e['index']:
                    entry.setdefault('pre_render_prune_hdf5_sha256',entry.get('hdf5_sha256'))
                    entry['hdf5_sha256']=new_hash;entry['legacy_sensor_payload_pruned']=True;entry['storage_manifest']=str((h5.parent/'storage_manifest.json').relative_to(base));entry['sensor_storage_complete']=False
            registry['active_rgb_export']=str(current);registry['storage_status_note']='Capture manifests/validations are historical; storage_manifest.json describes pruned original sensor payload and the current two-camera 32-SPP export.'
            replay.atomic_json(registry_path,registry)
            report['compacted'].append(row);replay.atomic_json(audit/'report.json',report)
        except BaseException:
            os.replace(parent,h5)
            raise
        parent.unlink();reclaimed+=old_blocks-allocated(h5)
        replay.log('OLD_SENSOR_PAYLOAD_REMOVED',**row)
    # Preserve tiny provenance files before discarding old derived directories.
    provenance=audit/'provenance';provenance.mkdir(exist_ok=True)
    for old in obsolete:
        if not old.exists():continue
        for name in ('plan.json','crop_audit.json','resume_test.json'):
            f=old/name
            if f.exists():shutil.copyfile(f,provenance/(old.name+'_'+name))
        size=allocated(old);safe(old,root/'outputs');shutil.rmtree(old);reclaimed+=size;report['deleted'].append(dict(path=str(old),allocated_bytes=size))
    for f in media:
        safe(f,base)
        if f.exists():size=allocated(f);f.unlink();reclaimed+=size;report['deleted'].append(dict(path=str(f),allocated_bytes=size))
    # Verify the live job's complete source identity, including its original immutable manifest bytes.
    found,_=replay.discover(argparse.Namespace(input=base,start=0,stop=20))
    if found!=episodes:raise RuntimeError('Renderer resume identity changed')
    if not Path(f'/proc/{controller}').exists():raise RuntimeError('Production controller disappeared during cleanup')
    report.update(status='complete',reclaimed_allocated_bytes=reclaimed,final_free_bytes=shutil.disk_usage(root).free,all_20_physical_records_verified=True,renderer_resume_identity_unchanged=True,production_controller_unchanged=True)
    replay.atomic_json(audit/'report.json',report)
    replay.log('CLEANUP_COMPLETE',reclaimed_gb=reclaimed/1e9,free_gb=report['final_free_bytes']/1e9,compacted=len(prepared),controller_pid=controller)


if __name__=='__main__':main()
