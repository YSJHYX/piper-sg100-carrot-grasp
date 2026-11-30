"""Portable asset relocation and resumable, integrity-checked RGB frame pairs."""
import hashlib
import json
from pathlib import Path


def sha256(path):
    digest=hashlib.sha256()
    with Path(path).open('rb') as source:
        for chunk in iter(lambda:source.read(4<<20),b''):digest.update(chunk)
    return digest.hexdigest()


def atomic_json(path,value):
    path=Path(path);temporary=path.with_suffix(path.suffix+'.tmp')
    temporary.write_text(json.dumps(value,indent=2)+'\n');temporary.replace(path)


def relocate_stage_assets(stage,root):
    """Resolve this project's legacy absolute asset paths under the current checkout."""
    from pxr import Sdf
    root=Path(root).resolve();changed=[]
    for prim in stage.Traverse():
        for attr in prim.GetAttributes():
            if attr.GetTypeName()!=Sdf.ValueTypeNames.Asset:continue
            value=attr.Get()
            if not value or '/assets/' not in value.path:continue
            relative='assets/'+value.path.split('/assets/',1)[1]
            target=root/relative
            if not target.is_file():raise FileNotFoundError(f'Missing replay asset: {target}')
            if value.path!=str(target):
                attr.Set(Sdf.AssetPath(str(target)));changed.append(dict(attribute=str(attr.GetPath()),asset=relative))
    return changed


def prepare_plan(output,plan,resume):
    output=Path(output);path=output/'render_plan.json'
    job_hash=hashlib.sha256(json.dumps(plan,sort_keys=True).encode()).hexdigest()
    payload=dict(job_hash=job_hash,plan=plan)
    if path.exists():
        previous=json.loads(path.read_text())
        if previous!=payload:raise ValueError('Output plan differs; choose a new --output directory')
        if not resume:raise FileExistsError('Output already exists; use --resume or choose a new directory')
    else:atomic_json(path,payload)
    return job_hash


def frame_complete(directory,job_hash):
    from PIL import Image
    directory=Path(directory)
    try:
        metadata=json.loads((directory/'frame.json').read_text())
        if metadata['job_hash']!=job_hash:return False
        for name,item in metadata['images'].items():
            path=directory/(name+'.png')
            if sha256(path)!=item['sha256']:return False
            with Image.open(path) as im:
                if list(im.size)!=item['resolution']:return False
                im.verify()
        return set(metadata['images'])=={'cam_front','cam_right_wrist'}
    except (OSError,ValueError,KeyError):return False


def publish_frame(directory,images,metadata,job_hash):
    from PIL import Image
    directory=Path(directory);directory.mkdir(parents=True,exist_ok=True)
    result=dict(metadata,job_hash=job_hash,images={})
    for name,array in images.items():
        path=directory/(name+'.png');temporary=path.with_suffix('.png.tmp')
        Image.fromarray(array).save(temporary,format='PNG');temporary.replace(path)
        result['images'][name]=dict(sha256=sha256(path),resolution=[array.shape[1],array.shape[0]])
    atomic_json(directory/'frame.json',result)


def load_camera_rig(episode,root):
    """Prefer the immutable episode snapshot; reject edits that disagree with its lock."""
    episode=Path(episode);root=Path(root)
    snapshot=episode/'camera_rig.json'
    if snapshot.is_file():
        source=snapshot;lock_path=episode/'camera_rig.lock.json';origin='episode_snapshot'
    else:
        source=root/'config/replay_front_wrist.json'
        lock_path=root/'config/replay_front_wrist.lock.json';origin='repository_preset'
    lock=json.loads(lock_path.read_text())
    if sha256(source)!=lock['sha256']:
        raise ValueError(f'Camera rig hash mismatch: {source}; keep the approved snapshot intact')
    rig=json.loads(source.read_text())
    return rig,dict(origin=origin,preset_id=lock['preset_id'],sha256=lock['sha256'])


def snapshot_camera_rig(destination,root):
    """Save exactly the approved repository camera preset with a new capture."""
    import shutil
    destination=Path(destination);root=Path(root)
    rig,identity=load_camera_rig(destination,root)
    if identity['origin']!='repository_preset':raise FileExistsError('Capture already has a camera snapshot')
    shutil.copyfile(root/'config/replay_front_wrist.json',destination/'camera_rig.json')
    shutil.copyfile(root/'config/replay_front_wrist.lock.json',destination/'camera_rig.lock.json')
    return identity
