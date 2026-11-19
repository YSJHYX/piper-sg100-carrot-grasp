"""Version six experts with green leaf RGB without re-sampling physics."""
import argparse,concurrent.futures as cf,gc,hashlib,json,os,shutil,subprocess,time
from pathlib import Path
import h5py,numpy as np
ROOT=Path(__file__).resolve().parents[1]
import sys
sys.path.insert(0,str(ROOT))
from isaac.carrot_appearance import apply_carrot_appearance,REVISION
BASE=ROOT/'datasets/piper_sg100';VERSION=BASE/'appearance_versions'/REVISION
PY='/root/autodl-tmp/env_isaaclab/bin/python';LPY='/root/autodl-tmp/carrot-export-tools/venv/bin/python'
EXCLUDED={'observations/images','observations/depth','calibration','terminal/images','terminal/depth','sensor_frame_sha256','sensor_render_wall_time_ns'}
def write(p,d):p.write_text(json.dumps(d,indent=2)+'\n')
def filehash(p):
 h=hashlib.sha256()
 with p.open('rb') as f:
  for b in iter(lambda:f.read(16*1024*1024),b''):h.update(b)
 return h.hexdigest()
def numeric_digest(path):
 h=hashlib.sha256()
 with h5py.File(path,'r') as f:
  def visit(name,obj):
   if any(name==x or name.startswith(x+'/') for x in EXCLUDED) or not isinstance(obj,h5py.Dataset):return
   h.update(name.encode());h.update(str(obj.shape).encode());h.update(str(obj.dtype).encode())
   for start in range(0,len(obj),64) if obj.ndim else [None]:
    a=obj[()] if start is None else obj[start:start+64]
    h.update(repr(a.tolist()).encode() if np.asarray(a).dtype.kind=='O' else np.ascontiguousarray(a).tobytes())
  f.visititems(visit)
 return h.hexdigest()
def geometry_digest(stage):
 from pxr import UsdGeom
 h=hashlib.sha256()
 for p in stage.Traverse():
  for a in p.GetAttributes():
   name=a.GetName()
   if name.startswith(('physics:','physx','xformOp')) or (p.IsA(UsdGeom.Mesh) and name in ['points','faceVertexIndices','faceVertexCounts','normals']):
    h.update((str(p.GetPath())+'/'+name).encode());value=a.Get();h.update(b'<none>' if value is None else (str(value).encode() if not name in ['points','faceVertexIndices','faceVertexCounts','normals'] else np.asarray(value).tobytes()))
 return h.hexdigest()
def prepare(ep):
 from pxr import Usd
 src=BASE/'raw'/f'episode_{ep:06d}';dst=VERSION/'raw'/src.name;dst.mkdir(parents=True,exist_ok=True)
 if (dst/'parentage.json').exists():return dst
 m=json.loads((src/'manifest.json').read_text());name=m.get('hdf5',f'episode_{ep:06d}.hdf5');old=src/name
 for file in ['scene.usdc','scene_config.json','trace.npz','result.json']:
  shutil.copy2(src/file,dst/file)
 stage=Usd.Stage.Open(str(dst/'scene.usdc'));before=geometry_digest(stage);appearance=apply_carrot_appearance(stage);assert geometry_digest(stage)==before
 stage.GetRootLayer().Export(str(dst/'scene.usdc'))
 digest=numeric_digest(old)
 with h5py.File(old,'r') as f,h5py.File(dst/name,'w') as out:
  def copy(a,b):
   for key,value in a.attrs.items():b.attrs[key]=value
   for key,value in a.items():
    path=value.name.lstrip('/')
    if path in EXCLUDED:continue
    if isinstance(value,h5py.Group):copy(value,b.create_group(key))
    else:a.copy(key,b)
  copy(f,out);out.attrs['complete']=False;out.attrs['appearance_version']=REVISION
 assert numeric_digest(dst/name)==digest
 m.update(sensor_complete=False,appearance_version=REVISION,appearance=appearance,parent_hdf5_sha256=(src/'hdf5.sha256').read_text().split()[0],numeric_digest_sha256=digest)
 m['hdf5']=name;m['source_note']='Appearance-only revision; all physics, actions, object geometry and original timing preserved.'
 write(dst/'manifest.json',m);write(dst/'parentage.json',{'parent_hdf5_sha256':m['parent_hdf5_sha256'],'numeric_digest_sha256':digest,'geometry_physics_digest_sha256':before,'parent_raw':str(BASE/'appearance_versions/yellow_v1/raw'/src.name),'appearance':appearance})
 return dst

def run(script,p,*args,python=PY):
 with (p/(Path(script).stem+'.log')).open('a') as log:
  subprocess.run([python,'-u',str(ROOT/script),'--input',str(p),*map(str,args)],cwd=ROOT,stdout=log,stderr=subprocess.STDOUT,check=True)

def render(ep):
 p=prepare(ep);m=json.loads((p/'manifest.json').read_text())
 if not m.get('sensor_complete'):run('isaac/export_expert.py',p,'--samples',4)
 assert numeric_digest(p/m['hdf5'])==m['numeric_digest_sha256']
 old=BASE/'raw'/f'episode_{ep:06d}'/m['hdf5']
 if old.exists():
  with h5py.File(old,'r') as a,h5py.File(p/m['hdf5'],'r') as b:
   for cam in m['camera_names']:
    for key in ['K','T_world_optical']:
     np.testing.assert_array_equal(a['calibration/'+cam+'/'+key][:],b['calibration/'+cam+'/'+key][:])
 else:
  audit=json.loads((VERSION/'deleted_yellow_hdf5.json').read_text())
  proof=next(r for r in audit if r['episode_index']==ep)
  assert filehash(p/m['hdf5'])==proof['verified_new_hdf5_sha256']
  assert proof['numeric_digest_sha256']==m['numeric_digest_sha256']
 run('isaac/validate_expert.py',p)
 print('GREEN_RAW_READY',ep,flush=True);return p

def clear_cache(cache,native):
 if not cache.exists():return
 for info in list(cache.glob('parquet/**/dataset_info.json')):
  d=json.loads(info.read_text());paths=list(d.get('download_checksums',{}))
  if paths and all(Path(x).resolve().is_relative_to(native.resolve()/'data') for x in paths):
   folder=info.parent.resolve();assert folder.is_relative_to(cache.resolve());shutil.rmtree(folder)

def archive_derived_native():
 old=BASE/'appearance_versions/yellow_v1';old.mkdir(parents=True,exist_ok=True)
 if (old/'derived_native_archived.json').exists():return
 native=BASE/'lerobot'
 clear_cache(ROOT/'datasets/cache/huggingface_datasets',native)
 audit={}
 for file in native.rglob('*'):
  if file.is_file():
   rel=file.relative_to(native);audit[str(rel)]=filehash(file)
   if file.suffix!='.parquet':
    dest=old/'lerobot_metadata'/rel;dest.parent.mkdir(parents=True,exist_ok=True);shutil.copy2(file,dest)
 # All old native RGB/numerical content is reconstructible from retained raw HDF5.
 for ep in range(6):
  p=BASE/'raw'/f'episode_{ep:06d}';m=json.loads((p/'manifest.json').read_text());assert filehash(p/m.get('hdf5',f'episode_{ep:06d}.hdf5'))==(p/'hdf5.sha256').read_text().split()[0]
 for file in native.rglob('*.parquet'):file.unlink()
 for name in ['registry.json','batch_000001_000005.json','final_load_validation.json','openpi_environment.json']:
  if (BASE/name).exists():shutil.copy2(BASE/name,old/name)
 write(old/'derived_native_archived.json',{'old_native_sha256':audit,'raw_data_retained':True,'note':'Derived parquet files reclaimed; old native content can be rebuilt from complete retained yellow raw episodes.'})
 print('OLD_RAW_VERIFIED_NATIVE_SPACE_RECLAIMED',flush=True)

def finalize(paths):
 from pxr import Usd,Sdf
 records=[]
 for ep,p in enumerate(paths):
  m=json.loads((p/'manifest.json').read_text());sources=[]
  for folder in ['isaac','scripts','config','tests','docs']:
   sources += [s for s in (ROOT/folder).rglob('*') if s.is_file() and s.suffix in ['.py','.sh','.json','.md'] and '__pycache__' not in str(s) and 'assets' not in s.parts]
  sources += [ROOT/'README.md',ROOT/'AGENTS.md']
  hashes={}
  for src in sources:
   rel=src.relative_to(ROOT);target=p/'provenance/source'/rel;target.parent.mkdir(parents=True,exist_ok=True);shutil.copy2(src,target);hashes[str(rel)]=filehash(target)
  write(p/'provenance/source_sha256.json',hashes)
  shutil.copy2(BASE/'openpi_environment.json',p/'provenance/environment.json')
  stage=Usd.Stage.Open(str(p/'scene.usdc'))
  for prim in stage.Traverse():
   for attr in prim.GetAttributes():
    val=attr.Get()
    if isinstance(val,Sdf.AssetPath) and val.path:
     src=Path(val.resolvedPath or val.path)
     if not src.is_absolute():src=p/src
     if src.is_file():
      name=filehash(src)[:12]+'_'+src.name;dest=p/'scene_assets'/name;dest.parent.mkdir(exist_ok=True);shutil.copy2(src,dest);attr.Set(Sdf.AssetPath('scene_assets/'+name))
  stage.GetRootLayer().Export(str(p/'scene_portable.usdc'));m['portable_scene']='scene_portable.usdc';m['source_snapshot']='provenance/source'
  sha=filehash(p/m['hdf5']);(p/'hdf5.sha256').write_text(sha+'  '+m['hdf5']+'\n');write(p/'manifest.json',m)
  records.append({'episode_index':ep,'seed':m['seed'],'transitions':m['transitions'],'hdf5_sha256':sha,'parent_hdf5_sha256':m['parent_hdf5_sha256'],'numeric_digest_sha256':m['numeric_digest_sha256'],'task_success':m['result']['task_success']})
 yellow=BASE/'appearance_versions/yellow_v1'
 # Publish only after all six new raw and native episodes have passed.
 if (BASE/'raw').exists() and not (yellow/'raw').exists():(BASE/'raw').rename(yellow/'raw')
 if (BASE/'lerobot').exists() and not (yellow/'lerobot_metadata_original').exists():(BASE/'lerobot').rename(yellow/'lerobot_metadata_original')
 (VERSION/'raw').rename(BASE/'raw');(VERSION/'lerobot').rename(BASE/'lerobot')
 registry=json.loads((yellow/'registry.json').read_text())
 for item,r in zip(registry['episodes'],records):
  item.update(appearance_version=REVISION,hdf5_sha256=r['hdf5_sha256'],parent_hdf5_sha256=r['parent_hdf5_sha256'])
 registry['appearance_version']=REVISION;registry['previous_version_raw']='appearance_versions/yellow_v1/raw';write(BASE/'registry.json',registry)
 batch=json.loads((yellow/'batch_000001_000005.json').read_text())
 batch['appearance_version']=REVISION
 for item in batch['accepted']:
  ep=item['episode_index'];r=records[ep];p=BASE/'raw'/f'episode_{ep:06d}'
  item.update(path=str(p),sha256=r['hdf5_sha256'],parent_hdf5_sha256=r['parent_hdf5_sha256'],video=str(p/f'expert_{ep:06d}.mp4'),validation=json.loads((p/'validation.json').read_text()),lerobot_validation=json.loads((p/'lerobot_validation.json').read_text()))
  item.pop('companion_zip',None)
 write(BASE/'batch_000001_000005.json',batch)
 if (BASE/'final_load_validation.json').exists():(BASE/'final_load_validation.json').unlink()
 for oldzip in BASE.glob('episode_*_companion.zip'):oldzip.rename(yellow/oldzip.name)
 write(VERSION/'revision_report.json',{'complete':True,'appearance_version':REVISION,'episodes':records,'original_raw_archive':str(yellow/'raw'),'physics_resampled':False,'training_run':False,'cleaning_applied':False})
 (VERSION/'complete.marker').touch();print('GREEN_REVISION_PUBLISHED',flush=True)

def prune_yellow_when_validated():
 """Honor requested cleanup only after both new raw/native validation pass."""
 auditfile=VERSION/'deleted_yellow_hdf5.json'
 audit=json.loads(auditfile.read_text()) if auditfile.exists() else []
 done={r['episode_index'] for r in audit}
 while len(done)<6:
  progress=VERSION/'progress.json'
  try:ready=json.loads(progress.read_text()).get('validated_episodes',[]) if progress.exists() else []
  except ValueError:time.sleep(3);continue
  for ep in ready:
   if ep in done:continue
   for root in [VERSION/'raw',BASE/'raw']:
    new=root/f'episode_{ep:06d}'
    try:m=json.loads((new/'manifest.json').read_text())
    except (OSError,ValueError):continue
    if m.get('appearance_version')!=REVISION:continue
    if not (new/'validation.json').exists() or not (new/'lerobot_validation.json').exists():continue
    assert numeric_digest(new/m['hdf5'])==m['numeric_digest_sha256']
    newsha=filehash(new/m['hdf5']);parent=m['parent_hdf5_sha256']
    for oldroot in [BASE/'raw',BASE/'appearance_versions/yellow_v1/raw']:
     olddir=oldroot/f'episode_{ep:06d}'
     try:directory=os.open(olddir,os.O_RDONLY|os.O_DIRECTORY)
     except FileNotFoundError:continue
     try:
      with os.fdopen(os.open('manifest.json',os.O_RDONLY,dir_fd=directory)) as f:oldmeta=json.load(f)
      if oldmeta.get('appearance_version')==REVISION:continue
      name=oldmeta.get('hdf5',f'episode_{ep:06d}.hdf5')
      try:fd=os.open(name,os.O_RDONLY,dir_fd=directory)
      except FileNotFoundError:continue
      h=hashlib.sha256()
      with os.fdopen(fd,'rb') as f:
       stat=os.fstat(f.fileno())
       for b in iter(lambda:f.read(16*1024*1024),b''):h.update(b)
      assert h.hexdigest()==parent,'Refuse to delete a different file'
      # Directory FD anchors the OLD inode even while publication renames folders.
      os.unlink(name,dir_fd=directory)
      audit.append({'episode_index':ep,'deleted_old_hdf5_sha256':parent,'deleted_bytes':stat.st_size,'verified_new_hdf5_sha256':newsha,'numeric_digest_sha256':m['numeric_digest_sha256']})
      tmp=auditfile.with_suffix('.tmp');write(tmp,audit);tmp.replace(auditfile);done.add(ep)
      print('OLD_YELLOW_HDF5_REMOVED',ep,stat.st_size,flush=True);break
     finally:os.close(directory)
    break
  if len(done)<6:time.sleep(10)
 print('SIX_OLD_YELLOW_HDF5_REMOVED',flush=True)

def audit_published_and_remove_old():
 from pxr import Usd
 assert (VERSION/'complete.marker').exists()
 deleted=json.loads((VERSION/'deleted_yellow_hdf5.json').read_text());assert len(deleted)==6
 yellow=(BASE/'appearance_versions/yellow_v1').resolve()
 assert yellow.name=='yellow_v1' and yellow.is_relative_to(BASE.resolve())
 results=[]
 for ep in range(6):
  p=BASE/'raw'/f'episode_{ep:06d}';old=yellow/'raw'/p.name;m=json.loads((p/'manifest.json').read_text());parent=json.loads((p/'parentage.json').read_text())
  a=geometry_digest(Usd.Stage.Open(str(old/'scene.usdc')));b=geometry_digest(Usd.Stage.Open(str(p/'scene.usdc')));assert a==b
  assert numeric_digest(p/m['hdf5'])==m['numeric_digest_sha256']
  assert filehash(old/'trace.npz')==filehash(p/'trace.npz')
  proof=next(r for r in deleted if r['episode_index']==ep)
  assert filehash(p/m['hdf5'])==proof['verified_new_hdf5_sha256']==(p/'hdf5.sha256').read_text().split()[0]
  parent.update(geometry_physics_digest_sha256=a,geometry_physics_unchanged=True,parent_raw_deleted_as_requested=True)
  write(p/'parentage.json',parent)
  parquet=BASE/'lerobot/data/chunk-000'/f'episode_{ep:06d}.parquet'
  results.append({'episode_index':ep,'geometry_physics_digest_sha256':a,'numeric_digest_sha256':m['numeric_digest_sha256'],'raw_hdf5_bytes':(p/m['hdf5']).stat().st_size,'raw_directory_bytes':sum(x.stat().st_size for x in p.rglob('*') if x.is_file()),'native_parquet_bytes':parquet.stat().st_size,'video_bytes':(p/f'expert_{ep:06d}.mp4').stat().st_size,'old_hdf5_bytes_removed':proof['deleted_bytes']})
 print('SIX_GEOMETRY_NUMERIC_AND_TRACE_IDENTITIES_VERIFIED',flush=True)
 cache=ROOT/'datasets/cache/huggingface_datasets';os.environ['HF_DATASETS_CACHE']=str(cache);os.environ['HF_LEROBOT_HOME']=str(ROOT/'datasets/cache')
 from lerobot.common.datasets.lerobot_dataset import LeRobotDataset
 ds=LeRobotDataset('local/piper_sg100_carrot',root=BASE/'lerobot',download_videos=False,delta_timestamps={'action':[i/24 for i in range(50)]})
 assert ds.num_episodes==6 and len(ds)==6840
 for ep in range(6):
  row=ds[ep*1140+480];assert int(row['episode_index'])==ep and tuple(row['action'].shape)==(50,14)
  p=BASE/'raw'/f'episode_{ep:06d}';m=json.loads((p/'manifest.json').read_text())
  with h5py.File(p/m['hdf5'],'r') as f:
   np.testing.assert_array_equal(row['observation.state'].numpy(),f['observations/qpos'][480].astype(np.float32))
   np.testing.assert_array_equal(row['action'][0].numpy(),f['action'][480].astype(np.float32))
   for cam in m['camera_names']:
    rgb=np.rint(row['observation.images.'+cam].numpy().transpose(1,2,0)*255).astype(np.uint8)
    np.testing.assert_array_equal(rgb,f['observations/images/'+cam][480])
   rgb=f['observations/images/cam_right_wrist'][480].astype(float)
   green=(rgb[:,:,1]>1.3*rgb[:,:,0])&(rgb[:,:,1]>1.3*rgb[:,:,2])&(rgb[:,:,1]>70)
   assert green.sum()>50;results[ep]['green_leaf_pixels_in_grasp_wrist']=int(green.sum())
 del ds;gc.collect();clear_cache(cache,BASE/'lerobot')
 registry=json.loads((BASE/'registry.json').read_text());registry.pop('previous_version_raw',None);registry['previous_version_deleted_as_requested']=True;write(BASE/'registry.json',registry)
 batch=json.loads((BASE/'batch_000001_000005.json').read_text());batch.pop('original_episode_preserved',None);batch.update(original_physics_preserved=True,previous_rgb_version_deleted=True);write(BASE/'batch_000001_000005.json',batch)
 for name in ['derived_native_archived.json','registry.json']:
  if (yellow/name).exists():shutil.copy2(yellow/name,VERSION/('yellow_parent_'+name))
 remaining=sum(x.stat().st_size for x in yellow.rglob('*') if x.is_file())
 shutil.rmtree(yellow)
 report=json.loads((VERSION/'revision_report.json').read_text());report.update(original_raw_archive=None,previous_version_deleted_as_requested=True,all_geometry_physics_unchanged=True,all_numeric_datasets_unchanged=True,trace_npz_byte_identical=True,resource_measurements=results,additional_old_artifact_bytes_removed=remaining)
 write(VERSION/'revision_report.json',report)
 write(BASE/'final_load_validation.json',{'appearance_version':REVISION,'episodes':6,'transitions':6840,'state_shape':[14],'action_chunk_shape':[50,14],'all_six_current_episodes_loaded':True,'all_numeric_data_unchanged':True,'all_geometry_physics_unchanged':True,'old_yellow_version_deleted':True,'training_run':False,'cleaning_applied':False})
 (VERSION/'audited.marker').touch();print('GREEN_AUDITED_OLD_VERSION_REMOVED',flush=True)

def main():
 ap=argparse.ArgumentParser();ap.add_argument('--preview',action='store_true');ap.add_argument('--prune-yellow',action='store_true');ap.add_argument('--audit-published',action='store_true');args=ap.parse_args();os.chdir(ROOT)
 VERSION.mkdir(parents=True,exist_ok=True)
 if args.audit_published:audit_published_and_remove_old();return
 if args.prune_yellow:prune_yellow_when_validated();return
 if args.preview:
  p=prepare(1);run('isaac/export_expert.py',p,'--preview-frame',480,'--samples',16);print('GREEN_PREVIEW_READY',str(p),flush=True);return
 if (VERSION/'complete.marker').exists():print('Already complete');return
 archive_derived_native()
 with cf.ThreadPoolExecutor(max_workers=3) as pool:
  jobs=[pool.submit(render,i) for i in range(6)];paths=[]
  for ep,job in enumerate(jobs):
   p=job.result();run('isaac/convert_expert_lerobot.py',p,'--output',VERSION/'lerobot','--prune-cache',python=LPY);paths.append(p)
   write(VERSION/'progress.json',{'validated_episodes':list(range(ep+1)),'requested':6});print('GREEN_NATIVE_READY',ep,flush=True)
 finalize(paths)
if __name__=='__main__':main()
