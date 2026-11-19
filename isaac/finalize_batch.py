"""Finalize provenance and registry after verified batch export (does not alter HDF5)."""
import hashlib,json,shutil,subprocess,zipfile
from pathlib import Path
from pxr import Usd,Sdf
ROOT=Path(__file__).resolve().parents[1];BASE=ROOT/'datasets/piper_sg100'
def sha(p):
 h=hashlib.sha256()
 with p.open('rb') as f:
  for b in iter(lambda:f.read(16*1024*1024),b''):h.update(b)
 return h.hexdigest()
def main():
 batch=json.loads((BASE/'batch_000001_000005.json').read_text());assert batch['complete'] and len(batch['accepted'])==5
 subprocess.run(['sha256sum','-c',str(BASE/'episode0_parquet_before_batch.sha256')],cwd=ROOT,check=True)
 registry=json.loads((BASE/'registry.json').read_text());episodes={e['episode_index']:e for e in registry['episodes']}
 sources=[p for folder in ['isaac','scripts','config','tests'] for p in (ROOT/folder).rglob('*') if p.is_file() and p.suffix in ['.py','.json','.sh'] and '__pycache__' not in str(p) and 'assets' not in p.parts]
 sources += [ROOT/'README.md',ROOT/'AGENTS.md',ROOT/'requirements-video.txt',ROOT/'docs/ASSETS.md',ROOT/'assets/sources.json',ROOT/'docs/EXPERT_BATCH_000001_000005.md']
 for r in batch['accepted']:
  ep=r['episode_index'];p=Path(r['path']);m=json.loads((p/'manifest.json').read_text());v=json.loads((p/'validation.json').read_text());native=json.loads((p/'lerobot_validation.json').read_text())
  assert m['sensor_complete'] and m['result']['task_success'] and native['all_transitions_exported']
  assert sha(p/m['hdf5'])==r['sha256']
  hashes={}
  for src in sources:
   if not src.exists():continue
   rel=src.relative_to(ROOT);dest=p/'provenance/source'/rel;dest.parent.mkdir(parents=True,exist_ok=True);shutil.copy2(src,dest);hashes[str(rel)]=sha(dest)
  (p/'provenance/source_sha256.json').write_text(json.dumps(hashes,indent=2))
  shutil.copy2(BASE/'openpi_environment.json',p/'provenance/environment.json')
  (p/'provenance/git.txt').write_text(subprocess.check_output(['git','rev-parse','HEAD'],cwd=ROOT).decode()+subprocess.check_output(['git','status','--short'],cwd=ROOT).decode())
  stage=Usd.Stage.Open(str(p/'scene.usdc'));copied={}
  for prim in stage.Traverse():
   for attr in prim.GetAttributes():
    val=attr.Get()
    if isinstance(val,Sdf.AssetPath) and val.path:
     src=Path(val.resolvedPath or val.path)
     if not src.is_absolute():src=p/src
     if src.is_file():
      name=sha(src)[:12]+'_'+src.name;dest=p/'scene_assets'/name;dest.parent.mkdir(exist_ok=True);shutil.copy2(src,dest)
      attr.Set(Sdf.AssetPath('scene_assets/'+name));copied[str(src)]=name
  stage.GetRootLayer().Export(str(p/'scene_portable.usdc'))
  m['raw_units_by_side']={}
  for side,names in m['dof_names_by_side'].items():
   kinds={prim.GetName():str(prim.GetTypeName()) for prim in stage.Traverse() if '/Arm_'+side+'/' in str(prim.GetPath()) and str(prim.GetTypeName()).endswith('Joint')}
   assert all(name in kinds for name in names), (side,set(names)-set(kinds))
   m['raw_units_by_side'][side]={name:('metre / newton' if kinds[name]=='PhysicsPrismaticJoint' else 'radian / newton-metre') for name in names}
  m['portable_scene']='scene_portable.usdc';m['portable_assets']=copied
  m['canonical_success_labels']='analysis/inside_tray; raw online labels retained'
  m['sensor_note']='Exact physics state trace replay, no re-simulation; camera exposure wall time is offline and differs from simulation timestamp.'
  m['source_snapshot']='provenance/source';m['cleaning_applied']=False
  (p/'manifest.json').write_text(json.dumps(m,indent=2))
  episodes[ep]={'episode_index':ep,'id':f'episode_{ep:06d}','expert':True,'task_success':True,'seed':m['seed'],'raw_path':f'raw/episode_{ep:06d}','lerobot_path':'lerobot','control_hz':24,'physics_hz':240,'transitions':m['transitions'],'terminal_observations':1,'cleaning_applied':False,'raw_validation_passed':True,'lerobot_loader_validation_passed':True,'hdf5_sha256':r['sha256']}
  archive=BASE/f'episode_{ep:06d}_companion.zip'
  with zipfile.ZipFile(archive,'w',zipfile.ZIP_STORED) as z:
   for item in p.rglob('*'):
    if item.is_file() and item.suffix not in ['.hdf5','.log']:z.write(item,item.relative_to(p))
  r.update(scene_parameters=m['scene_parameters'],validation=v,lerobot_validation=native,companion_zip=str(archive),video=str(p/f'expert_{ep:06d}.mp4'))
 registry['episodes']=[episodes[k] for k in sorted(episodes)]
 (BASE/'registry.json').write_text(json.dumps(registry,indent=2));batch.update(total_episodes=len(episodes),original_episode_preserved=True)
 (BASE/'batch_000001_000005.json').write_text(json.dumps(batch,indent=2));print('FINALIZED',len(batch['accepted']),flush=True)
if __name__=='__main__':main()
