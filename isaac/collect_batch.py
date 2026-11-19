"""Collect an explicit bounded-pose plan and append only verified expert episodes."""
import argparse,concurrent.futures as cf,json,os,time,subprocess,hashlib,itertools,shutil
from pathlib import Path
import numpy as np,h5py
from scipy.spatial.transform import Rotation
ROOT=Path(__file__).resolve().parents[1];os.chdir(ROOT)
import sys
sys.path.insert(0,str(ROOT))
PY='/root/autodl-tmp/env_isaaclab/bin/python'
EXPORT='/root/autodl-tmp/carrot-export-tools/venv/bin/python'
BASE=ROOT/'datasets/piper_sg100'
STATUS=BASE/'batch_000006_000019.json'
PLAN=BASE/'collection_plan_000006_000019.json'
from isaac.expert_quality import recorded_geometry_quality
def run(script,p,*args,python=PY):
    with (p/(Path(script).stem+'.log')).open('a') as log:
        subprocess.run([python,'-u',script,'--input',str(p),*map(str,args)],stdout=log,stderr=subprocess.STDOUT,check=True)
def clearance(p):
    m=json.loads((p/'manifest.json').read_text());t=np.load(p/'trace.npz');paths=list(t['paths'])
    ids=[i for i,x in enumerate(paths) if x in m['collision_bounds_local']]
    bits=np.array(list(itertools.product([0,1],repeat=3)),bool)
    local=np.stack([np.where(bits,*np.array(m['collision_bounds_local'][paths[i]])[::-1]) for i in ids])
    right=[j for j,i in enumerate(ids) if '/Arm_right/' in paths[i] and ('/SG100/' in paths[i] or paths[i].endswith('flange_link'))]
    left=[j for j,i in enumerate(ids) if '/Arm_left/' in paths[i]];gap=float('inf')
    with h5py.File(p/m['hdf5'],'r') as f:
        pos=f['raw/physics_240hz/positions'];quat=f['raw/physics_240hz/quaternions']
        for k in range(0,len(pos),64):
            ps=pos[k:k+64][:,ids];q=quat[k:k+64][:,ids]
            R=Rotation.from_quat(q.reshape(-1,4)[:,[1,2,3,0]]).as_matrix().reshape(len(ps),len(ids),3,3)
            w=np.einsum('nbij,bvj->nbvi',R,local)+ps[:,:,None,:];lo=w.min(2);hi=w.max(2)
            d=np.maximum(np.maximum(lo[:,right,None,:]-hi[:,None,left,:],lo[:,None,left,:]-hi[:,right,None,:]),0)
            gap=min(gap,float(np.linalg.norm(d,axis=-1).min()))
    r=json.loads((p/'result.json').read_text());r['min_right_hand_left_arm_aabb_clearance_m']=gap
    (p/'result.json').write_text(json.dumps(r,indent=2));m['result']=r;(p/'manifest.json').write_text(json.dumps(m,indent=2));return r

def write(path,value):
    tmp=path.with_suffix(path.suffix+'.tmp');tmp.write_text(json.dumps(value,indent=2)+'\n');tmp.replace(path)

def make_plan():
    if PLAN.exists():return json.loads(PLAN.read_text())
    registry=json.loads((BASE/'registry.json').read_text())
    if len(registry['episodes'])!=6:raise RuntimeError('Initial paired plan expects the six preserved episodes')
    rng=np.random.default_rng(2026111906)
    x=.155+(np.arange(6)+rng.uniform(.15,.85,6))*.05/6
    y=.225+(rng.permutation(6)+rng.uniform(.15,.85,6))*.05/6
    anchors=np.vstack([[.18,.25],np.c_[x,y][rng.permutation(6)]])
    magnitudes=[45.,25.,12.,39.,6.,32.,18.];cases=[]
    for pair,(xy,angle) in enumerate(zip(anchors,magnitudes)):
        for sign in [-1,1]:
            ep=6+len(cases)
            cases.append({'episode_index':ep,'seed':20261119+ep,'carrot_xy_m':xy.tolist(),'carrot_yaw_deg':sign*angle,'paired_position_id':pair})
    plan={'target_episodes':20,'preserved_episodes':list(range(6)),'new_scenarios':cases,
          'sampling':'seven right-table positions with paired clockwise/counterclockwise yaws; prior six zero-yaw episodes retained',
          'centre_bounds_xy_m':[[.155,.205],[.225,.275]],'yaw_range_deg':[-45,45],
          'suggested_validation_episode_indices':[2,9,14,19],'raw_cleaning_applied':False}
    write(PLAN,plan);return plan

def numeric(case):
    ep=case['episode_index'];dst=BASE/'raw'/f'episode_{ep:06d}'
    if (dst/'validation.json').exists():return dst
    for attempt in range(2):
        p=BASE/'pending20'/f'episode_{ep:06d}_attempt{attempt}';p.mkdir(parents=True,exist_ok=True)
        result=p/'result.json'
        if not result.exists():
            pidfile=p/'numeric.pid'
            if pidfile.exists():
                proc=Path('/proc')/pidfile.read_text().strip()
                while proc.exists():
                    try:alive=b'record_attempt.py' in (proc/'cmdline').read_bytes()
                    except FileNotFoundError:alive=False
                    if not alive:break
                    time.sleep(5)
            if not result.exists() and not (p/'trace.npz').exists():
                xy=case['carrot_xy_m'];cmd=[PY,'-u','isaac/record_attempt.py','--expert','--episode-index',str(ep),'--randomize','--seed',str(case['seed']),'--carrot-x',str(xy[0]),'--carrot-y',str(xy[1]),'--carrot-yaw-deg',str(case['carrot_yaw_deg']),'--output',str(p)]
                with (p/'numeric.log').open('a') as log:
                    proc=subprocess.Popen(cmd,stdout=log,stderr=subprocess.STDOUT);(p/'numeric.pid').write_text(str(proc.pid));rc=proc.wait()
                if rc!=0:print('NUMERIC_PROCESS_FAILED',ep,attempt,rc,flush=True)
        if not result.exists():
            write(p/'rejected.json',{'reason':'numeric run incomplete'});continue
        r=json.loads(result.read_text());mp=p/'manifest.json'
        if not mp.exists() or r.get('numeric_capture_failed'):
            write(p/'rejected.json',r);continue
        m=json.loads(mp.read_text());actual=m['scene_parameters']
        np.testing.assert_allclose(actual['carrot_xy_m'],case['carrot_xy_m'],atol=1e-9)
        if abs(actual['carrot_yaw_deg']-case['carrot_yaw_deg'])>1e-8:raise RuntimeError('Scenario changed')
        if not r.get('expert_quality_passed'):
            run('isaac/analyze_attempt.py',p);clearance(p);r=recorded_geometry_quality(p)
        if not r['expert_quality_passed']:
            write(p/'rejected.json',r);print('REJECTED_PHYSICAL_QUALITY',ep,attempt,flush=True);continue
        m=json.loads(mp.read_text());m['collection_case']=case;m['coverage_plan']=PLAN.name;write(mp,m)
        print('NUMERIC_READY',ep,case['carrot_yaw_deg'],flush=True);return p
    raise RuntimeError(f'Planned pose {ep} failed twice; fix controller, do not replace with easier yaw')

def sensors(p):
    m=json.loads((p/'manifest.json').read_text())
    if not m.get('sensor_complete'):run('isaac/export_expert.py',p,'--samples',4)
    run('isaac/validate_expert.py',p);print('SENSORS_READY',m['episode_index'],flush=True);return p

def finalize_raw(p):
    from pxr import Usd,Sdf
    m=json.loads((p/'manifest.json').read_text());ep=m['episode_index'];dst=BASE/'raw'/f'episode_{ep:06d}'
    if p!=dst:
        if dst.exists():raise RuntimeError('Refuse to replace an accepted raw episode')
        p.rename(dst);p=dst
    provenance=p/'provenance/source'
    if not provenance.exists():
        hashes={}
        for folder in ['isaac','scripts','config','tests','docs']:
            for src in (ROOT/folder).rglob('*'):
                if not src.is_file() or src.suffix not in ['.py','.sh','.json','.md'] or '__pycache__' in str(src) or 'assets' in src.parts:continue
                rel=src.relative_to(ROOT);target=provenance/rel;target.parent.mkdir(parents=True,exist_ok=True);shutil.copy2(src,target);hashes[str(rel)]=hashlib.sha256(target.read_bytes()).hexdigest()
        for name in ['README.md','AGENTS.md']:
            shutil.copy2(ROOT/name,provenance/name);hashes[name]=hashlib.sha256((provenance/name).read_bytes()).hexdigest()
        write(p/'provenance/source_sha256.json',hashes)
        shutil.copy2(BASE/'openpi_environment.json',p/'provenance/environment.json')
    stage=Usd.Stage.Open(str(p/'scene.usdc'))
    if not (p/'scene_portable.usdc').exists():
        for prim in stage.Traverse():
            for attr in prim.GetAttributes():
                value=attr.Get()
                if isinstance(value,Sdf.AssetPath) and value.path:
                    src=Path(value.resolvedPath or value.path)
                    if not src.is_absolute():src=p/src
                    if src.is_file():
                        name=hashlib.sha256(src.read_bytes()).hexdigest()[:12]+'_'+src.name;target=p/'scene_assets'/name;target.parent.mkdir(exist_ok=True);shutil.copy2(src,target);attr.Set(Sdf.AssetPath('scene_assets/'+name))
        stage.GetRootLayer().Export(str(p/'scene_portable.usdc'))
    m['raw_units_by_side']={}
    for side,names in m['dof_names_by_side'].items():
        kinds={prim.GetName():str(prim.GetTypeName()) for prim in stage.Traverse() if '/Arm_'+side+'/' in str(prim.GetPath()) and str(prim.GetTypeName()).endswith('Joint')}
        assert all(name in kinds for name in names)
        m['raw_units_by_side'][side]={name:('metre / newton' if kinds[name]=='PhysicsPrismaticJoint' else 'radian / newton-metre') for name in names}
    m.update(portable_scene='scene_portable.usdc',source_snapshot='provenance/source',cleaning_applied=False,
             sensor_note='Exact state replay with physics removed; render wall time differs from original simulated observation time.')
    with h5py.File(p/m['hdf5'],'r') as f:needs_attribute=f.attrs.get('appearance_version')!=m['appearance_version']
    if needs_attribute:
        with h5py.File(p/m['hdf5'],'r+') as f:f.attrs['appearance_version']=m['appearance_version']
    h=hashlib.sha256()
    with (p/m['hdf5']).open('rb') as f:
        for block in iter(lambda:f.read(16*1024*1024),b''):h.update(block)
    sha=h.hexdigest();(p/'hdf5.sha256').write_text(sha+'  '+m['hdf5']+'\n');write(p/'manifest.json',m)
    return p,m,sha

def baseline_hashes():
    path=BASE/'preserved_000000_000005_before20.json'
    if path.exists():return json.loads(path.read_text())
    rows=[]
    for ep in range(6):
        p=BASE/'raw'/f'episode_{ep:06d}';m=json.loads((p/'manifest.json').read_text());parquet=BASE/'lerobot/data/chunk-000'/f'episode_{ep:06d}.parquet';h=hashlib.sha256()
        with parquet.open('rb') as f:
            for b in iter(lambda:f.read(16*1024*1024),b''):h.update(b)
        rows.append({'episode_index':ep,'hdf5_sha256':(p/'hdf5.sha256').read_text().split()[0],'parquet_sha256':h.hexdigest()})
    write(path,rows);return rows

def training_protocol(plan):
    registry=json.loads((BASE/'registry.json').read_text());val=plan['suggested_validation_episode_indices'];clips=[];offset=0
    for row in registry['episodes']:
        ep=row['episode_index'];p=BASE/row['raw_path'];m=json.loads((p/'manifest.json').read_text())
        with h5py.File(p/m['hdf5'],'r') as f:
            mode=f['raw/actions/claw_mode'][:].astype(bool)
            np.testing.assert_array_equal(mode,f['task_control_valid'][:])
            valid=np.flatnonzero(np.convolve(mode.astype(int),np.ones(50,dtype=int),'valid')==50)
        clips.append({'episode_index':ep,'split':'validation' if ep in val else 'train','native_global_frame_start':offset,'eligible_50_step_chunk_starts_local':valid.tolist(),'all_raw_frames_retained':True});offset+=m['transitions']
    write(BASE/'training_window_plan.json',{'applied_to_dataset':False,'action_horizon':50,'train_episodes':[r['episode_index'] for r in registry['episodes'] if r['episode_index'] not in val],'validation_episodes':val,'clips':clips,'deployment_contract':'deterministic claw conversion before policy, joint-target execution adapter for right 6+closure, frozen return then deterministic restoration; do not feed joint targets into Cartesian env.step'})
    rng=np.random.default_rng(20270000);scenarios=[]
    for i in range(8):
        xy=rng.uniform([.155,.225],[.205,.275]);angle=[-42.,-20.,20.,42.][i%4]
        scenarios.append({'seed':20270000+i,'carrot_xy_m':xy.tolist(),'carrot_yaw_deg':angle})
    write(BASE/'unseen_pose_evaluation_plan.json',{'model_evaluated':False,'expert_demonstration_success_is_not_model_success':True,'requires_no_additional_training_demonstrations':True,'scenarios':scenarios})

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--target-count',type=int,required=True);ap.add_argument('--plan-only',action='store_true');ap.add_argument('--numeric-only',action='store_true');args=ap.parse_args()
    if args.target_count!=20:ap.error('This reviewed coverage plan targets 20 total episodes')
    plan=make_plan();original=baseline_hashes()
    if args.plan_only:print(json.dumps(plan,indent=2));return
    with cf.ThreadPoolExecutor(max_workers=2) as pool:
        jobs=[pool.submit(numeric,c) for c in plan['new_scenarios']];paths=[f.result() for f in jobs]
    write(BASE/'numeric_ready_000006_000019.json',{'complete':True,'paths':[str(p) for p in paths],'plan':plan})
    if args.numeric_only:return
    accepted=[]
    with cf.ThreadPoolExecutor(max_workers=3) as pool:
        jobs=[pool.submit(sensors,p) for p in paths]
        for ep,job in zip(range(6,20),jobs):
            p=job.result();run('isaac/convert_expert_lerobot.py',p,'--output',BASE/'lerobot','--prune-cache',python=EXPORT)
            p,m,sha=finalize_raw(p)
            registry=json.loads((BASE/'registry.json').read_text());items={r['episode_index']:r for r in registry['episodes']}
            items[ep]={'episode_index':ep,'id':f'episode_{ep:06d}','expert':True,'task_success':True,'seed':m['seed'],'raw_path':f'raw/episode_{ep:06d}','lerobot_path':'lerobot','control_hz':24,'physics_hz':240,'transitions':m['transitions'],'terminal_observations':1,'cleaning_applied':False,'appearance_version':m['appearance_version'],'raw_validation_passed':True,'lerobot_loader_validation_passed':True,'expert_quality_passed':True,'hdf5_sha256':sha,'initial_carrot_xy_m':m['scene_parameters']['carrot_xy_m'],'initial_carrot_yaw_deg':m['scene_parameters']['carrot_yaw_deg']}
            registry['episodes']=[items[i] for i in sorted(items)];write(BASE/'registry.json',registry)
            accepted.append(items[ep]);write(STATUS,{'complete':len(accepted)==14,'target_total':20,'new_accepted':accepted,'total_episodes':len(items),'cleaning_applied':False,'training_run':False,'policy_evaluated':False});print('ACCEPTED_EXPERT',ep,flush=True)
    for row in original:
        ep=row['episode_index'];p=BASE/'raw'/f'episode_{ep:06d}';assert (p/'hdf5.sha256').read_text().split()[0]==row['hdf5_sha256'];h=hashlib.sha256()
        with (BASE/'lerobot/data/chunk-000'/f'episode_{ep:06d}.parquet').open('rb') as f:
            for b in iter(lambda:f.read(16*1024*1024),b''):h.update(b)
        assert h.hexdigest()==row['parquet_sha256']
    training_protocol(plan);(BASE/'collection20_complete.marker').touch();print('TWENTY_EXPERTS_COMPLETE',flush=True)
if __name__=='__main__':main()
