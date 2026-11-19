"""Collect and verify five additional complete simulated expert episodes."""
import concurrent.futures as cf,json,os,time,subprocess,hashlib,itertools
from pathlib import Path
import numpy as np,h5py
from scipy.spatial.transform import Rotation
ROOT=Path(__file__).resolve().parents[1];os.chdir(ROOT)
PY='/root/autodl-tmp/env_isaaclab/bin/python'
EXPORT='/root/autodl-tmp/carrot-export-tools/venv/bin/python'
BASE=ROOT/'datasets/piper_sg100';STATUS=BASE/'batch_000001_000005.json'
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

def worker(ep):
    dst=BASE/'raw'/f'episode_{ep:06d}'
    if (dst/'validation.json').exists():return dst
    for attempt in range(10):
        p=BASE/'pending'/f'episode_{ep:06d}_attempt{attempt}';p.mkdir(parents=True,exist_ok=True)
        if not (p/'result.json').exists():
            pidfile=p/'numeric.pid'
            if pidfile.exists():
                pid=int(pidfile.read_text());proc=Path(f'/proc/{pid}')
                while proc.exists() and 'record_attempt.py' in (proc/'cmdline').read_bytes().decode(errors='replace'):
                    time.sleep(10)
            if not (p/'result.json').exists():
                with (p/'numeric.log').open('a') as log:
                    subprocess.run([PY,'-u','isaac/record_attempt.py','--expert','--episode-index',str(ep),'--randomize','--seed',str(20261119+ep+1000*attempt),'--output',str(p)],stdout=log,stderr=subprocess.STDOUT,check=True)
        run('isaac/analyze_attempt.py',p);r=clearance(p)
        if not (r['task_success'] and r['finite_trace'] and r['min_right_hand_left_arm_aabb_clearance_m']>.03):
            (p/'rejected.json').write_text(json.dumps(r,indent=2));print('REJECTED',ep,attempt,flush=True);continue
        m=json.loads((p/'manifest.json').read_text())
        if not m.get('sensor_complete'):run('isaac/export_expert.py',p,'--samples',4)
        run('isaac/validate_expert.py',p)
        print('RAW_READY',ep,str(p),flush=True);return p
    raise RuntimeError(f'No accepted expert for episode {ep}')

def main():
    records=[]
    with cf.ThreadPoolExecutor(max_workers=2) as pool:
        futures={i:pool.submit(worker,i) for i in range(1,6)}
        for ep,f in futures.items():
            p=f.result()
            run('isaac/convert_expert_lerobot.py',p,'--output',BASE/'lerobot',python=EXPORT)
            dst=BASE/'raw'/f'episode_{ep:06d}'
            if p!=dst:p.rename(dst)
            m=json.loads((dst/'manifest.json').read_text());h=hashlib.sha256()
            with (dst/m['hdf5']).open('rb') as raw:
                for b in iter(lambda:raw.read(16*1024*1024),b''):h.update(b)
            (dst/'hdf5.sha256').write_text(h.hexdigest()+'  '+m['hdf5']+'\n')
            records.append({'episode_index':ep,'path':str(dst),'seed':m.get('seed'),'transitions':m['transitions'],'sha256':h.hexdigest(),'result':m['result']})
            STATUS.write_text(json.dumps({'accepted':records,'requested':5,'complete':len(records)==5},indent=2))
            print('ACCEPTED',ep,flush=True)
if __name__=='__main__':main()
