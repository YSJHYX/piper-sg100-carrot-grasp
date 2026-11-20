"""Render one completed expanded episode into the incremental thirty-episode batch."""
import argparse
import hashlib
import json
from pathlib import Path
import threading
import time
from types import SimpleNamespace
import render_offline20 as r


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--input',type=Path,required=True);ap.add_argument('--output',type=Path,required=True)
    ap.add_argument('--episode',type=int,required=True);args=ap.parse_args()
    started=time.monotonic();args.output=args.output.resolve()
    import fcntl
    locks=args.output/'render_plans';locks.mkdir(exist_ok=True)
    lock=(locks/f'episode_{args.episode:06d}.lock').open('a');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    rootplan=json.loads((args.output/'plan.json').read_text());settings=rootplan['settings']
    if settings['spp']!=32 or settings['camera_names']!=list(r.CAMERAS):raise RuntimeError('Unexpected approved RGB settings')
    opts=SimpleNamespace(input=args.input.resolve(),start=args.episode,stop=args.episode+1)
    episodes,ignored=r.discover(opts);e=episodes[0];audit=r.crop_audit(episodes)
    roi=settings['rois']['cam_high']
    for row in audit['per_episode']:
        lo=row['all_frame_pixel_bounds']
        if lo[0]<roi[0] or lo[1]<roi[1] or lo[2]>=roi[2] or lo[3]>=roi[3]:raise RuntimeError('Expanded episode exceeds the fixed high ROI; keep physics and inspect crop before continuing')
    identity=dict(settings=settings,source=dict(index=e['index'],hashes=e['hashes'],numeric_records=e['numeric_records']))
    job_hash=hashlib.sha256(json.dumps(identity,sort_keys=True).encode()).hexdigest()
    plan=dict(job_hash=job_hash,batch_job_hash=rootplan['job_hash'],settings=settings,episodes=[e],crop_audit=audit)
    plans=args.output/'render_plans';plans.mkdir(exist_ok=True);pp=plans/f'episode_{args.episode:06d}.json'
    if pp.exists() and json.loads(pp.read_text())['job_hash']!=job_hash:raise RuntimeError('Existing episode source/settings changed')
    r.atomic_json(pp,plan)
    options=SimpleNamespace(input=args.input.resolve(),output=args.output,spp=32,resume=True,min_free_gb=3,retries=3,batch_size=192,max_frame_seconds=20,max_worker_restarts=2,worker_plan=pp)
    manifest=r.render_episode(options,e,plan,threading.Event())
    r.atomic_json(args.output/f'episode_{args.episode:06d}'/'render_timing.json',dict(render_wall_seconds=time.monotonic()-started,observations=e['observations'],transitions=e['transitions'],video=manifest['video']))
    r.log('EXPANDED_EPISODE_RENDERED',episode=args.episode,seconds=time.monotonic()-started)


if __name__=='__main__':main()
