"""Collect thirty additional true-physics experts and two-view 32-SPP videos.

The first accepted episode is benchmarked end to end, then two pipelines continue
in the background. Legacy twenty captures/exports are only read for integrity.
"""
import argparse
import concurrent.futures
import copy
import datetime
import hashlib
import json
import os
from pathlib import Path
import shutil
import signal
import subprocess
import sys
import threading
import time
from zoneinfo import ZoneInfo
import numpy as np

ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
BASE=ROOT/'datasets/piper_sg100';OUT=ROOT/'outputs/offline_rgb2_32spp_000020_000049_transport_v3'
CONFIG=ROOT/'config/collection50.json';PLAN=BASE/'collection_plan_000020_000049_transport_v3.json'
LOCK=threading.Lock()
STOP=threading.Event()
from isaac.render_offline20 import atomic_json,sha,log


def sync_existing_twenty():
    """Register already-completed physical episodes without moving their source paths."""
    oldroot=ROOT/'outputs/offline_rgb2_32spp_20';old=json.loads((oldroot/'plan.json').read_text())
    regpath=BASE/'registry.json';reg=json.loads(regpath.read_text());entries={x['episode_index']:x for x in reg['episodes']}
    for e in old['episodes']:
        i=e['index'];source=Path(e['source']);m=json.loads((source/'manifest.json').read_text());rgb=json.loads((oldroot/f'episode_{i:06d}'/'manifest.json').read_text())
        if not m['numeric_complete'] or not rgb['complete']:raise RuntimeError('Historical episode is not complete')
        row=entries.setdefault(i,dict(episode_index=i,id=f'episode_{i:06d}',seed=m['seed'],raw_path=str(source.relative_to(BASE)),control_hz=24,physics_hz=240,transitions=m['transitions'],task_success=True,cleaning_applied=False,training_export_deferred=True))
        row.update(numeric_complete=True,physical_validation_passed=True,hdf5_sha256=sha(source/m['hdf5']),rgb_export=str(oldroot/f'episode_{i:06d}'),rgb_export_complete=True,physical_validation_source='completed20 recorded-state/quality audits; immutable source fingerprints preserved')
        (source/'hdf5.sha256').write_text(row['hdf5_sha256']+'  '+m['hdf5']+'\n')
    reg.update(collection_target_total=50,latest_collection_plan=str(PLAN),active_rgb_exports=[dict(path=str(oldroot),episode_indices=list(range(20))),dict(path=str(OUT),episode_indices=list(range(20,50)))])
    reg['episodes']=[entries[i] for i in sorted(entries)];atomic_json(regpath,reg)


def make_plan():
    if PLAN.exists():return json.loads(PLAN.read_text())
    from pxr import Usd,UsdGeom
    from isaac.task_geometry import horizontal_carrot_rotation
    old=json.loads((ROOT/'outputs/offline_rgb2_32spp_20/plan.json').read_text())
    scene=Path(old['episodes'][0]['source'])/'scene.usdc';stage=Usd.Stage.Open(str(scene))
    v=np.asarray(UsdGeom.Mesh(stage.GetPrimAtPath('/World/Carrot')).GetPointsAttr().Get());cfg=json.loads(CONFIG.read_text())
    anchors=[(.255,.25)]+[(float(x),float(y)) for y in [.15,.25,.35] for x in [.155,.205,.255,.305,.355] if not (x==.255 and y==.25)]
    cases=[];rejections=[]
    for j,(x,y) in enumerate(anchors):
        desired=[0,30] if j==0 else ([0,15 if j%2 else -15] if y==.35 else ([-45,45] if j%2 else [-30,30]))
        legal=[]
        for yaw in [-45,-30,-15,0,15,30,45]:
            R,_=horizontal_carrot_rotation(v,yaw);p=v@R.T+[x,y,0];lo=p.min(0);hi=p.max(0)
            good=lo[0]>=.02 and hi[0]<=.53 and lo[1]>=-.405 and hi[1]<=.405
            if good:legal.append(yaw)
            else:rejections.append(dict(carrot_xy_m=[x,y],yaw_deg=yaw,reason='full initial mesh outside right-table 2cm boundary'))
        chosen=[]
        for angle in desired:
            available=[a for a in legal if a not in chosen]
            if not available:raise RuntimeError('No two legal yaw values at planned position')
            chosen.append(min(available,key=lambda a:abs(a-angle)))
        for yaw in chosen:
            ep=20+len(cases);cases.append(dict(episode_index=ep,seed=20261119+ep,carrot_xy_m=[x,y],carrot_yaw_deg=float(yaw),position_id=j))
    if len(cases)!=30:raise RuntimeError('Expected exactly thirty new scenarios')
    plan=dict(target_total=50,new_episode_count=30,preserved_episodes=list(range(20)),new_scenarios=cases,centre_bounds_xy_m=[[.155,.355],[.15,.35]],yaw_range_deg=[-45,45],static_rejected_combinations=rejections,strategy='secure_transport_v3',initial_closure=.98,maximum_closure=1.,release_mode='original_height_open',config_sha256=sha(CONFIG),physics_only_raw=True,depth=False,lerobot_exported=False)
    atomic_json(PLAN,plan);return plan


def alive(pid):
    p=Path(f'/proc/{pid}/status')
    return p.exists() and not p.read_text().split('State:')[1].splitlines()[0].strip().startswith('Z')


def command(cmd,logfile,timeout=2400,pidfile=None):
    with logfile.open('a') as f:
        proc=subprocess.Popen(cmd,cwd=ROOT,stdout=f,stderr=subprocess.STDOUT,start_new_session=True)
        if pidfile is not None:pidfile.write_text(str(proc.pid))
        try:
            rc=proc.wait(timeout=timeout)
            if rc:raise RuntimeError(f'{Path(cmd[2]).name} exited {rc}: {logfile}')
        except BaseException:
            # Renderer grandchildren inherit this group; do not leave orphaned
            # GPU workers after an interrupted/timed-out command.
            try:os.killpg(proc.pid,signal.SIGTERM)
            except ProcessLookupError:pass
            try:proc.wait(timeout=5)
            except subprocess.TimeoutExpired:
                try:os.killpg(proc.pid,signal.SIGKILL)
                except ProcessLookupError:pass
                proc.wait(timeout=5)
            raise


def numeric(case):
    ep=case['episode_index'];accepted=BASE/'raw'/f'episode_{ep:06d}'
    if (accepted/'physical_validation.json').exists():return accepted,json.loads((accepted/'pipeline_timing.json').read_text())
    for attempt in range(2):
        if STOP.is_set():raise RuntimeError('Collection cancelled after a failed planned case')
        p=BASE/'pending50_transport_v3'/f'episode_{ep:06d}_attempt{attempt}';p.mkdir(parents=True,exist_ok=True)
        result=p/'result.json'
        if not result.exists():
            pf=p/'numeric.pid'
            if pf.exists():
                pid=int(pf.read_text());deadline=time.monotonic()+1800
                while alive(pid):
                    if time.monotonic()>deadline:raise RuntimeError('Existing physical attempt did not finish in thirty minutes')
                    time.sleep(2)
            if not result.exists():
                if (p/'trace.npz').exists():raise RuntimeError('Incomplete capture requires inspection; refusing overwrite')
                start=time.time();atomic_json(p/'timing_start.json',dict(start_wall=start,start_utc=datetime.datetime.now(datetime.timezone.utc).isoformat()))
                xy=case['carrot_xy_m']
                cmd=[sys.executable,'-u','isaac/record_attempt.py','--expert','--strategy','secure_transport_v3','--scene-config',str(CONFIG),'--episode-index',str(ep),'--carrot-x',str(xy[0]),'--carrot-y',str(xy[1]),'--carrot-yaw-deg',str(case['carrot_yaw_deg']),'--seed',str(case['seed']),'--output',str(p)]
                try:command(cmd,p/'numeric.log',timeout=1800,pidfile=p/'numeric.pid')
                except RuntimeError as ex:log('PHYSICAL_ATTEMPT_EXIT',episode=ep,attempt=attempt,error=str(ex))
        if not result.exists():raise RuntimeError('No physical attempt result; inspect the numeric log')
        numeric_end=result.stat().st_mtime;start=json.loads((p/'timing_start.json').read_text())['start_wall'];elapsed=numeric_end-start
        r=json.loads(result.read_text());mp=p/'manifest.json'
        if not mp.exists() or r.get('numeric_capture_failed'):
            atomic_json(p/'rejected.json',r);continue
        qstart=time.monotonic()
        command([sys.executable,'-u','isaac/analyze_attempt.py','--input',str(p)],p/'quality.log')
        from isaac.collect_batch import clearance
        from isaac.expert_quality import recorded_geometry_quality
        clearance(p);r=recorded_geometry_quality(p)
        from isaac.secure_grip import recorded_grip_quality
        r['grip_quality_240hz']=recorded_grip_quality(p)
        r['secure_grip_quality_passed']=bool(r['grip_quality_240hz']['max_translation_m']<=.003 and r['grip_quality_240hz']['max_rotation_deg']<=5. and r.get('placement',{}).get('release_mode')=='original_height_open' and r.get('expert_strategy')=='secure_transport_v3')
        r['expert_quality_passed']=bool(r['expert_quality_passed'] and r['secure_grip_quality_passed'])
        m=json.loads(mp.read_text());np.testing.assert_allclose(m['scene_parameters']['carrot_xy_m'],case['carrot_xy_m'],atol=1e-9)
        if abs(m['scene_parameters']['carrot_yaw_deg']-case['carrot_yaw_deg'])>1e-8:raise RuntimeError('Recorded planned pose changed')
        atomic_json(result,r);m.update(result=r,collection_case=case,coverage_plan=PLAN.name,expert_strategy='secure_transport_v3');atomic_json(mp,m)
        if not r['expert_quality_passed']:
            atomic_json(p/'rejected.json',r);log('REJECTED_EXPANDED_PHYSICS',episode=ep,attempt=attempt,result=r);continue
        timing=dict(numeric_wall_seconds=elapsed,quality_wall_seconds=time.monotonic()-qstart,attempt=attempt)
        atomic_json(p/'physical_validation.json',dict(passed=True,result=r,raw_cleaning_applied=False))
        atomic_json(p/'pipeline_timing.json',timing)
        (p/'hdf5.sha256').write_text(sha(p/m['hdf5'])+'  '+m['hdf5']+'\n')
        if accepted.exists():raise RuntimeError('Accepted episode path already exists')
        p.rename(accepted)
        with LOCK:
            regpath=BASE/'registry.json';reg=json.loads(regpath.read_text());entries={e['episode_index']:e for e in reg['episodes']}
            entries[ep]=dict(episode_index=ep,id=f'episode_{ep:06d}',raw_path=str(accepted.relative_to(BASE)),numeric_complete=True,physical_validation_passed=True,expert_quality_passed=True,task_success=True,seed=case['seed'],hdf5_sha256=sha(accepted/m['hdf5']),control_hz=24,physics_hz=240,transitions=m['transitions'],raw_sensor_storage_complete=False,rgb_export=str(OUT/f'episode_{ep:06d}'),rgb_export_complete=False,expert_strategy='secure_transport_v3',cleaning_applied=False,training_export_deferred=True)
            reg['episodes']=[entries[i] for i in sorted(entries)];atomic_json(regpath,reg)
        log('EXPANDED_PHYSICS_ACCEPTED',episode=ep,seconds=elapsed,placement=r['placement'],max_slip=r['max_closed_hand_object_slip_m'])
        return accepted,timing
    raise RuntimeError(f'Planned episode {ep} failed twice; preserve the planned difficulty and fix the controller')


def pipeline(case):
    if STOP.is_set():raise RuntimeError('Collection cancelled after a failed planned case')
    ep=case['episode_index'];p,timing=numeric(case)
    if STOP.is_set():raise RuntimeError('Physical capture retained; rendering cancelled after peer failure')
    logpath=OUT/f'episode_{ep:06d}.render.log'
    manifest=OUT/f'episode_{ep:06d}'/'manifest.json'
    complete=False
    if manifest.exists():
        m=json.loads(manifest.read_text());v=manifest.parent/m['video']['file']
        complete=m.get('complete') and v.exists() and sha(v)==m['video']['sha256']
    if not complete:command([sys.executable,'-u','isaac/render_expanded_episode.py','--input',str(BASE),'--output',str(OUT),'--episode',str(ep)],logpath,timeout=3600,pidfile=OUT/f'episode_{ep:06d}.render.pid')
    render=json.loads((OUT/f'episode_{ep:06d}'/'render_timing.json').read_text());timing['render_wall_seconds']=render['render_wall_seconds'];timing['pipeline_wall_seconds']=sum(timing[k] for k in ['numeric_wall_seconds','quality_wall_seconds','render_wall_seconds'])
    atomic_json(p/'pipeline_timing.json',timing)
    with LOCK:
        regpath=BASE/'registry.json';reg=json.loads(regpath.read_text())
        for entry in reg['episodes']:
            if entry['episode_index']==ep:entry['rgb_export_complete']=True
        atomic_json(regpath,reg)
        done=[]
        for f in OUT.glob('episode_*/manifest.json'):
            m=json.loads(f.read_text())
            if m.get('complete'):done.append(m['episode_index'])
        atomic_json(OUT/'batch_status.json',dict(new_target=30,completed_episodes=sorted(done),completed_count=len(done),last_episode=ep,last_pipeline_timing=timing))
    log('EXPANDED_PIPELINE_COMPLETE',episode=ep,timing=timing)
    return timing


def main():
    ap=argparse.ArgumentParser();ap.add_argument('--prepare-only',action='store_true');args=ap.parse_args()
    os.chdir(ROOT);OUT.mkdir(exist_ok=True)
    import fcntl
    lock=(OUT/'.collection.lock').open('a');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    try:
        plan=make_plan()
        if sha(CONFIG)!=plan['config_sha256']:raise RuntimeError('Frozen expanded collection config changed')
        if shutil.disk_usage(ROOT).free<40*2**30:raise RuntimeError('At least 40 GiB free disk is required for this batch')
        sync_existing_twenty()
        old=json.loads((ROOT/'outputs/offline_rgb2_32spp_20/plan.json').read_text())
        for e in old['episodes']:
            for name,h in e['hashes'].items():
                if sha(Path(e['source'])/name)!=h:raise RuntimeError('Protected twenty-episode source changed')
        settings=copy.deepcopy(old['settings']);batch_hash=hashlib.sha256(json.dumps(dict(plan=plan,settings=settings),sort_keys=True).encode()).hexdigest()
        output_plan=dict(schema='incremental_rgb2_batch_v1',job_hash=batch_hash,settings=settings,collection_plan=str(PLAN),episode_indices=list(range(20,50)),source_count=30)
        if (OUT/'plan.json').exists() and json.loads((OUT/'plan.json').read_text())['job_hash']!=batch_hash:raise RuntimeError('Expanded batch identity changed')
        atomic_json(OUT/'plan.json',output_plan)
        if args.prepare_only:print(json.dumps(plan,indent=2));return
        if (OUT/'error.json').exists():
            errors=OUT/'previous_errors';errors.mkdir(exist_ok=True)
            (OUT/'error.json').rename(errors/f'error_{time.time_ns()}.json')
            log('RESUMING_AFTER_RECORDED_ERROR',preserved_error_directory=str(errors))
        first=pipeline(plan['new_scenarios'][0])
        now=datetime.datetime.now(ZoneInfo('Asia/Shanghai'));remaining=29
        best_seconds=remaining*first['pipeline_wall_seconds']/2
        conservative_seconds=best_seconds*1.35+1800
        estimate=dict(first_episode_index=20,first_timing=first,remaining_episodes=remaining,parallel_pipelines=2,estimate_created_china=now.isoformat(),estimated_remaining_seconds=best_seconds,conservative_remaining_seconds=conservative_seconds,estimated_finish_china=(now+datetime.timedelta(seconds=best_seconds)).isoformat(),suggested_not_before_shutdown_china=(now+datetime.timedelta(seconds=conservative_seconds)).isoformat(),shutdown_is_not_scheduled=True,basis='one complete physical/QC/32SPP render/video sample; expanded boundary attempts may take longer')
        atomic_json(OUT/'first_episode_time_estimate.json',estimate);log('FIRST_EPISODE_END_TO_END_BENCHMARK',**estimate)
        pool=concurrent.futures.ThreadPoolExecutor(max_workers=2)
        jobs=[pool.submit(pipeline,c) for c in plan['new_scenarios'][1:]]
        try:
            for f in concurrent.futures.as_completed(jobs):f.result()
        except BaseException as ex:
            STOP.set()
            atomic_json(OUT/'error.json',dict(error=str(ex),state='stopping_after_failed_planned_case',time=time.time()))
            for f in jobs:f.cancel()
            raise
        finally:pool.shutdown(wait=True,cancel_futures=True)
        atomic_json(OUT/'complete.json',dict(complete=True,job_hash=batch_hash,episodes=30,episode_indices=list(range(20,50)),total_physical_experts=50,video_files=[f'episode_{i:06d}/expert_{i:06d}.mp4' for i in range(20,50)]))
        log('THIRTY_ADDITIONAL_EXPERTS_COMPLETE',episodes=30,total=50)
    except BaseException as ex:
        import traceback
        atomic_json(OUT/'error.json',dict(error=str(ex),traceback=traceback.format_exc(),time=time.time()));raise


if __name__=='__main__':main()
