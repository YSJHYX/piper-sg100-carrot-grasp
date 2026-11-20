"""Render identical selected recorded frames at chosen SPP, outside batch outputs."""
import argparse
import copy
import hashlib
import json
from pathlib import Path
import subprocess
import sys
from types import SimpleNamespace

import render_offline20 as replay


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--source-plan',type=Path,required=True)
    ap.add_argument('--output',type=Path,required=True)
    ap.add_argument('--spp',type=int,required=True)
    ap.add_argument('--episode',type=int,default=0)
    ap.add_argument('--segments',default='504:528,552:576,768:792',help='Exclusive source-frame ranges; concatenated with original frame labels')
    ap.add_argument('--render-worker',action='store_true',help=argparse.SUPPRESS)
    args=ap.parse_args();args.output=args.output.resolve();args.source_plan=args.source_plan.resolve()
    source=json.loads(args.source_plan.read_text());episode=next(e for e in source['episodes'] if e['index']==args.episode)
    indices=[]
    for segment in args.segments.split(','):
        a,b=map(int,segment.split(':'));indices.extend(range(a,b))
    indices=sorted(set(indices))
    if args.spp<1 or not indices or indices[0]<0 or indices[-1]>=episode['observations']:ap.error('Invalid SPP or source frame ranges')
    source_output=args.source_plan.parent
    if args.output==source_output or args.output in source_output.parents or source_output in args.output.parents:
        ap.error('Preview must use a separate output directory')
    args.output.mkdir(parents=True,exist_ok=True)
    settings=copy.deepcopy(source['settings']);settings['spp']=args.spp;settings['preview_source_frames']=indices
    identity=dict(settings=settings,source_hashes=episode['hashes'],numeric_records=episode['numeric_records'])
    job_hash=hashlib.sha256(json.dumps(identity,sort_keys=True).encode()).hexdigest()
    plan=dict(job_hash=job_hash,settings=settings,episodes=[episode],parent_job_hash=source['job_hash'],preview_only=True)
    plan_path=args.output/'plan.json'
    if plan_path.exists() and json.loads(plan_path.read_text())['job_hash']!=job_hash:raise RuntimeError('Preview settings changed; use a new directory')
    replay.atomic_json(plan_path,plan)
    if args.render_worker:
        options=SimpleNamespace(output=args.output,worker=args.episode,spp=args.spp,resume=True,min_free_gb=3,retries=3)
        replay.worker(options,plan,frame_indices=indices);return
    subprocess.run([sys.executable,'-u',str(Path(__file__).resolve()),'--source-plan',str(args.source_plan),'--output',str(args.output),'--spp',str(args.spp),'--episode',str(args.episode),'--segments',args.segments,'--render-worker'],check=True)
    from PIL import Image,ImageDraw
    import imageio.v2 as imageio
    import imageio_ffmpeg
    ep=args.output/f'episode_{args.episode:06d}'
    final=args.output/f'preview_{args.spp}spp.mp4';tmp=args.output/f'preview_{args.spp}spp.tmp.mp4'
    with imageio.get_writer(str(tmp),fps=episode['hz'],codec='libx264',quality=9,macro_block_size=2,ffmpeg_log_level='error',ffmpeg_params=['-movflags','+faststart']) as writer:
        for i in indices:
            d=ep/'frames'/f'{i:06d}'
            if not replay.frame_valid(d,job_hash,episode,i):raise RuntimeError('Invalid preview frame')
            fm=json.loads((d/'frame.json').read_text());canvas=Image.new('RGB',(960,512),(18,23,30));draw=ImageDraw.Draw(canvas)
            draw.text((8,8),f"{args.spp} SPP | source frame {i} | {fm['phase']} | replay, physics disabled",fill='white')
            with Image.open(d/'cam_high.png') as im:canvas.paste(im,(0,32))
            with Image.open(d/'cam_right_wrist.png') as im:canvas.paste(im,(320,32))
            import numpy as np
            writer.append_data(np.asarray(canvas))
    count,seconds=imageio_ffmpeg.count_frames_and_secs(str(tmp))
    if count!=len(indices):raise RuntimeError('Preview video decode/frame count mismatch')
    tmp.replace(final)
    times=[json.loads((ep/'frames'/f'{i:06d}'/'frame.json').read_text()) for i in indices]
    replay.atomic_json(args.output/'preview_manifest.json',dict(complete=True,preview_only=True,source_episode=args.episode,source_frame_indices=indices,settings=settings,video=final.name,video_sha256=replay.sha(final),decoded_frames=count,duration=seconds,physics_recomputed=False,source_hashes=episode['hashes']))
    replay.log('PREVIEW_COMPLETE',spp=args.spp,frames=count,video=str(final))


if __name__=='__main__':main()
