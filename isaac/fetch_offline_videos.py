"""Fetch atomically published, checksum-verified viewing videos over SSH.

Credentials come only from CARROT_SSH_PASSWORD (or an SSH agent). No raw data is
changed. Each download is streamed to a temporary file and atomically published.
"""
import argparse
import hashlib
import json
import os
from pathlib import Path, PurePosixPath
import shlex
import time

import paramiko


def digest(path):
    h=hashlib.sha256()
    with path.open('rb') as f:
        for b in iter(lambda:f.read(1<<20),b''):h.update(b)
    return h.hexdigest()


def download(client,remote_path,target):
    """Stream through SSH, also supporting older Paramiko without SFTP limits."""
    stdin,stdout,stderr=client.exec_command('cat -- '+shlex.quote(str(remote_path)),timeout=120)
    stdin.close()
    try:
        with target.open('wb') as f:
            for block in iter(lambda:stdout.read(1<<20),b''):f.write(block)
            f.flush();os.fsync(f.fileno())
        status=stdout.channel.recv_exit_status()
        if status:raise OSError('Remote download failed: '+stderr.read().decode(errors='replace'))
    finally:
        stdout.close();stderr.close()


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--host',required=True);ap.add_argument('--port',type=int,default=22)
    ap.add_argument('--user',default='root');ap.add_argument('--remote-output',required=True)
    ap.add_argument('--output',type=Path,required=True);ap.add_argument('--count',type=int,default=20)
    ap.add_argument('--poll-seconds',type=float,default=45)
    ap.add_argument('--start',type=int,default=0,help='First episode index to deliver')
    ap.add_argument('--expected-spp',type=int,default=None)
    args=ap.parse_args();args.output.mkdir(parents=True,exist_ok=True)
    remote=PurePosixPath(args.remote_output);failures=0
    while True:
        client=paramiko.SSHClient();client.load_system_host_keys()
        try:
            client.connect(args.host,port=args.port,username=args.user,password=os.environ.get('CARROT_SSH_PASSWORD'),timeout=20,auth_timeout=20,banner_timeout=20)
            with client.open_sftp() as s:
                s.get_channel().settimeout(90)
                def read_json(p):
                    try:
                        with s.open(str(p),'r') as f:return json.load(f)
                    except FileNotFoundError:return None
                err=read_json(remote/'error.json')
                if err:raise RuntimeError('Remote rendering stopped: '+err['error'])
                plan=read_json(remote/'plan.json')
                if not plan:raise RuntimeError('Renderer plan missing')
                if args.expected_spp is not None and plan['settings']['spp']!=args.expected_spp:
                    raise RuntimeError('Renderer SPP differs from requested delivery')
                done=[]
                for i in range(args.start,args.start+args.count):
                    m=read_json(remote/f'episode_{i:06d}'/'manifest.json')
                    if not m or not m.get('complete'):continue
                    if m.get('batch_job_hash',m['job_hash'])!=plan['job_hash'] or m['camera_names']!=['cam_high','cam_right_wrist']:
                        raise RuntimeError('Unexpected video manifest')
                    v=m['video'];dst=args.output/v['file']
                    if Path(v['file']).name!=v['file'] or m['episode_index']!=i:raise RuntimeError('Invalid video filename/episode')
                    if not dst.exists() or digest(dst)!=v['sha256']:
                        tmp=dst.with_name(dst.name+'.part')
                        download(client,remote/f'episode_{i:06d}'/v['file'],tmp)
                        if digest(tmp)!=v['sha256']:raise RuntimeError('Video download checksum failed')
                        os.replace(tmp,dst)
                        print('VIDEO_DELIVERED',i,dst,flush=True)
                    done.append(dict(episode=i,file=str(dst.resolve()),sha256=v['sha256'],frames=v['frames'],fps=v['fps']))
                status=dict(complete=len(done)==args.count,downloaded=len(done),requested=args.count,spp=plan['settings']['spp'],job_hash=plan['job_hash'],videos=done)
                tmp=args.output/'delivery.json.tmp';tmp.write_text(json.dumps(status,indent=2),encoding='utf8');os.replace(tmp,args.output/'delivery.json')
                if status['complete']:print('ALL_VIDEOS_DELIVERED',len(done),flush=True);return
                failures=0
        except (OSError,paramiko.SSHException) as ex:
            failures+=1;print('CONNECTION_FAILURE',failures,str(ex),flush=True)
            if failures>=5:raise
        finally:client.close()
        time.sleep(args.poll_seconds)


if __name__=='__main__':main()
