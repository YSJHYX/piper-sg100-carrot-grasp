"""Own local SDK/IK/Isaac processes while reusing manus-sg100-teleop/linux intact."""
from datetime import datetime
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import subprocess
import tempfile
import time

ROOT = Path(__file__).resolve().parents[1]


def prepare_plan(args, python, output):
    manus = args.manus_root.expanduser().resolve()
    entry = manus/'linux/run_isaac.py'
    if not entry.is_file():
        raise FileNotFoundError('Missing existing Linux Manus entry: ' + str(entry))
    spec = importlib.util.spec_from_file_location('piper_existing_manus_launcher', entry)
    upstream = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(upstream)
    argv = ['--hand', 'right', '--pinch-mode', args.pinch_mode,
            '--angle-port', str(args.angle_port), '--skeleton-port', str(args.skeleton_port),
            '--command-port', str(args.command_port), '--seconds', str(args.seconds)]
    for key in ('ik_python', 'sdk_root', 'right_id'):
        value = getattr(args, key, None)
        if value is not None:
            argv += ['--'+key.replace('_', '-'), str(value)]
    if args.sim_only:
        argv.append('--sim-only')
    a = upstream.parser().parse_args(argv)
    a.ik_python = upstream.python_path(a.ik_python)
    a.isaac_python = upstream.python_path(python)
    if not a.sim_only and not a.sdk_root:
        raise RuntimeError('Set MANUS_SDK_ROOT, --sdk-root, or existing linux/.local.json sdk_root')
    if (len({a.angle_port, a.skeleton_port, a.command_port}) != 3
            or any(not 1024 <= n <= 65535 for n in (a.angle_port, a.skeleton_port, a.command_port))
            or not 0 <= a.seconds < float('inf')
            or (a.right_id is not None and not 0 < a.right_id <= 0xffffffff)):
        raise ValueError('Invalid ports, glove ID or duration')
    plan = upstream.commands(a, output)
    plan['simulation'] = [python, '-B', str(ROOT/'isaac/teleop.py'), '--manus-root', str(manus),
                          '--command-port', str(a.command_port), '--seconds', str(a.seconds), '--output', str(output)]
    if args.headless:
        plan['simulation'].append('--headless')
    return upstream, a, plan


def main(args, python, normal):
    args.manus_root = args.manus_root.expanduser().resolve()
    output = (args.output or ROOT/'outputs'/datetime.now().strftime('teleop_%Y%m%d_%H%M%S_%f')).expanduser().resolve()
    upstream, a, plan = prepare_plan(args, python, output)
    if args.command == 'teleop-dry-run':
        print(json.dumps(dict(mode='natural_teleop', output=str(output), commands=plan,
                             note='No SDK, sockets, GPU or motion started'), indent=2))
        return 0
    if args.command == 'teleop-check':
        with tempfile.TemporaryDirectory(prefix='piper-manus-check-') as folder:
            _, _, check = prepare_plan(args, python, Path(folder))
            subprocess.run(check['reference'], cwd=args.manus_root, check=True, timeout=60)
            subprocess.run(check['sender']+['--check'], cwd=args.manus_root, check=True, timeout=30)
        from isaac.local import environment
        code = ('from pathlib import Path; from isaac.teleop_control import check_hand_model; '
                'import sys; print(check_hand_model(Path(sys.argv[1]),Path(sys.argv[2])))')
        subprocess.run([python, '-B', '-c', code, str(args.manus_root), str(ROOT/'assets/local/sg100/right')],
                       env=environment(python), cwd=ROOT, check=True, timeout=30)
        print('TELEOP_CPU_CHECK_PASS: existing retargeter/model/SDK ABI; no GPU or USB initialized')
        return 0
    from isaac.local import gpu_check
    gpu_check(normal)
    if not args.headless and not (normal.get('DISPLAY') or normal.get('WAYLAND_DISPLAY')):
        raise RuntimeError('Use a desktop terminal for the interactive window')
    upstream.preflight_ports(a)
    output.mkdir(parents=True, exist_ok=False)
    files = ['linux/isaac_worker.py', 'linux/coordinated_pinch.py', 'linux/manus_sender.py',
             'simulation/shared/sg100/live_manus_sg100_hands.py',
             'simulation/shared/sg100/live_manus_sg100_direct.py',
             'simulation/shared/sg100/sg100_collision_guard.py',
             'simulation/shared/sg100/sg100_hands_core.py',
             'simulation/shared/sg100/sg100_hands/right/hand.xml',
             'simulation/shared/sg100/sg100_hands/right/ik.json',
             'simulation/shared/sg100/sg100_hands/right/angle_map.json']
    hashes = {name: hashlib.sha256((args.manus_root/name).read_bytes()).hexdigest() for name in files}
    for name in ('isaac/env.py', 'isaac/teleop.py', 'isaac/teleop_control.py', 'isaac/teleop_launch.py',
                 'assets/local/sg100/right/hand.xml'):
        hashes['piper/'+name] = hashlib.sha256((ROOT/name).read_bytes()).hexdigest()
    (output/'launch.json').write_text(json.dumps(dict(mode='natural_teleop', commands=plan,
        pinch_mode=a.pinch_mode, source_sha256=hashes, automatic_gripper=False,
        frozen_hand_joints=[], initial_hand_enabled=False), indent=2))
    processes, logs = [], []
    def launch(name):
        log = (output/(name+'.log')).open('x')
        logs.append(log)
        child = subprocess.Popen(plan[name], cwd=args.manus_root if name != 'simulation' else ROOT,
                                 env=normal if name == 'simulation' else os.environ.copy(),
                                 stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
        processes.append((name, child))
        return child
    print('TELEOP_OUTPUT', output, flush=True)
    try:
        worker = launch('worker')
        upstream.wait_ready(worker, output/'worker.log', 'WORKER_READY', 60, processes)
        sim = launch('simulation')
        upstream.wait_ready(sim, output/'simulation.log', 'TELEOP_READY', 300, processes)
        if not args.sim_only:
            launch('sender')
        print('TELEOP_READY: enable hand explicitly; preview/Move or drag target marker for arm', flush=True)
        next_report = time.monotonic()
        while sim.poll() is None:
            for name, child in processes:
                if child is not sim and child.poll() is not None:
                    raise RuntimeError(f'{name} exited ({child.returncode}); see {output}/{name}.log')
            if time.monotonic() >= next_report:
                upstream.report_status(output)
                next_report = time.monotonic()+1
            time.sleep(.2)
        if sim.returncode:
            raise RuntimeError(f'Interactive simulation failed ({sim.returncode}); see {output}/simulation.log')
        return 0
    finally:
        for _, process in reversed(processes):
            upstream.stop_process(process)
        for log in logs:
            log.close()
        print('Teleop SDK/IK/Isaac child processes stopped.', flush=True)
