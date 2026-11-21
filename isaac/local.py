"""Local Ubuntu entry: existing Isaac environment, isolated optional video package.

No AutoDL/root/Vulkan overrides; no real hardware or production collection batch.
"""
import argparse
from datetime import datetime
import importlib.util
import json
import os
from pathlib import Path
import signal
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def python_executable(value=None):
    candidates = [value, os.environ.get('PIPER_ISAAC_PYTHON'),
                  str(Path.home() / 'miniconda3/envs/isaaclab-heyman/bin/python')]
    selected = next((x for x in candidates if x), None)
    if selected is None:
        raise RuntimeError('Specify --python /path/to/Isaac/python')
    # Keep venv symlinks intact.
    path = Path(selected).expanduser().absolute()
    if not path.is_file() or not os.access(path, os.X_OK):
        raise RuntimeError('Isaac Python not executable: ' + str(path))
    return str(path)


def environment(python, cpu_usd=False):
    env = os.environ.copy()
    env['PYTHONDONTWRITEBYTECODE'] = '1'
    env['PYTHONUNBUFFERED'] = '1'
    env['NUMBA_CACHE_DIR'] = str(ROOT / '.cache/numba')
    additions = [str(ROOT / '.local-deps'), str(ROOT)]
    if cpu_usd:
        # Use precisely the USD bundled with the selected Isaac installation.
        # Do not install another usd-core ABI into the Isaac environment.
        code = "import importlib.util; from pathlib import Path; print(Path(importlib.util.find_spec('isaacsim').origin).parent)"
        folder = Path(subprocess.check_output([python, '-B', '-c', code], env=env, text=True).strip())
        candidates = sorted((folder / 'extscache').glob('omni.usd.libs-*'))
        if len(candidates) != 1:
            raise RuntimeError('Cannot uniquely find bundled USD libraries: ' + str(folder))
        usd = candidates[0]
        additions.append(str(usd))
        libraries = [str(Path(python).parent.parent / 'lib'), str(usd / 'bin')]
        env['LD_LIBRARY_PATH'] = ':'.join(libraries + ([env['LD_LIBRARY_PATH']] if env.get('LD_LIBRARY_PATH') else []))
    env['PYTHONPATH'] = os.pathsep.join(additions + ([env['PYTHONPATH']] if env.get('PYTHONPATH') else []))
    # CPU USD paths deliberately stay OUT of the Kit/GPU process environment.
    return env


def execute(command, env, stdout=None):
    print('LOCAL_COMMAND', json.dumps(command, ensure_ascii=False), flush=True)
    process = subprocess.Popen(command, cwd=ROOT, env=env, stdout=stdout,
                               stderr=subprocess.STDOUT if stdout else None,
                               start_new_session=True)
    try:
        result = process.wait()
        if result:
            raise subprocess.CalledProcessError(result, command)
    except BaseException:
        for sig, timeout in ((signal.SIGINT, 10), (signal.SIGTERM, 5), (signal.SIGKILL, 2)):
            try:
                os.killpg(process.pid, sig)
                process.wait(timeout=timeout)
                break
            except ProcessLookupError:
                break
            except subprocess.TimeoutExpired:
                continue
        raise


def dependency_check(python, env, require_video=True):
    code = '''import importlib,importlib.metadata as m,json,sys
print('ISAAC_PYTHON',sys.executable)
print('ISAAC_VERSION',m.version('isaacsim'))
if tuple(m.version('isaacsim').split('.')[:2]) not in (('5','1'),('6','2')):raise RuntimeError('Supported Isaac versions: 5.1 / 6.2')
for name in ['numpy','scipy','trimesh','PIL','numba','h5py','imageio']:
 importlib.import_module(name);print('DEPENDENCY_OK',name)
'''
    if require_video:
        code += "import imageio_ffmpeg;print('VIDEO_OK',imageio_ffmpeg.get_ffmpeg_exe())\n"
    execute([python, '-B', '-c', code], env)


def asset_check():
    required = ['assets/local/piperx/src/piper_mjlab/assets/agilex_piper_x/piper_x.urdf',
                'assets/local/sg100/right/hand.xml', 'assets/local/sg100/left/hand.xml',
                'assets/objects/carrot_ati/scene.gltf', 'assets/objects/tray_saandy/scene.gltf']
    missing = [name for name in required if not (ROOT / name).is_file()]
    if missing:
        raise RuntimeError('Run setup first; missing assets: ' + ', '.join(missing))


def gpu_check(env):
    result = subprocess.run(['nvidia-smi', '--query-gpu=name,driver_version,memory.total',
                             '--format=csv,noheader'], env=env, capture_output=True, text=True)
    if result.returncode:
        raise RuntimeError('This process cannot access NVIDIA devices. Run this command in the Ubuntu desktop terminal. '
                           'No driver changes were made. ' + result.stderr.strip())
    print('GPU', result.stdout.strip(), flush=True)


def build(python, cpu):
    asset_check()
    execute([python, '-B', str(ROOT / 'scripts/fetch_piperx.py'), '--offline'], cpu)
    target = ROOT / 'isaac/assets/piperx_right.usd/piper_x/piper_x.usda'
    if not target.is_file():
        execute([python, '-B', str(ROOT / 'isaac/import_arm_usd.py')], cpu)
    execute([python, '-B', str(ROOT / 'isaac/rebuild_assets.py')], cpu)
    print('LOCAL_ASSETS_BUILT: CPU asset build only; physics acceptance requires run.', flush=True)


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    p.add_argument('command', choices=['setup', 'check', 'test', 'build', 'run', 'render', 'teleop', 'teleop-check', 'teleop-dry-run'])
    p.add_argument('--python')
    p.add_argument('--manus-root', type=Path, default=Path.home() / 'manus-sg100-teleop')
    p.add_argument('--offline', action='store_true')
    p.add_argument('--direct-downloads', action='store_true')
    p.add_argument('--gui', action='store_true', help='Show the local physical simulation window')
    p.add_argument('--output', type=Path)
    p.add_argument('--input', type=Path)
    p.add_argument('--seed', type=int, default=20261121)
    p.add_argument('--pinch-mode', choices=['original', 'coordinated'], default='coordinated')
    p.add_argument('--sim-only', action='store_true', help='Use existing Manus sender; start only IK and Isaac')
    p.add_argument('--headless', action='store_true')
    p.add_argument('--seconds', type=float, default=0.)
    p.add_argument('--angle-port', type=int, default=5005)
    p.add_argument('--skeleton-port', type=int, default=5006)
    p.add_argument('--command-port', type=int, default=5010)
    p.add_argument('--right-id', type=int)
    p.add_argument('--ik-python')
    p.add_argument('--sdk-root')
    a = p.parse_args(argv)
    python = python_executable(a.python)
    normal = environment(python)
    if a.command == 'setup':
        dependency_check(python, normal, require_video=False)
        probe = subprocess.run([python, '-B', '-c', 'import imageio_ffmpeg'], env=normal,
                               stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        if probe.returncode:
            if a.offline:
                raise RuntimeError('Offline setup needs imageio-ffmpeg already installed or in .local-deps')
            # No NumPy/SciPy/Isaac package is upgraded. Optional pure Python video
            # helper and its ffmpeg binary stay in this ignored project directory.
            execute([python, '-m', 'pip', 'install', '--no-deps', '--target', str(ROOT / '.local-deps'),
                     'imageio-ffmpeg==0.6.0'], normal)
        cmd = [python, '-B', str(ROOT / 'scripts/setup_local_assets.py'), '--manus-root', str(a.manus_root)]
        if a.offline:
            cmd.append('--offline')
        if a.direct_downloads:
            cmd.append('--direct-downloads')
        execute(cmd, normal)
        dependency_check(python, normal)
        cpu = environment(python, cpu_usd=True)
        build(python, cpu)
        execute([python, '-B', '-m', 'unittest', 'discover', '-s', 'tests', '-v'], cpu)
        print('LOCAL_SETUP_COMPLETE: dependencies/assets/CPU tests passed; GPU grab is a separate acceptance step.')
        return 0
    if a.command in ('run', 'teleop', 'teleop-check', 'teleop-dry-run'):
        from isaac.teleop_launch import main as teleop_main
        return teleop_main(a, python, normal)
    cpu = environment(python, cpu_usd=True)
    if a.command == 'test':
        execute([python, '-B', '-m', 'unittest', 'discover', '-s', 'tests', '-v'], cpu)
        return 0
    if a.command == 'check':
        dependency_check(python, normal)
        asset_check()
        execute([python, '-B', str(ROOT / 'scripts/fetch_piperx.py'), '--offline'], normal)
        execute([python, '-B', '-c', 'from pxr import Usd,UsdPhysics; print("BUNDLED_USD_OK",Usd.GetVersion())'], cpu)
        gpu_check(normal)
        print('LOCAL_CHECK_PASS: dependency/asset/device checks; not a physics success claim.')
        return 0
    if a.command == 'build':
        build(python, cpu)
        return 0
    gpu_check(normal)
    if a.command == 'render':
        if a.input is None:
            p.error('render requires --input outputs/local_run_...')
        dependency_check(python, normal)
        execute([python, '-B', str(ROOT / 'isaac/render_attempt.py'), '--input', str(a.input.expanduser().resolve()),
                 '--stride', '3', '--samples', '32'], normal)
        return 0
    raise RuntimeError('Unknown local command: ' + a.command)



if __name__ == '__main__':
    def interrupted(*unused):
        raise KeyboardInterrupt
    signal.signal(signal.SIGTERM, interrupted)
    try:
        raise SystemExit(main())
    except KeyboardInterrupt:
        raise SystemExit(130)
    except (RuntimeError, ValueError, OSError, subprocess.SubprocessError) as error:
        print('LOCAL_ERROR: ' + str(error), file=sys.stderr)
        raise SystemExit(1)
