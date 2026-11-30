"""Numeric HDF5 writer, optionally in an existing isolated Python environment.

No USD/Isaac/AVP imports. Uses only NumPy and h5py already on this machine.
"""
import json
import os
from pathlib import Path
import subprocess
import sys
import numpy as np

_BASE_ENV = dict(os.environ)


def write_hdf5(h5path, arrays, micro, meta):
    import h5py
    n = len(arrays['actions14'])
    obs = arrays['phases']
    acts = arrays['action_claw_mode']
    hand_modes = 'hand_mode' in arrays
    with h5py.File(h5path,'w') as f:
        f.attrs.update(sim=True,compress=False,fps=24.,episode_index=meta['episode_index'],complete=False,
                       task='Pick up the carrot with the right gripper and place it inside the basket.')
        f.attrs['numeric_complete']=bool(meta['complete'])
        f.attrs['expert_strategy']=meta.get('expert_strategy','baseline')
        f.create_dataset('observations/qpos',data=arrays['state14'][:-1])
        f.create_dataset('action',data=arrays['actions14'])
        f.create_dataset('timestamp',data=arrays['sim_time'][:-1])
        f.create_dataset('frame_index',data=np.arange(n,dtype=np.int64))
        f.create_dataset('task_index',data=np.zeros(n,dtype=np.int64))
        f.create_dataset('episode_index',data=np.full(n,meta['episode_index'],dtype=np.int64))
        f.create_dataset('task_control_valid',data=arrays['teleop_control_valid'] if hand_modes else arrays['claw_mode'][:-1])
        for k in ['qpos','qvel','command','actuator_effort','projected_joint_force','positions','quaternions','sim_time','wall_time_ns']:
            f.create_dataset('raw/observations/'+k,data=arrays[k],compression='lzf')
        f.create_dataset('raw/actions/commanded_qpos',data=arrays['commanded_qpos'])
        f.create_dataset('raw/actions/claw_mode',data=arrays['action_claw_mode'])
        if hand_modes:
            f.create_dataset('raw/observations/hand_mode',data=arrays['hand_mode'])
            f.create_dataset('raw/actions/hand_mode',data=arrays['action_hand_mode'])
            f.create_dataset('raw/actions/hand_closure_command',data=arrays['hand_closure_command'])
            f.attrs['hand_mode_names']=json.dumps({1:'FREE',2:'HAND',3:'CLAW',5:'PINCH'})
            f.attrs['action14_is_lossy_hand_projection']=True
            if 'control_valid_by_side' in arrays:
                f.create_dataset('raw/actions/control_valid_by_side', data=arrays['control_valid_by_side'])
                f.attrs['control_valid_side_order'] = 'left,right'
        f.create_dataset('raw/observations/inside_tray',data=arrays['inside_tray'])
        for k in micro[0]:
            f.create_dataset('raw/physics_240hz/'+k,data=np.stack([r[k] for r in micro]),compression='lzf')
        f.create_dataset('raw/physics_240hz/timestamp',data=np.arange(1,n*10+1)/240.)
        f.create_dataset('phase',data=np.char.encode(arrays['phases'][:-1], 'utf-8'))
        f.create_dataset('terminal/state14',data=arrays['state14'][-1])


def write_capture(h5path, arrays, micro, meta, python=None):
    """Write atomically; failures retain inputs inside the unpublished episode."""
    h5path = Path(h5path)
    temporary = h5path.with_suffix('.hdf5.tmp')
    if python is None:
        write_hdf5(temporary, arrays, micro, meta)
    else:
        payload = h5path.parent/'.numeric_writer.npz'
        metadata = h5path.parent/'.numeric_writer.json'
        packed = dict(arrays)
        packed.update({'micro_'+k: np.stack([r[k] for r in micro]) for k in micro[0]})
        np.savez(payload, **packed)
        metadata.write_text(json.dumps(meta))
        subprocess.run([str(python), '-u', str(Path(__file__).resolve()), str(payload),
                        str(metadata), str(temporary)], env=_BASE_ENV, check=True)
        payload.unlink()
        metadata.unlink()
    temporary.replace(h5path)


def check_writer(python):
    subprocess.run([str(python), '-c', 'import h5py, numpy; print("NUMERIC_WRITER_READY", h5py.__version__)'],
                   env=_BASE_ENV, check=True)


if __name__ == '__main__':
    with np.load(sys.argv[1], allow_pickle=False) as packed:
        arrays = {k: packed[k] for k in packed.files if not k.startswith('micro_')}
        physics = {k[6:]: packed[k] for k in packed.files if k.startswith('micro_')}
    micro = [{k: value[i] for k, value in physics.items()} for i in range(len(next(iter(physics.values()))))]
    write_hdf5(Path(sys.argv[3]), arrays, micro, json.loads(Path(sys.argv[2]).read_text()))
