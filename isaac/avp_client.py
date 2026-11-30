"""Local JSON IPC to the existing AVP environment, scoped to one child process."""
import json
import os
import socket
import subprocess
from pathlib import Path
from types import SimpleNamespace

# Capture before SimulationApp modifies library search paths for Python 3.11.
_LAUNCH_ENV = dict(os.environ)


class AVPClient:
    def __init__(self, ip, python, source):
        parent, child = socket.socketpair()
        parent.settimeout(45)
        try:
            self.process = subprocess.Popen([str(python), '-u', str(Path(__file__).with_name('avp_bridge.py')),
                                             '--ip', str(ip), '--avp-root', str(source), '--fd', str(child.fileno())],
                                            pass_fds=(child.fileno(),), env=_LAUNCH_ENV)
        except BaseException:
            parent.close()
            raise
        finally:
            child.close()
        self.sock = parent
        self.channel = parent.makefile('rwb')

    def call(self, op, **values):
        self.channel.write((json.dumps(dict(op=op, **values), allow_nan=False) + '\n').encode())
        self.channel.flush()
        line = self.channel.readline()
        if not line:
            raise RuntimeError('AVP bridge exited; see its terminal output')
        reply = json.loads(line)
        if not reply['ok']:
            raise RuntimeError('AVP bridge: ' + reply['error'])
        return reply['result']

    def get_latest(self):
        value = self.call('sample', hand_mode=getattr(self, 'hand_mode', 1))
        if value is None:
            return None
        for side in ('left', 'right'):
            if value[side] is not None:
                value[side] = SimpleNamespace(**value[side])
        return SimpleNamespace(**value)

    def wait_for_sim_channel(self, timeout=0):
        return self.call('ready', timeout=timeout)

    def send_poses(self, preview, positions, quaternions):
        poses = {preview.pose_names[i]: dict(xpos=positions[i].tolist(), xquat=quaternions[i].tolist())
                 for i in preview.body_ops}
        poses.update({name: dict(xpos=[0., 0., 0.], xquat=[1., 0., 0., 0.])
                      for name in preview.static_pose_names})
        return self.call('poses', poses=poses)

    def cleanup(self):
        try:
            if self.process.poll() is None:
                self.channel.write(b'{"op":"close"}\n')
                self.channel.flush()
        except (OSError, ValueError):
            pass
        finally:
            try:
                self.channel.close()
            except (OSError, ValueError):
                pass
            finally:
                self.sock.close()
            try:
                self.process.wait(timeout=5)
            except subprocess.TimeoutExpired:
                self.process.terminate()
                try:
                    self.process.wait(timeout=3)
                except subprocess.TimeoutExpired:
                    self.process.kill()
                    self.process.wait()
