"""AVP Biyi transport in the existing AVP Python; no Isaac imports or installs.

Only tracking and measured preview poses cross the local socket. This module never
imports the AVP real-robot drivers. USDZ is built by the Isaac process beforehand.
"""
import argparse
import json
import socket
import sys
import time
import threading
from pathlib import Path
if __package__:
    from .pose_sender import LatestPoseSender
else:
    from pose_sender import LatestPoseSender


def encode_tracking(sample):
    if sample is None:
        return None
    result = dict(frame_sequence=sample.frame_sequence,
                  received_monotonic_ns=sample.received_monotonic_ns)
    for side in ('left', 'right'):
        hand = getattr(sample, side, None)
        result[side + '_hand_valid'] = bool(getattr(sample, side + '_hand_valid', False))
        result[side] = None if hand is None else dict(wrist=hand.wrist.tolist(),
                                                     pinch_distance=float(hand.pinch_distance))
    return result


class HandMapping:
    """Biyi's pure feature/calibration chain runs in the existing AVP Python."""
    def __init__(self, source, limits, calibration=None):
        sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
        from isaac.gripper import BIYI_MODES, BiyiHandMapper
        self.limits = limits
        self.mappers = {side: BiyiHandMapper(source, calibration) for side in limits}
        self.cache = {}
        first = next(iter(self.mappers.values()))
        self.configuration = dict(metadata=first.metadata,
            calibration_path=str(first.calibration_path), semantics_path=str(first.semantics_path),
            neutral={str(mode):{side:mapper.neutral(mode, limits[side])
                     for side,mapper in self.mappers.items()} for mode in BIYI_MODES})

    def encode(self, sample, mode):
        if mode not in (1,2,3,5):
            raise ValueError('Hand mode must be 1, 2, 3 or 5')
        output = encode_tracking(sample)
        if output is None:
            return None
        for side, mapper in self.mappers.items():
            if not output[side+'_hand_valid'] or output[side] is None:
                continue
            key = (sample.frame_sequence, mode)
            try:
                cached = self.cache.get(side)
                if cached is None or cached[0] != key:
                    if cached is not None and cached[0][1] != mode:
                        mapper.reset()
                    joints, closure = mapper.update(getattr(sample, side), mode, self.limits[side])
                    cached = (key, dict(model_joints=joints, closure=closure, hand_mode=mode))
                    self.cache[side] = cached
                output[side].update(cached[1])
            except ValueError as error:
                output[side+'_hand_valid'] = False
                output[side]['mapping_error'] = str(error)
        return output


def remote_streamer_class(base):
    class RemoteIsaacStreamer(base):
        def configure_remote(self, package, placement, hz, pose_transport='grpc'):
            import numpy as np
            from scipy.spatial.transform import Rotation
            yaw = Rotation.from_euler('z', placement[3], degrees=True)
            xyzw = yaw.as_quat()
            attach = [*placement[:3], float(xyzw[3]), *xyzw[:3].tolist()]
            self._attach_to_mat = np.eye(4)
            self._attach_to_mat[:3, :3] = yaw.as_matrix()
            self._attach_to_mat[:3, 3] = placement[:3]
            self._isaac_stage = True  # measured poses arrive over IPC; no USD in AVP Python
            self.remote_poses = {}
            self.pose_transport = pose_transport
            self.pose_sender = None
            self.pose_channel = None
            self.scene_sent = False
            self._sim_config = dict(type='isaac', attach_to=attach, grpc_port=50051,
                                    streaming_hz=hz, usdz_path=self._validate_prebuilt_usdz(package),
                                    force_reload=True, wait_for_usdz_transfer=False)
            self.set_origin('sim')

        def start_remote(self):
            if self.pose_transport == 'webrtc':
                self.start_webrtc()
                return
            import grpc
            from avp_stream.mujoco_msg import mujoco_ar_pb2 as pb, mujoco_ar_pb2_grpc as rpc
            self._load_and_send_isaac_scene(self._sim_config['attach_to'], 50051)
            self.pose_channel = grpc.insecure_channel(f'{self.ip}:50051')
            stub = rpc.MuJoCoARServiceStub(self.pose_channel)

            def send(poses):
                request = pb.PoseUpdateRequest(timestamp=time.time())
                for name, values in poses.items():
                    body = request.body_poses.add(body_name=name)
                    body.position.x, body.position.y, body.position.z = values['xpos']
                    w, x, y, z = values['xquat']
                    body.rotation.w, body.rotation.x, body.rotation.y, body.rotation.z = w, x, y, z
                reply = stub.UpdatePoses(request, timeout=.75)
                if not reply.success:
                    raise RuntimeError(reply.message)
                if not getattr(self, '_first_pose_ack', False):
                    print(f'AVP_POSES_ACK bodies={reply.bodies_updated}', flush=True)
                    self._first_pose_ack = True
                return reply.bodies_updated

            self.pose_sender = LatestPoseSender(send, self._sim_config['streaming_hz'])

        def push_poses(self, poses):
            if self.pose_transport == 'grpc':
                if self.pose_sender is not None:
                    self.pose_sender.submit(poses)
            else:
                self.remote_poses = poses
                self.update_sim()

        def preview_ready(self):
            if self.pose_transport == 'grpc':
                return self.scene_sent and self.pose_sender is not None
            channel = self._webrtc_sim_channel
            return bool(self._webrtc_sim_ready and channel is not None and channel.readyState == 'open')

        def preview_status(self):
            status = self.pose_sender.status() if self.pose_sender else {}
            return dict(transport=self.pose_transport, ready=self.preview_ready(), **status)

        def cleanup(self):
            if getattr(self, 'pose_sender', None) is not None:
                self.pose_sender.close()
            if getattr(self, 'pose_channel', None) is not None:
                self.pose_channel.close()
            super().cleanup()

        def _get_isaac_poses(self):
            return self.remote_poses

        def _load_and_send_isaac_scene(self, attach_to, grpc_port):
            sent = self._send_usdz_data(self._sim_config['usdz_path'], attach_to, grpc_port)
            if not sent:
                raise RuntimeError('Vision Pro rejected the preview USDZ transfer')
            print('AVP_SCENE_SENT ' + self._sim_config['usdz_path'], flush=True)
            self.scene_sent = True
            return True
    return RemoteIsaacStreamer


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--fd', type=int)
    parser.add_argument('--ip', required=True)
    parser.add_argument('--avp-root', type=Path, required=True)
    parser.add_argument('--check', action='store_true')
    args = parser.parse_args()
    sys.path.insert(0, str(args.avp_root))
    from avp_stream import VisionProStreamer
    streamer = None
    stop = threading.Event()
    state = dict(streamer=None, error=None)
    hand_mapping = None

    def connect(request):
        while not stop.is_set():
            candidate = None
            try:
                for port in (12345, 50051):
                    with socket.create_connection((args.ip, port), timeout=1):
                        pass
                candidate = remote_streamer_class(VisionProStreamer)(
                    ip=args.ip, ht_backend='grpc', record=False, connection_timeout=12)
                candidate.configure_remote(request['package'], request['placement'], request['hz'],
                                           request.get('pose_transport', 'grpc'))
                candidate.start_remote()
                if stop.is_set():
                    candidate.cleanup()
                    return
                state.update(streamer=candidate, error=None)
                print('AVP_BRIDGE_CONNECTED ' + args.ip + ' poses=' + candidate.pose_transport, flush=True)
                while not stop.wait(.5):
                    sample = candidate.get_latest()
                    received = getattr(sample, 'received_monotonic_ns', None)
                    if received is None or time.monotonic_ns()-received > 5_000_000_000:
                        state['streamer'] = None
                        print('AVP_RECONNECT: tracking transport stopped', flush=True)
                        candidate.cleanup()
                        candidate = None
                        break
                if stop.is_set():
                    return
            except Exception as error:
                state['streamer'] = None
                changed = state['error'] != str(error)
                state['error'] = str(error)
                if changed:
                    print('AVP_WAITING: ' + str(error) + '; keep Tracking Streamer open and press START', flush=True)
                if candidate is not None:
                    candidate.cleanup()
                stop.wait(3)
    try:
        if args.check:
            streamer = remote_streamer_class(VisionProStreamer)(
                ip=args.ip, ht_backend='grpc', record=False, connection_timeout=12)
            deadline = time.monotonic() + 12
            while time.monotonic() < deadline:
                sample = encode_tracking(streamer.get_latest())
                if sample and (sample['left_hand_valid'] or sample['right_hand_valid']):
                    print('AVP_TRACKING_OK ' + json.dumps(sample), flush=True)
                    return
                time.sleep(.1)
            raise RuntimeError('No valid hand tracking in 12 seconds; open Tracking Streamer and press START')
        with socket.socket(fileno=args.fd) as sock, sock.makefile('rwb') as channel:
            worker = None
            for line in channel:
                try:
                    request = json.loads(line)
                    op = request['op']
                    streamer = state['streamer']
                    if op == 'hand_config':
                        hand_mapping = HandMapping(args.avp_root, request['limits'], request.get('calibration'))
                        result = hand_mapping.configuration
                    elif op == 'configure':
                        if worker is not None:
                            raise RuntimeError('Bridge is already configured')
                        worker = threading.Thread(target=connect, args=(request,), daemon=True)
                        worker.start()
                        result = True
                    elif op == 'sample':
                        sample = None if streamer is None else streamer.get_latest()
                        result = (encode_tracking(sample) if hand_mapping is None else
                                  hand_mapping.encode(sample, request.get('hand_mode', 1)))
                    elif op == 'ready':
                        result = False if streamer is None else streamer.preview_ready()
                    elif op == 'status':
                        result = dict(connected=streamer is not None, error=state['error'],
                                      preview=None if streamer is None else streamer.preview_status())
                    elif op == 'poses':
                        if streamer is not None:
                            streamer.push_poses(request['poses'])
                        result = streamer is not None
                    elif op == 'close':
                        break
                    else:
                        raise ValueError('Unknown bridge command: ' + str(op))
                    reply = dict(ok=True, result=result)
                except Exception as error:
                    reply = dict(ok=False, error=repr(error))
                channel.write((json.dumps(reply, allow_nan=False) + '\n').encode())
                channel.flush()
    finally:
        stop.set()
        streamer = state['streamer'] or streamer
        if streamer is not None:
            streamer.cleanup()


if __name__ == '__main__':
    main()
