"""Bounded latest-frame publisher: networking never blocks the PhysX loop."""
import copy
import threading
import time


class LatestPoseSender:
    def __init__(self, send, hz=24):
        self.send = send
        self.period = 1 / hz
        self.condition = threading.Condition()
        self.pending = None
        self.closed = False
        self.stats = dict(queued=0, acknowledged=0, bodies_updated=0,
                          last_ack_monotonic=0., error=None)
        self.thread = threading.Thread(target=self._run, daemon=True)
        self.thread.start()

    def submit(self, poses):
        with self.condition:
            self.pending = copy.deepcopy(poses)
            self.stats['queued'] += 1
            self.condition.notify()

    def status(self):
        with self.condition:
            return dict(self.stats)

    def _run(self):
        while True:
            with self.condition:
                self.condition.wait_for(lambda: self.closed or self.pending is not None)
                if self.closed:
                    return
                poses, self.pending = self.pending, None
            start = time.monotonic()
            try:
                count = self.send(poses)
                if count != len(poses):
                    raise RuntimeError(f'Headset accepted {count}/{len(poses)} body poses')
                with self.condition:
                    self.stats.update(acknowledged=self.stats['acknowledged']+1,
                                      bodies_updated=count, last_ack_monotonic=time.monotonic(), error=None)
            except Exception as error:
                with self.condition:
                    self.stats['error'] = str(error)
            with self.condition:
                if self.closed:
                    return
                self.condition.wait(timeout=max(0, self.period-(time.monotonic()-start)))

    def close(self):
        with self.condition:
            self.closed = True
            self.condition.notify_all()
        self.thread.join(timeout=2)
