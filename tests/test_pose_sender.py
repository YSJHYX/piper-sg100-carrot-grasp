import threading
import unittest
from isaac.pose_sender import LatestPoseSender


class PoseSenderTests(unittest.TestCase):
    def test_slow_network_keeps_latest_snapshot_and_reports_acknowledgement(self):
        entered=threading.Event();release=threading.Event();finished=threading.Event();sent=[]
        def send(poses):
            sent.append(poses)
            if len(sent)==1:
                entered.set();release.wait(1)
            else:
                finished.set()
            return len(poses)
        publisher=LatestPoseSender(send,hz=1000)
        try:
            publisher.submit({'body_00':{'xpos':[0,0,0]}})
            self.assertTrue(entered.wait(1))
            publisher.submit({'body_00':{'xpos':[1,0,0]}})
            last={'body_00':{'xpos':[2,0,0]}}
            publisher.submit(last);last['body_00']['xpos'][0]=99
            release.set();self.assertTrue(finished.wait(1))
            self.assertEqual([p['body_00']['xpos'][0] for p in sent],[0,2])
            self.assertEqual(publisher.status()['queued'],3)
        finally:
            release.set();publisher.close()
        self.assertEqual(publisher.status()['acknowledged'],2)
        self.assertEqual(publisher.status()['bodies_updated'],1)

    def test_receiver_body_count_mismatch_is_not_a_successful_frame(self):
        event=threading.Event()
        def send(poses):event.set();return 0
        publisher=LatestPoseSender(send,hz=1000)
        try:
            publisher.submit({'body_01':{}})
            self.assertTrue(event.wait(1))
        finally:publisher.close()
        self.assertEqual(publisher.status()['acknowledged'],0)
        self.assertIn('0/1',publisher.status()['error'])
