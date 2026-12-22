import argparse
import json
import tempfile
import threading
import unittest
from pathlib import Path

import numpy as np
import zmq

import health
from backend import pack
from server import serve


class Serve(unittest.TestCase):
    def test_tcp_loop_and_failure_exit(self):
        shape = (1, 4, 4, 3)
        calls = {"n": 0}

        def infer(frame):
            calls["n"] += 1
            if calls["n"] > 2:
                raise RuntimeError("HAILO_TIMEOUT")
            return pack([[[0.1, 0.1, 0.5, 0.5, 0.8]]])

        with tempfile.TemporaryDirectory() as d:
            status = health.Status(Path(d, "s.json"))
            stop = threading.Event()
            args = argparse.Namespace(hef=Path("camera.hef"), bind="tcp://127.0.0.1:56555",
                                      max_inference_failures=2)
            rc = {}
            t = threading.Thread(target=lambda: rc.setdefault("rc", serve(args, shape, infer, status, stop)))
            t.start()
            with zmq.Context() as ctx, ctx.socket(zmq.REQ) as req:
                req.setsockopt(zmq.RCVTIMEO, 5000)
                req.linger = 0
                req.connect(args.bind)
                hdr = json.dumps({"shape": list(shape), "dtype": "uint8"}).encode()
                payload = bytes(int(np.prod(shape)))
                for _ in range(2):
                    req.send_multipart([hdr, payload])
                    self.assertEqual(len(req.recv_multipart()[0]), 480)
                self.assertTrue(health.evaluate(status.snapshot())[0])
                for _ in range(2):
                    req.send_multipart([hdr, payload])
                    self.assertIn("HAILO_TIMEOUT", json.loads(req.recv_multipart()[0])["error"])
            t.join(5)
            stop.set()
            self.assertEqual(rc.get("rc"), 1)  # exits so Docker restarts it
            snap = status.snapshot()
            self.assertEqual((snap["requests_ok"], snap["inference_failures"]), (2, 2))


if __name__ == "__main__":
    unittest.main()
