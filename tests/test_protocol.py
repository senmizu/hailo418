import json
import unittest

import numpy as np
import zmq

from backend import pack
from server import InferenceError, handle, message

SHAPE = (1, 2, 3, 3)
NBYTES = 18


def tensor_msg(shape=SHAPE, nbytes=NBYTES):
    return message({"shape": list(shape), "dtype": "uint8"}) + [bytes(nbytes)]


class Protocol(unittest.TestCase):
    def test_zmq_roundtrip(self):
        def fixture(frame):
            self.assertEqual(frame.shape, SHAPE)
            self.assertTrue(frame.flags.writeable)  # HailoRT rejects read-only input
            # object in the upper-right of the input
            return pack([[[0.1, 0.6, 0.4, 0.9, 0.95]]])

        with zmq.Context() as ctx, ctx.socket(zmq.REP) as rep, ctx.socket(zmq.REQ) as req:
            rep.bind("inproc://t")
            req.connect("inproc://t")

            def rpc(parts):
                req.send_multipart(parts)
                reply, _ = handle(rep.recv_multipart(), "camera.hef", SHAPE, fixture)
                rep.send_multipart(reply)
                return req.recv_multipart()

            for name, expected in (("camera.hef", True), ("other.hef", False)):
                ack = json.loads(rpc(message({"model_request": True, "model_name": name}))[0])
                self.assertEqual(ack, {"model_available": expected, "model_loaded": expected})

            blob = rpc(tensor_msg())
            self.assertEqual(len(blob), 1)
            self.assertEqual(len(blob[0]), 20 * 6 * 4)
            result = np.frombuffer(blob[0], np.float32).reshape(20, 6)
            np.testing.assert_allclose(result[0], [0, 0.95, 0.1, 0.6, 0.4, 0.9], rtol=1e-6)
            self.assertFalse(result[1:].any())

    def test_upload_rejected(self):
        reply, kind = handle(message({"model_data": "x"}), "camera.hef", SHAPE, None)
        self.assertEqual(kind, "upload")
        self.assertFalse(json.loads(reply[0])["model_loaded"])

    def test_bad_requests(self):
        cases = [
            [],
            [b"x" * 5000],
            message([1, 2]),
            tensor_msg(nbytes=0),
            tensor_msg(shape=(1, 3, 3, 2)),
            message({"shape": list(SHAPE), "dtype": "float32"}) + [bytes(NBYTES)],
        ]
        for parts in cases:
            with self.subTest(parts=parts[:1]), self.assertRaises(ValueError):
                handle(parts, "camera.hef", SHAPE, lambda f: pack([]))

    def test_inference_error_is_distinguished(self):
        def boom(_):
            raise RuntimeError("HAILO_TIMEOUT")

        with self.assertRaises(InferenceError):
            handle(tensor_msg(), "camera.hef", SHAPE, boom)


class Pack(unittest.TestCase):
    def test_top20_sorted(self):
        rows = [[0, 0, 1, 1, s / 100] for s in range(1, 31)]
        out = pack([rows])
        np.testing.assert_allclose(out[:, 1], np.arange(30, 10, -1) / 100, rtol=1e-6)

    def test_class_ids_follow_list_index(self):
        out = pack([[], [], [[0.1, 0.1, 0.2, 0.2, 0.5]]])
        self.assertEqual(out[0, 0], 2)

    def test_clip_and_skip(self):
        counters = {}
        out = pack([[
            [-0.1, 0.2, 1.2, 0.8, 0.9],         # clipped
            [0.5, 0.5, 0.4, 0.6, 0.8],          # ymax < ymin -> skipped
            [np.nan, 0.1, 0.2, 0.2, 0.7],       # non-finite -> skipped
            [0.1, 0.1, 0.2, 0.2, 0.0],          # padding -> ignored
        ]], counters)
        np.testing.assert_allclose(out[0], [0, 0.9, 0.0, 0.2, 1.0, 0.8], rtol=1e-6)
        self.assertFalse(out[1:].any())
        self.assertEqual(counters["skipped_boxes"], 2)

    def test_wrong_layout_raises(self):
        with self.assertRaises(ValueError):
            pack([[[0.1, 0.2, 0.3, 0.4]]])


if __name__ == "__main__":
    unittest.main()
