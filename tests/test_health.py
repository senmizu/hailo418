import tempfile
import time
import unittest
from pathlib import Path

import health


class Driver(unittest.TestCase):
    def test_versions(self):
        self.assertTrue(health.check_driver("4.18.", "4.18.0")[0])
        self.assertFalse(health.check_driver("4.18.", "4.21.0")[0])
        self.assertTrue(health.check_driver("4.18.", None)[0])
        self.assertTrue(health.check_driver("", "4.21.0")[0])

    def test_read(self):
        with tempfile.TemporaryDirectory() as d:
            p = Path(d, "version")
            p.write_text("4.18.0\n")
            self.assertEqual(health.read_driver_version(p), "4.18.0")
            self.assertIsNone(health.read_driver_version(Path(d, "missing")))


class Evaluate(unittest.TestCase):
    def make(self):
        d = tempfile.mkdtemp()
        return health.Status(Path(d, "status.json"))

    def test_lifecycle(self):
        st = self.make()
        self.assertFalse(health.evaluate(st.snapshot())[0])      # starting
        st.set_ready()
        self.assertTrue(health.evaluate(st.snapshot())[0])
        st.begin(); st.done("infer", 12.0)
        snap = st.snapshot()
        self.assertEqual(snap["requests_ok"], 1)
        self.assertEqual(snap["latency_ms_p95"], 12.0)
        for _ in range(health.MAX_CONSECUTIVE_FAILURES):
            st.reject("bad shape")
        self.assertFalse(health.evaluate(st.snapshot())[0])
        st.begin(); st.done("infer", 10.0)
        self.assertTrue(health.evaluate(st.snapshot())[0])

    def test_stuck_and_stale(self):
        st = self.make(); st.set_ready()
        snap = st.snapshot(); now = time.time()
        snap["in_flight_since"] = now - 60
        self.assertIn("stuck", health.evaluate(snap, now)[1])
        snap = st.snapshot(); snap["heartbeat_at"] = now - 120
        self.assertIn("stale", health.evaluate(snap, now)[1])

    def test_error_state_and_file(self):
        st = self.make()
        st.set_error("host Hailo driver is 4.21.0")
        self.assertFalse(health.evaluate(st.snapshot())[0])
        self.assertEqual(health.main(["--check", "--path", str(st.path)]), 1)
        st.set_ready()
        self.assertEqual(health.main(["--check", "--path", str(st.path)]), 0)

    def test_inference_failure_counter(self):
        st = self.make(); st.set_ready()
        self.assertEqual(st.inference_failed("x"), 1)
        self.assertEqual(st.inference_failed("x"), 2)
        st.done("infer", 1.0)
        self.assertEqual(st.snapshot()["consecutive_inference_failures"], 0)

    def test_percentile(self):
        self.assertEqual(health.percentile(list(range(1, 101)), 0.95), 95)
        self.assertIsNone(health.percentile([], 0.5))


if __name__ == "__main__":
    unittest.main()
