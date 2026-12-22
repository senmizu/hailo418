#!/usr/bin/env python3
"""Runtime status, Docker healthcheck and host-driver check for hailo418.

CLI (used by the Docker HEALTHCHECK and external monitoring):
  python health.py --check     exit 0 if healthy, 1 otherwise
  python health.py --print     dump the status JSON
  python health.py --summary   "requests_ok,inference_failures,healthy|unhealthy"
"""
import argparse
from collections import deque
import json
import logging
import math
import os
from pathlib import Path
import sys
import tempfile
import threading
import time

log = logging.getLogger("hailo418.health")

DEFAULT_STATUS_PATH = "/tmp/hailo418/status.json"
DEFAULT_DRIVER_PATH = "/sys/module/hailo_pci/version"

STALE_AFTER_S = 30          # heartbeat thread writes every 5 s
STUCK_AFTER_S = 10          # a single request should never take this long
MAX_CONSECUTIVE_FAILURES = 5


def percentile(values, p):
    if not values:
        return None
    ordered = sorted(values)
    idx = max(0, math.ceil(p * len(ordered)) - 1)
    return round(ordered[idx], 2)


def read_driver_version(path=None):
    path = path or os.environ.get("HAILO418_DRIVER_VERSION_PATH", DEFAULT_DRIVER_PATH)
    try:
        return Path(path).read_text(encoding="utf-8").strip() or None
    except OSError:
        return None


def check_driver(expected_prefix, actual):
    if not expected_prefix:
        return True, "driver check disabled"
    if actual is None:
        return True, "host driver version not readable; check skipped"
    if actual.startswith(expected_prefix):
        return True, f"host driver {actual} matches {expected_prefix}*"
    return False, (
        f"host Hailo driver is {actual}, this image needs {expected_prefix}*; "
        "rebuild the image for the new HailoRT version"
    )


class Status:
    def __init__(self, path=None):
        self.path = Path(path or os.environ.get("HAILO418_STATUS_PATH", DEFAULT_STATUS_PATH))
        self._lock = threading.Lock()
        self._lat = deque(maxlen=500)
        self.counters = {}
        now = time.time()
        self._d = {
            "state": "starting", "message": "", "started_at": now, "heartbeat_at": now,
            "requests_ok": 0, "handshakes": 0, "requests_rejected": 0,
            "inference_failures": 0, "consecutive_failures": 0,
            "consecutive_inference_failures": 0, "last_success_at": None,
            "last_error": None, "last_error_at": None, "in_flight_since": None,
        }

    # --- mutations -------------------------------------------------------
    def update(self, **kw):
        with self._lock:
            self._d.update(kw)
        self.write()

    def set_ready(self):
        self.update(state="ready", message="")

    def set_error(self, msg):
        self.update(state="error", message=msg, last_error=msg, last_error_at=time.time())

    def begin(self):
        with self._lock:
            self._d["in_flight_since"] = time.time()

    def done(self, kind, latency_ms):
        with self._lock:
            d = self._d
            d["in_flight_since"] = None
            if kind == "infer":
                d["requests_ok"] += 1
                d["last_success_at"] = time.time()
                d["consecutive_failures"] = 0
                d["consecutive_inference_failures"] = 0
                self._lat.append(latency_ms)
            elif kind == "handshake":
                d["handshakes"] += 1

    def _failed(self, msg, inference):
        with self._lock:
            d = self._d
            d["in_flight_since"] = None
            d["consecutive_failures"] += 1
            d["last_error"], d["last_error_at"] = msg, time.time()
            if inference:
                d["inference_failures"] += 1
                d["consecutive_inference_failures"] += 1
            else:
                d["requests_rejected"] += 1
            return d["consecutive_inference_failures"]

    def reject(self, msg):
        return self._failed(msg, inference=False)

    def inference_failed(self, msg):
        return self._failed(msg, inference=True)

    def heartbeat(self):
        with self._lock:
            self._d["heartbeat_at"] = time.time()
        self.write()

    # --- views -----------------------------------------------------------
    def snapshot(self):
        with self._lock:
            snap = dict(self._d)
            lat = list(self._lat)
            snap.update(self.counters)
        snap["latency_ms_p50"] = percentile(lat, 0.50)
        snap["latency_ms_p95"] = percentile(lat, 0.95)
        return snap

    def write(self):
        snap = self.snapshot()
        try:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            fd, tmp = tempfile.mkstemp(dir=self.path.parent, prefix=".status-")
            with os.fdopen(fd, "w", encoding="utf-8") as fh:
                json.dump(snap, fh)
            os.replace(tmp, self.path)
        except OSError as exc:
            log.warning("cannot write status file %s: %s", self.path, exc)


def evaluate(snap, now=None):
    """Return (healthy, reason) for a status snapshot."""
    if not snap:
        return False, "no status"
    now = now or time.time()
    if snap.get("state") != "ready":
        return False, f"state={snap.get('state')}: {snap.get('message', '')}".strip()
    if now - (snap.get("heartbeat_at") or 0) > STALE_AFTER_S:
        return False, "heartbeat stale"
    since = snap.get("in_flight_since")
    if since and now - since > STUCK_AFTER_S:
        return False, f"request stuck for {now - since:.0f}s"
    if (snap.get("consecutive_failures") or 0) >= MAX_CONSECUTIVE_FAILURES:
        return False, f"{snap['consecutive_failures']} consecutive failures: {snap.get('last_error')}"
    return True, "ok"


def start_heartbeat(status, stop, interval=5, summary_every=60):
    def run():
        last_summary = time.time()
        while not stop.wait(interval):
            status.heartbeat()
            if time.time() - last_summary >= summary_every:
                last_summary = time.time()
                s = status.snapshot()
                log.info(
                    "summary state=%s ok=%s failed=%s rejected=%s p50=%sms p95=%sms",
                    s["state"], s["requests_ok"], s["inference_failures"],
                    s["requests_rejected"], s["latency_ms_p50"], s["latency_ms_p95"],
                )

    t = threading.Thread(target=run, name="heartbeat", daemon=True)
    t.start()
    return t


def _load(path):
    try:
        return json.loads(Path(path).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument("--check", action="store_true")
    g.add_argument("--print", action="store_true")
    g.add_argument("--summary", action="store_true")
    ap.add_argument("--path", default=os.environ.get("HAILO418_STATUS_PATH", DEFAULT_STATUS_PATH))
    args = ap.parse_args(argv)
    snap = _load(args.path)
    ok, reason = evaluate(snap)
    if args.print:
        print(json.dumps(snap, indent=2))
        return 0
    if args.summary:
        snap = snap or {}
        print(f"{snap.get('requests_ok', 'NA')},{snap.get('inference_failures', 'NA')},"
              f"{'healthy' if ok else 'unhealthy'}")
        return 0
    print(reason)
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
