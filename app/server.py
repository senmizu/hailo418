#!/usr/bin/env python3
"""hailo418: ZMQ object-detection inference server on HailoRT 4.18.

Protocol (REQ/REP, multipart), compatible with Frigate's `zmq` detector:
  handshake  [JSON {"model_request": true, "model_name": "<hef file name>"}]
             -> [JSON {"model_available": bool, "model_loaded": bool}]
  inference  [JSON {"shape": [1,H,W,3], "dtype": "uint8"}, <raw RGB bytes>]
             -> [float32[20,6] bytes]  rows: class_id, score, ymin, xmin, ymax, xmax
                (normalised to the input; zero rows = no detection)
  errors     -> [JSON {"error": "..."}]
"""
import argparse
import hashlib
import json
import logging
import math
import os
from pathlib import Path
import signal
import sys
import threading
import time

import numpy as np
import zmq

import health
import notifier

log = logging.getLogger("hailo418")

MAX_HEADER_BYTES = 4096


class InferenceError(RuntimeError):
    """The request was valid but the Hailo inference itself failed."""


def message(obj):
    return [json.dumps(obj).encode()]


def handle(parts, model_name, shape, infer):
    """Process one multipart request; return (reply_parts, kind)."""
    if not parts or len(parts[0]) > MAX_HEADER_BYTES:
        raise ValueError("invalid header length")
    header = json.loads(parts[0])
    if not isinstance(header, dict):
        raise ValueError("header must be a JSON object")
    if header.get("model_request"):
        ok = header.get("model_name") == model_name
        if not ok:
            log.warning("handshake for model %r, loaded model is %r", header.get("model_name"), model_name)
        return message({"model_available": ok, "model_loaded": ok}), "handshake"
    if header.get("model_data"):
        return message({"model_saved": False, "model_loaded": False,
                        "error": "model upload is disabled"}), "upload"
    expected = list(shape)
    if len(parts) != 2 or header.get("dtype") != "uint8" or header.get("shape") != expected:
        raise ValueError(f"expected uint8 tensor {expected}; got header {header!r}")
    if len(parts[1]) != math.prod(shape):
        raise ValueError(f"expected {math.prod(shape)} bytes, got {len(parts[1])}")
    # HailoRT needs a writeable input buffer; ZMQ frames are read-only
    frame = np.frombuffer(bytearray(parts[1]), dtype=np.uint8).reshape(shape)
    try:
        result = infer(frame)
    except Exception as exc:  # noqa: BLE001 - surface any HailoRT error
        raise InferenceError(f"{type(exc).__name__}: {exc}") from exc
    return [result.tobytes(order="C")], "infer"


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def serve(args, shape, infer, status, stop):
    name = args.hef.name
    ctx = zmq.Context()
    sock = ctx.socket(zmq.REP)
    sock.linger = 0
    sock.setsockopt(zmq.MAXMSGSIZE, math.prod(shape) + MAX_HEADER_BYTES)
    sock.bind(args.bind)
    status.set_ready()
    log.info("ready: hef=%s input=%s bind=%s", name, shape, args.bind)
    try:
        while not stop.is_set():
            if not sock.poll(1000):
                continue
            parts = sock.recv_multipart()
            status.begin()
            t0 = time.perf_counter()
            try:
                reply, kind = handle(parts, name, shape, infer)
            except InferenceError as exc:
                n = status.inference_failed(str(exc))
                log.error("inference failed (%d in a row): %s", n, exc)
                reply = message({"error": str(exc)})
                if n >= args.max_inference_failures:
                    sock.send_multipart(reply)
                    log.critical("too many consecutive inference failures; exiting for restart")
                    return 1
            except Exception as exc:  # noqa: BLE001 - bad request, keep serving
                status.reject(str(exc))
                log.warning("request rejected: %s", exc)
                reply = message({"error": str(exc)})
            else:
                status.done(kind, (time.perf_counter() - t0) * 1000.0)
            sock.send_multipart(reply)
    finally:
        sock.close()
        ctx.term()
    return 0


def hold_error(status, stop, msg):
    """Stay alive in a visible error state instead of restart-looping."""
    log.error("%s -- not serving; fix the cause and restart the container", msg)
    status.set_error(msg)
    stop.wait()
    return 0


def parse_args(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--hef", type=Path, required=True)
    ap.add_argument("--bind", default="tcp://*:5555")
    ap.add_argument("--expected-driver",
                    default=os.environ.get("HAILO418_EXPECTED_DRIVER", "4.18."),
                    help="required prefix of the host hailo_pci version ('' disables)")
    ap.add_argument("--max-inference-failures", type=int, default=20,
                    help="exit (and let Docker restart) after this many in a row")
    return ap.parse_args(argv)


def main(argv=None):
    logging.basicConfig(level=os.environ.get("LOG_LEVEL", "INFO").upper(),
                        format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    args = parse_args(argv)
    stop = threading.Event()

    def _stop(signum, _frame):
        log.info("signal %s received, stopping", signum)
        stop.set()

    signal.signal(signal.SIGTERM, _stop)
    signal.signal(signal.SIGINT, _stop)

    status = health.Status()
    status.update(hef_name=args.hef.name, bind=args.bind)
    health.start_heartbeat(status, stop)
    notifier.start(status, stop)

    driver = health.read_driver_version()
    ok, msg = health.check_driver(args.expected_driver, driver)
    status.update(driver_version=driver)
    if not ok:
        return hold_error(status, stop, msg)
    log.info(msg)
    if not args.hef.is_file():
        return hold_error(status, stop, f"HEF not found: {args.hef}")
    status.update(hef_sha256=sha256(args.hef))

    from backend import load_hef

    try:
        with load_hef(args.hef, status.counters) as (shape, infer):
            status.update(input_shape=list(shape))
            return serve(args, shape, infer, status, stop)
    except Exception as exc:  # noqa: BLE001
        log.exception("failed to start Hailo inference")
        status.set_error(f"startup failed: {exc}")
        time.sleep(5)  # give health/MQTT a chance to report
        return 1


if __name__ == "__main__":
    sys.exit(main())
