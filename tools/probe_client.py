#!/usr/bin/env python3
"""Reference ZMQ client for hailo418: send one image, print detections + latency.

Needs: opencv-python, numpy, pyzmq (any environment that can reach the endpoint).
Writes a copy of the image with the boxes drawn.
"""
import argparse
import json
import sys
import time

import cv2
import numpy as np
import zmq


def load_labels(path):
    labels = {}
    if not path:
        return labels
    try:
        with open(path, encoding="utf-8") as fh:
            lines = [ln.strip() for ln in fh if ln.strip()]
    except OSError:
        return labels
    for i, line in enumerate(lines):
        head, _, tail = line.partition(" ")
        if head.isdigit() and tail.strip():
            labels[int(head)] = tail.strip()
        else:
            labels[i] = line
    return labels


def letterbox(img, size):
    h, w = img.shape[:2]
    scale = min(size / w, size / h)
    nw, nh = max(1, round(w * scale)), max(1, round(h * scale))
    canvas = np.zeros((size, size, 3), np.uint8)
    top, left = (size - nh) // 2, (size - nw) // 2
    canvas[top:top + nh, left:left + nw] = cv2.resize(img, (nw, nh), interpolation=cv2.INTER_LINEAR)
    return canvas, scale, left, top


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--endpoint", default="tcp://127.0.0.1:5555")
    ap.add_argument("--image", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--model-name", default="camera.hef")
    ap.add_argument("--size", type=int, default=640)
    ap.add_argument("--labels", default="", help="optional label file (one per line or '<id> <name>')")
    ap.add_argument("--runs", type=int, default=30)
    ap.add_argument("--min-score", type=float, default=0.4)
    ap.add_argument("--timeout-ms", type=int, default=5000)
    args = ap.parse_args()

    bgr = cv2.imread(args.image)
    if bgr is None:
        print(f"cannot read image {args.image}")
        return 2
    tensor, scale, left, top = letterbox(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB), args.size)
    batch = np.ascontiguousarray(tensor[np.newaxis])

    ctx = zmq.Context()
    sock = ctx.socket(zmq.REQ)
    sock.linger = 0
    sock.setsockopt(zmq.RCVTIMEO, args.timeout_ms)
    sock.setsockopt(zmq.SNDTIMEO, args.timeout_ms)
    sock.connect(args.endpoint)

    def rpc(parts):
        sock.send_multipart(parts)
        return sock.recv_multipart()

    try:
        ack = json.loads(rpc([json.dumps({"model_request": True, "model_name": args.model_name}).encode()])[0])
        print("handshake:", ack)
        if not ack.get("model_loaded"):
            print(f"FAIL: sidecar did not accept model name {args.model_name!r}")
            return 3
        header = json.dumps({"shape": list(batch.shape), "dtype": "uint8"}).encode()
        payload = batch.tobytes()
        latencies, reply = [], None
        for _ in range(max(1, args.runs)):
            t0 = time.perf_counter()
            reply = rpc([header, payload])
            latencies.append((time.perf_counter() - t0) * 1000)
            if len(reply) != 1 or len(reply[0]) != 20 * 6 * 4:
                print("FAIL: sidecar returned:", reply[0][:300].decode(errors="replace"))
                return 5
    except zmq.Again:
        print(f"FAIL: no reply from {args.endpoint} within {args.timeout_ms} ms")
        return 4
    finally:
        sock.close()
        ctx.term()

    if len(reply) != 1 or len(reply[0]) != 20 * 6 * 4:
        print("FAIL: unexpected reply:", reply[0][:300])
        return 5
    det = np.frombuffer(reply[0], np.float32).reshape(20, 6)
    lat = sorted(latencies)
    p = lambda q: lat[max(0, int(q * len(lat) + 0.999) - 1)]  # noqa: E731
    print(f"round-trip over {len(lat)} runs: p50={p(0.5):.1f} ms p95={p(0.95):.1f} ms max={lat[-1]:.1f} ms")

    labels = load_labels(args.labels)
    h, w = bgr.shape[:2]
    found = 0
    for cid, score, y1, x1, y2, x2 in det:
        if score < args.min_score:
            continue
        found += 1
        px = lambda v, pad, lim: int(np.clip((v * args.size - pad) / scale, 0, lim - 1))  # noqa: E731
        bx1, by1, bx2, by2 = px(x1, left, w), px(y1, top, h), px(x2, left, w), px(y2, top, h)
        name = labels.get(int(cid), str(int(cid)))
        print(f"{name:>12s} {score:.2f}  box=({bx1},{by1})-({bx2},{by2})  image={w}x{h}")
        cv2.rectangle(bgr, (bx1, by1), (bx2, by2), (0, 255, 0), 2)
        cv2.putText(bgr, f"{name} {score:.2f}", (bx1, max(15, by1 - 5)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)
    cv2.imwrite(args.out, bgr)
    if not found:
        print(f"no detections >= {args.min_score}; use an image with a clearly visible object")
    return 0


if __name__ == "__main__":
    sys.exit(main())
