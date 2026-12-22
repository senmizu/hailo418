import argparse
import json
import logging
import math
from pathlib import Path
import numpy as np
import zmq
from backend import load_hef


def message(obj):
    return [json.dumps(obj).encode()]


def handle(parts, name, shape, infer):
    if not parts or len(parts[0]) > 4096:
        raise ValueError('invalid header length')
    h = json.loads(parts[0])
    if not isinstance(h, dict):
        raise ValueError('expected JSON object')
    if h.get('model_request'):
        ok = h.get('model_name') == name
        return message({'model_available': ok, 'model_loaded': ok})
    if h.get('model_data'):
        return message({'model_saved': False, 'model_loaded': False, 'error': 'uploads disabled'})
    if len(parts) != 2 or h.get('dtype') != 'uint8' or h.get('shape') != list(shape):
        raise ValueError(f'expected uint8 {shape}; received {h!r}')
    if len(parts[1]) != math.prod(shape):
        raise ValueError('incorrect frame size')
    result = infer(np.frombuffer(parts[1], dtype=np.uint8).reshape(shape))
    return [result.tobytes(order='C')]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--hef', type=Path, required=True)
    ap.add_argument('--bind', default='tcp://127.0.0.1:5555')
    args = ap.parse_args()
    logging.basicConfig(level=logging.INFO)
    with load_hef(args.hef) as (shape, infer), zmq.Context() as ctx, ctx.socket(zmq.REP) as sock:
        sock.linger = 0
        sock.setsockopt(zmq.MAXMSGSIZE, max(4096, math.prod(shape)))
        sock.bind(args.bind)
        logging.info('ready: %s %s %s', args.hef.name, shape, args.bind)
        while True:
            parts = sock.recv_multipart()
            try:
                reply = handle(parts, args.hef.name, shape, infer)
            except Exception as exc:
                logging.exception('request failed')
                reply = message({'error':str(exc)})  # not a valid detections array
            sock.send_multipart(reply)

if __name__ == '__main__':
    main()
