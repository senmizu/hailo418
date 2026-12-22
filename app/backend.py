"""HailoRT 4.18 backend: load one HEF on the PCIe device and run NMS inference."""
from contextlib import contextmanager
import logging

import numpy as np

log = logging.getLogger("hailo418.backend")

MAX_DETECTIONS = 20


def _count(counters, key):
    if counters is not None:
        counters[key] = counters.get(key, 0) + 1


def pack(classes, counters=None):
    """Convert Hailo class-wise NMS output into the float32[20, 6] reply.

    ``classes`` is indexed by class id; each item holds rows of
    ``[ymin, xmin, ymax, xmax, score]`` normalised to the model input.
    Returned rows are ``[class_id, score, ymin, xmin, ymax, xmax]``,
    sorted by score, zero-padded to 20 rows.
    """
    rows = []
    for cid, boxes in enumerate(classes):
        arr = np.asarray(boxes, dtype=np.float32)
        if arr.size == 0:
            continue
        if arr.ndim != 2 or arr.shape[1] != 5:
            raise ValueError(
                f"expected class-wise Hailo NMS rows [N,5]; class {cid} has shape {arr.shape}"
            )
        for y1, x1, y2, x2, score in arr:
            if not np.isfinite((y1, x1, y2, x2, score)).all():
                _count(counters, "skipped_boxes")
                continue
            if score <= 0:  # padding rows
                continue
            y1, x1, y2, x2 = (float(np.clip(v, 0.0, 1.0)) for v in (y1, x1, y2, x2))
            if y2 <= y1 or x2 <= x1:
                _count(counters, "skipped_boxes")
                continue
            rows.append((cid, min(float(score), 1.0), y1, x1, y2, x2))
    rows.sort(key=lambda r: r[1], reverse=True)
    out = np.zeros((MAX_DETECTIONS, 6), dtype=np.float32)
    best = rows[:MAX_DETECTIONS]
    if best:
        out[: len(best)] = best
    return out


@contextmanager
def load_hef(path, counters=None):
    """Configure the HEF once; yield (input_shape, infer)."""
    import hailo_platform as hp  # only available inside the image

    hef = hp.HEF(str(path))
    inputs = hef.get_input_vstream_infos()
    outputs = hef.get_output_vstream_infos()
    if len(inputs) != 1 or len(outputs) != 1:
        raise ValueError(
            f"expected 1 input and 1 output vstream, got {len(inputs)} and {len(outputs)}"
        )
    inp, out = inputs[0], outputs[0]
    shape = (1, *(int(v) for v in inp.shape))
    order = str(out.format.order).upper()
    if len(shape) != 4 or shape[-1] != 3:
        raise ValueError(f"expected NHWC RGB input, got {shape}")
    if "NMS" not in order:
        raise ValueError(
            f"expected an on-chip NMS output, got format order {order}; "
            "raw YOLO heads need a decoder in backend.py"
        )

    params = hp.VDevice.create_params()
    params.scheduling_algorithm = hp.HailoSchedulingAlgorithm.NONE
    with hp.VDevice(params) as device:
        cfg = hp.ConfigureParams.create_from_hef(hef=hef, interface=hp.HailoStreamInterface.PCIe)
        group = device.configure(hef, cfg)[0]
        in_params = hp.InputVStreamParams.make_from_network_group(
            group, format_type=hp.FormatType.UINT8
        )
        out_params = hp.OutputVStreamParams.make_from_network_group(
            group, format_type=hp.FormatType.FLOAT32
        )
        with hp.InferVStreams(group, in_params, out_params, tf_nms_format=False) as pipe:
            with group.activate(group.create_params()):

                def infer(frame):
                    result = pipe.infer({inp.name: frame})[out.name]
                    return pack(result[0], counters)

                infer(np.zeros(shape, dtype=np.uint8))  # fail before reporting ready
                log.info("HEF loaded: input=%s %s output=%s %s", inp.name, shape, out.name, order)
                yield shape, infer
