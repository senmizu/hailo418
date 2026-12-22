from contextlib import contextmanager
import numpy as np


def pack(classes):
    # HEF: batch already removed; one array of [y1,x1,y2,x2,score] per class.
    rows = []
    for cid, boxes in enumerate(classes):
        a = np.asarray(boxes)
        if a.size == 0:
            continue
        if a.ndim != 2 or a.shape[1] != 5:
            raise ValueError(f'not class-wise Hailo NMS: {a.shape}')
        for y1,x1,y2,x2,s in a:
            if not np.isfinite([y1,x1,y2,x2,s]).all():
                raise ValueError('non-finite NMS output')
            if s <= 0:
                continue
            if not (0 <= s <= 1 and 0 <= y1 < y2 <= 1 and 0 <= x1 < x2 <= 1):
                raise ValueError('expected normalized YXYX and confidence')
            rows.append((cid,s,y1,x1,y2,x2))
    out = np.zeros((20,6), dtype=np.float32)
    best = sorted(rows,key=lambda row: row[1],reverse=True)[:20]
    if best:
        out[:len(best)] = best
    return out


@contextmanager
def load_hef(path):
    import hailo_platform as hp
    hef = hp.HEF(str(path))
    inp, = hef.get_input_vstream_infos()
    out, = hef.get_output_vstream_infos()
    shape = (1, *inp.shape)
    if len(shape) != 4 or shape[-1] != 3 or 'NMS' not in str(out.format.order).upper():
        raise ValueError('requires HWC RGB input and one NMS output; inspect HEF first')
    params = hp.VDevice.create_params()
    params.scheduling_algorithm = hp.HailoSchedulingAlgorithm.NONE
    with hp.VDevice(params) as device:
        cfg = hp.ConfigureParams.create_from_hef(hef, interface=hp.HailoStreamInterface.PCIe)
        group, = device.configure(hef, cfg)
        ip = hp.InputVStreamParams.make_from_network_group(group, quantized=True, format_type=hp.FormatType.UINT8)
        op = hp.OutputVStreamParams.make_from_network_group(group, quantized=False, format_type=hp.FormatType.FLOAT32)
        with hp.InferVStreams(group, ip, op, tf_nms_format=False) as pipe, group.activate(group.create_params()):
            def infer(frame):
                result = pipe.infer({inp.name: frame})[out.name]
                return pack(result[0])
            infer(np.zeros(shape, np.uint8))  # fail before declaring model_loaded
            yield shape, infer
