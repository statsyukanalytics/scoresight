"""Opt-in local OCR experiments. Keep unrestricted discovery on the original model."""

from collections import OrderedDict
from concurrent.futures import ThreadPoolExecutor
from copy import copy
from queue import Full, Queue
from threading import Event

from .field_layouts import CLOCK_CHARACTERS, PERIOD_CHARACTERS
from .ppocr_engine import class_groups, model_files, padded_width
from .runtime import create_session

ROLES = (CLOCK_CHARACTERS, PERIOD_CHARACTERS)


def compact_reader(reader, trt_cache=None):
    import numpy as np
    import onnx
    import onnxruntime as ort

    ids = {0}
    for role in ROLES:
        ids.update(class_groups(reader._characters, role).columns)
    ids = sorted(ids)
    model = onnx.load(model_files(reader.model_id)[0])
    graph = model.graph
    (output,) = graph.output
    if graph.node[-1].op_type != "Softmax" or graph.node[-1].output[0] != output.name:
        raise ValueError("Expected a probability output")
    # Gather AFTER normalization so excluded classes still affect confidence.
    graph.initializer.append(
        onnx.numpy_helper.from_array(np.array(ids, dtype=np.int64), "subset")
    )
    graph.node.append(
        onnx.helper.make_node("Gather", [output.name, "subset"], ["filtered"], axis=2)
    )
    output.name = "filtered"
    output.type.tensor_type.shape.dim[2].dim_value = len(ids)
    options = ort.SessionOptions()
    options.log_severity_level = 3
    compact = copy(reader)
    compact._groups = {}
    compact._characters = [reader._characters[i] for i in ids]
    compact._filtered = True
    if trt_cache:
        trt_cache.mkdir(parents=True, exist_ok=True)
        config = {
            "trt_fp16_enable": True,
            "trt_engine_cache_enable": True,
            "trt_engine_cache_path": str(trt_cache),
            "trt_builder_optimization_level": 1,
        }
        for key, batch in [("min", 1), ("opt", 16), ("max", 32)]:
            config[f"trt_profile_{key}_shapes"] = (
                f"{reader._input_name}:{batch}x3x48x320"
            )
        session = ort.InferenceSession(
            model.SerializeToString(),
            options,
            providers=[("TensorrtExecutionProvider", config), "CUDAExecutionProvider"],
        )
        if session.get_providers()[0] != "TensorrtExecutionProvider":
            raise RuntimeError("TensorRT unavailable")
        session.disable_fallback()
        compact._session = session
    else:
        compact._session = create_session(model.SerializeToString(), options)
    return compact


class RoleReader:
    def __init__(self, reader, *, gather=False, cache=False, trt_cache=None):
        self.original = reader
        self.reader = (
            compact_reader(reader, trt_cache) if gather or trt_cache else reader
        )
        self.fixed_width = bool(trt_cache)
        self.cache = OrderedDict() if cache else None

    def recognize(self, crops, whitelists=None):
        if not whitelists or any(role not in ROLES for role in whitelists):
            return self.original.recognize(crops, whitelists)
        if self.fixed_width and any(
            padded_width(*c.shape[:2], 48, 320) != 320 for c in crops
        ):
            return self.original.recognize(crops, whitelists)
        if self.cache is None:
            return self.reader.recognize(crops, whitelists)
        keys = [
            (c.shape, c.dtype.str, c.tobytes(), role)
            for c, role in zip(crops, whitelists, strict=True)
        ]
        missing = {key: i for i, key in enumerate(keys) if key not in self.cache}
        if missing:
            values = self.reader.recognize(
                [crops[i] for i in missing.values()],
                [whitelists[i] for i in missing.values()],
            )
            self.cache.update(zip(missing, values, strict=True))
        result = [self.cache[k] for k in keys]
        while len(self.cache) > 512:
            self.cache.popitem(last=False)
        return result


def frame_stream(proc, size, depth):
    """Overlap pipe reads with inference, preserving order and limiting host RAM."""
    if not depth:
        yield from iter(lambda: proc.stdout.read(size), b"")
        return
    queue = Queue(depth)
    stop = Event()

    def send(item):
        while not stop.is_set():
            try:
                queue.put(item, timeout=0.1)
                return
            except Full:
                continue

    def produce():
        try:
            while not stop.is_set():
                frame = proc.stdout.read(size)
                send(frame)
                if not frame:
                    return
        except Exception as exc:
            send(exc)

    with ThreadPoolExecutor(max_workers=1) as pool:
        pool.submit(produce)
        finished = False
        try:
            while True:
                frame = queue.get()
                if isinstance(frame, Exception):
                    raise frame
                if not frame:
                    finished = True
                    return
                yield frame
        finally:
            stop.set()
            if not finished and proc.poll() is None:
                proc.kill()


class ClockStudent:
    """Experimental broadcast-specific MM:SS reader. Never use its scores for discovery."""

    def __init__(self, fallback, path):
        import torch

        self.net = torch.jit.load(str(path), map_location="cuda").eval()
        self.fallback = fallback
        self.accepted = 0
        self.attempted = 0

    def recognize(self, crops, whitelists=None):
        import cv2
        import numpy as np
        import torch

        ids = [
            i
            for i, role in enumerate(whitelists or [])
            if role == CLOCK_CHARACTERS and crops[i].size
        ]
        if not ids:
            return self.fallback.recognize(crops, whitelists)
        images = np.stack(
            [
                cv2.resize(cv2.cvtColor(crops[i], cv2.COLOR_BGR2GRAY), (96, 32))
                for i in ids
            ]
        )
        with torch.inference_mode():
            logits = self.net(
                torch.as_tensor(images, device="cuda").float()[:, None] / 255
            )
            probs, digits = logits.softmax(-1).max(-1)
            confidence = probs.min(1).values.tolist()
        self.attempted += len(ids)
        results = [None] * len(crops)
        for i, score, (a, b, c, d) in zip(
            ids, confidence, digits.tolist(), strict=True
        ):
            if score >= 0.99 and c < 6 and 1 <= 10 * a + b < 20:
                self.accepted += 1
                results[i] = (f"{10 * a + b}:{c}{d}", score)
        missing = [i for i, value in enumerate(results) if value is None]
        if missing:
            rest = self.fallback.recognize(
                [crops[i] for i in missing], [whitelists[i] for i in missing]
            )
            for i, value in zip(missing, rest, strict=True):
                results[i] = value
        return results
