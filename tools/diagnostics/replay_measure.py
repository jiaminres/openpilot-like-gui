"""Opt-in offline benchmark: monitor the whole window and capture exact pre-Adam gradients."""
from __future__ import annotations

from contextlib import contextmanager
from hashlib import sha256
import json
from threading import Event, Thread
from time import perf_counter


def _json(path, data):
    with path.open("x", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=2, allow_nan=False)


def _bytes(tensor):
    import torch
    return memoryview(tensor.detach().contiguous().view(-1).view(torch.uint8).numpy())


def _tuning_snapshot():
    """Record the effective FLA reduction choices after the timed region."""
    import sys
    if "triton.runtime.autotuner" not in sys.modules:
        return {}
    from triton.runtime.autotuner import Autotuner
    result = {}
    for name, module in tuple(sys.modules.items()):
        if not name.startswith("fla.") or module is None:
            continue
        for obj in tuple(vars(module).values()):
            # FLA wraps most autotuners in triton.heuristics.
            if type(obj).__module__ != "triton.runtime.autotuner":
                continue
            tuner = obj if isinstance(obj, Autotuner) else getattr(obj, "fn", None)
            if isinstance(tuner, Autotuner) and tuner.cache:
                key = f"{tuner.base_fn.__module__}.{tuner.base_fn.__name__}"
                result[key] = {repr(k): str(v) for k, v in tuner.cache.items()}
    return result


class WindowMonitor:
    def __init__(self):
        import psutil
        import pynvml
        self.ps = psutil
        self.process = psutil.Process()
        self.gpu = pynvml
        pynvml.nvmlInit()
        self.handle = pynvml.nvmlDeviceGetHandleByIndex(0)
        self.data = dict(samples=0)
        self.stop = Event()
        self.thread = Thread(target=self._loop, daemon=True)

    def _sample(self):
        gpu = self.gpu.nvmlDeviceGetMemoryInfo(self.handle)
        host = self.process.memory_info()
        data = self.data
        data["samples"] += 1
        for key, value in (("process_rss", host.rss), ("process_private", getattr(host, "private", 0)),
                           ("device_used", gpu.used), ("device_free", gpu.free),
                           ("physical_available", self.ps.virtual_memory().available)):
            data.setdefault(key+"_start", value)
            data[key+"_min"] = min(value, data.get(key+"_min", value))
            data[key+"_max"] = max(value, data.get(key+"_max", value))

    def _loop(self):
        try:
            while not self.stop.wait(.1):
                self._sample()
        except Exception as exc:
            self.data["sampling_error"] = str(exc)

    def __enter__(self):
        self._sample()
        self.thread.start()
        return self.data

    def __exit__(self, *args):
        self.stop.set()
        self.thread.join(timeout=5)
        self._sample()
        self.gpu.nvmlShutdown()


@contextmanager
def measure(output, optimizer_type, *, start, seed, input_key):
    """Record after native DMA completes, before the optimizer reuses that storage."""
    original = optimizer_type.copy_gradients_to_cpu_buffers
    report = dict(sample_start=start, seed=seed, input_key=input_key, captures=[])
    monitor = WindowMonitor()

    def copy(optimizer, params):
        grads = original(optimizer, params)
        begin = perf_counter()
        digest = sha256()
        index = {}
        target = output / f"gradients-{len(report['captures'])+1}.bin"
        with target.open("xb") as f:
            for name in sorted(params):
                digest.update(name.encode())
                digest.update(_bytes(optimizer.parameter_store.tensor(name)))
                if name not in grads:
                    continue
                g = grads[name]
                index[name] = dict(shape=list(g.shape), offset=f.tell(), dtype=str(g.dtype))
                f.write(_bytes(g))
        elapsed = perf_counter() - begin
        report["captures"].append(dict(filename=target.name, before_sha256=digest.hexdigest(),
                                       tensors=index, io_seconds=elapsed))
        return grads

    try:
        with monitor:
            optimizer_type.copy_gradients_to_cpu_buffers = copy
            yield
    finally:
        optimizer_type.copy_gradients_to_cpu_buffers = original
        report["memory"] = monitor.data
        report["fla_tuning"] = _tuning_snapshot()
        _json(output / "measurement.json", report)
