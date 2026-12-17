"""Bounded, shared host storage for decoder and vision checkpoint inputs."""
from __future__ import annotations

import threading
import weakref
from dataclasses import dataclass
import torch


def checkpoint_budget(total: int) -> int:
    """Leave most of a small budget for repeatedly streamed base weights."""
    return min(total // 4, 16 << 30)


@dataclass
class _Boundary:
    tensor: torch.Tensor
    device: torch.device
    ready: object = None
    restored: torch.Tensor | None = None
    done: object = None
    previous: weakref.ReferenceType | None = None


class ActivationDepot:
    """Only pin complete owned blocks. Page out overflow without evicting live inputs.

    The depot owns power-of-two pinned slabs. All H2D reads and D2H writes use
    ONE ordered copy stream. A recycled slice cannot overtake its previous read,
    even if its autograd owner was released before the GPU consumed the event.
    """
    def __init__(self, device, limit_bytes):
        self.device = torch.device(device)
        self.limit_bytes = int(limit_bytes)
        if self.limit_bytes < 0:
            raise ValueError("negative checkpoint budget")
        self.used_bytes = self.peak_bytes = self.pageable_bytes = 0
        self._lock = threading.Lock()
        self._copy = None
        self._closed = False
        self.reserved_bytes = 0
        self._slabs = []
        self._free = []
        self._allocation_failed = False

    def _release(self, index, offset, size):
        with self._lock:
            self.used_bytes -= size
            if self._closed:
                return
            holes = self._free[index]
            holes.append((offset, size))
            holes.sort()
            merged = []
            for start, length in holes:
                if merged and sum(merged[-1]) == start:
                    merged[-1] = (merged[-1][0], merged[-1][1] + length)
                else:
                    merged.append((start, length))
            self._free[index] = merged

    def _allocate(self, size):
        # A size change must not grow the host allocator cache indefinitely.
        # Split at 256 B, not the allocator's power-of-two boundary per tensor.
        size = (size + 255) & ~255
        with self._lock:
            fit = min(((length, i, j) for i, holes in enumerate(self._free)
                       for j, (_, length) in enumerate(holes) if length >= size), default=None)
            if fit is None:
                left = self.limit_bytes - self.reserved_bytes
                if left < size or self._allocation_failed:
                    return None
                # Size the slabs to hold several equal-width checkpoint rows.
                # At K~15k a boundary is 147 MiB; 256 MiB slabs would waste
                # 109 MiB each. 1 GiB holds six, leaving room for smaller rows.
                target = min(1 << 30, max(64 << 20, 4 * size))
                block = max(1 << (size-1).bit_length(),
                            min(1 << (target-1).bit_length(), 1 << (left.bit_length()-1)))
                if block > left:
                    return None
                try:
                    slab = torch.empty(block, dtype=torch.uint8, device="cpu", pin_memory=True)
                except (RuntimeError, MemoryError) as exc:
                    if isinstance(exc, RuntimeError) and not any(s in str(exc).lower() for s in
                            ("out of memory", "allocation", "pin memory", "not enough memory")):
                        raise
                    self._allocation_failed = True
                    return None
                i, j = len(self._slabs), 0
                self._slabs.append(slab)
                self._free.append([(0, block)])
                self.reserved_bytes += block
            else:
                _, i, j = fit
            offset, length = self._free[i].pop(j)
            if length > size:
                self._free[i].insert(j, (offset+size, length-size))
            self.used_bytes += size
            self.peak_bytes = max(self.peak_bytes, self.used_bytes)
            return i, offset, size

    def pack(self, x):
        if self._closed:
            raise RuntimeError("checkpoint depot closed")
        if not x.is_cuda or not x.numel():
            return _Boundary(x.detach().cpu(), x.device)
        size = x.numel() * x.element_size()
        allocation = self._allocate(size)
        if allocation:
            i, offset, _ = allocation
            host = self._slabs[i].narrow(0, offset, size).view(x.dtype).view(x.shape)
            boundary = _Boundary(host, x.device)
            weakref.finalize(boundary, self._release, *allocation)
            stream = self._stream(x.device)
            stream.wait_stream(torch.cuda.current_stream(x.device))
            with torch.cuda.stream(stream):
                host.copy_(x.detach(), non_blocking=True)
                x.record_stream(stream)
                boundary.ready = stream.record_event()
            return boundary
        self.pageable_bytes += size
        return _Boundary(x.detach().cpu(), x.device)

    def _stream(self, device):
        if self._copy is None:
            self._copy = torch.cuda.Stream(device=device)
        return self._copy

    def prefetch(self, boundary):
        if boundary.ready is None or boundary.restored is not None:
            return
        stream = self._stream(boundary.device)
        stream.wait_event(boundary.ready)
        with torch.cuda.stream(stream):
            boundary.restored = boundary.tensor.to(boundary.device, non_blocking=True)
            boundary.done = stream.record_event()

    def unpack(self, boundary):
        if boundary.ready is None:
            return boundary.tensor.to(boundary.device)
        self.prefetch(boundary)
        current = torch.cuda.current_stream(boundary.device)
        current.wait_event(boundary.done)
        value, boundary.restored = boundary.restored, None
        value.record_stream(current)
        return value

    def decoder_hooks(self):
        """One chain per decoder call; prefetch only one preceding checkpoint.

        Hooks outlive their context inside autograd. A weak link keeps a
        finished graph from retaining host slabs or another microbatch.
        """
        last = None

        def pack(x):
            nonlocal last
            boundary = self.pack(x)
            boundary.previous = last
            last = weakref.ref(boundary)
            return boundary

        def unpack(boundary):
            value = self.unpack(boundary)
            previous = boundary.previous() if boundary.previous is not None else None
            if previous is not None:
                self.prefetch(previous)
            return value

        return lambda: torch.autograd.graph.saved_tensors_hooks(pack, unpack)

    def close(self):
        if self._copy is not None:
            self._copy.synchronize()
        self._closed = True
        self._slabs.clear()
        self._free.clear()
        self.reserved_bytes = 0
