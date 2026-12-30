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
    # Each pair is (flat token offset, CPU fragment). No second full CPU image.
    fragments: tuple = ()
    full_shape: tuple = ()
    zero_padding: bool = False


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
        self._registrations = []
        self.fixed_pinned_bytes = 0
        self.history = ()
        self.history_bytes = self.shared_bytes = 0
        self.padding_bytes = 0

    def fixed_host(self, size, *, reserve=0):
        from .host_registration import FrozenHostRegistrationOwner
        if self._closed or self.reserved_bytes:
            raise RuntimeError("register fixed host buffers before transient checkpoints")
        buffer = torch.empty(size, device="cpu", dtype=torch.uint8)
        owner = FrozenHostRegistrationOwner.from_buffer(
            buffer, device=self.device, budget=self.limit_bytes - reserve)
        if owner is not None:
            self._registrations.append(owner)
            self.fixed_pinned_bytes += owner.page_covered_bytes
            self.limit_bytes -= owner.page_covered_bytes
        return buffer

    def reserve_history(self, segments, tokens, hidden, dtype, *, reserve=0):
        """One address per (segment, token) for both the root and all deltas."""
        if self.history or min(segments, tokens, hidden) <= 0:
            raise ValueError("invalid history activation geometry")
        stride = tokens * hidden * dtype.itemsize
        self.history = tuple(self.fixed_host(stride, reserve=reserve).view(dtype).view(1, tokens, hidden)
                             for _ in range(segments))
        self.history_bytes = segments * stride

    def pack_history(self, idx, start, x):
        dst = self.history[idx].narrow(1, start, x.shape[1])
        if dst.shape != x.shape or dst.dtype != x.dtype:
            raise ValueError("history activation shape or dtype changed")
        return self._write(x, _Boundary(dst, x.device))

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
            return self._write(x, boundary)
        self.pageable_bytes += size
        return _Boundary(x.detach().cpu(), x.device)

    def _write(self, x, boundary):
        host = boundary.tensor
        if x.is_cuda and host.is_pinned():
            stream = self._stream(x.device)
            stream.wait_stream(torch.cuda.current_stream(x.device))
            with torch.cuda.stream(stream):
                host.copy_(x.detach(), non_blocking=True)
                x.record_stream(stream)
                boundary.ready = stream.record_event()
        else:
            host.copy_(x.detach())
        return boundary

    def _split(self, x, shared, row):
        b, t, h = x.shape
        n = shared.tensor.shape[1]
        if not 0 <= row < b or not 0 < n <= t or shared.tensor.shape != (1, n, h):
            raise ValueError("shared history must be a prefix of exactly one private row")
        if not x.is_contiguous():
            # No full-size contiguous copy just to flatten a strided minibatch.
            return self.pack(x)
        left = row * t
        flat = x.view(-1, h)
        parts = [(left, shared)]
        for start, stop in ((0, left), (left+n, b*t)):
            if stop > start:
                frag = flat[start:stop]
                parts.append((start, self.pack(frag if x.is_cuda else frag.clone())))
        self.shared_bytes += shared.tensor.nbytes
        return _Boundary(shared.tensor, x.device, ready=shared.ready,
                         fragments=tuple(parts), full_shape=tuple(x.shape))

    def _unpadded(self, x, shared, row, lengths):
        """Save actual rows only. Causal padding to the right is never read by
        a valid token. All writes/reads run on the depot's ordered copy stream."""
        b, t, h = x.shape
        if len(lengths) != b or not 0 <= row < b or any(n <= 0 or n > t for n in lengths):
            raise ValueError("invalid private checkpoint lengths")
        count = 0 if shared is None else shared.tensor.shape[1]
        if count > lengths[row]:
            raise ValueError("history delta extends into right padding")
        parts = []
        if shared is not None:
            parts.append((row*t, shared))
            self.shared_bytes += shared.tensor.nbytes
        for i, n in enumerate(lengths):
            start = count if i == row else 0
            if n > start:
                frag = x[i, start:n]
                parts.append((i*t+start, self.pack(frag if x.is_cuda else frag.clone())))
        self.padding_bytes += (b*t-sum(lengths))*h*x.element_size()
        ready = self._stream(x.device).record_event() if x.is_cuda else None
        return _Boundary(parts[0][1].tensor, x.device, ready=ready,
                         fragments=tuple(parts), full_shape=tuple(x.shape), zero_padding=True)

    @staticmethod
    def _restore_parts(boundary):
        x = torch.empty(boundary.full_shape, device=boundary.device, dtype=boundary.tensor.dtype)
        if boundary.zero_padding:
            x.zero_()
        flat = x.view(-1, x.shape[-1])
        for start, part in boundary.fragments:
            src = part.tensor.view(-1, flat.shape[-1])
            flat[start:start+len(src)].copy_(src, non_blocking=part.ready is not None)
        return x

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
            boundary.restored = (self._restore_parts(boundary) if boundary.fragments else
                                 boundary.tensor.to(boundary.device, non_blocking=True))
            boundary.done = stream.record_event()

    def unpack(self, boundary):
        if boundary.ready is None:
            if boundary.fragments:
                if boundary.device.type == "cuda":
                    # Mixed pageable and pinned fragments still need the copy stream's ordering.
                    boundary.ready = self._stream(boundary.device).record_event()
                else:
                    return self._restore_parts(boundary)
        if boundary.ready is None:
            return boundary.tensor.to(boundary.device)
        self.prefetch(boundary)
        current = torch.cuda.current_stream(boundary.device)
        current.wait_event(boundary.done)
        value, boundary.restored = boundary.restored, None
        value.record_stream(current)
        return value

    def decoder_hooks(self, lengths=None):
        """One chain per decoder call; prefetch only one preceding checkpoint.

        Hooks outlive their context inside autograd. A weak link keeps a
        finished graph from retaining host slabs or another microbatch.
        """
        last = None

        def pack(x, shared, row):
            nonlocal last
            if lengths is not None:
                boundary = self._unpadded(x, shared, row, lengths)
            else:
                boundary = self.pack(x) if shared is None else self._split(x, shared, row)
            boundary.previous = last
            last = weakref.ref(boundary)
            return boundary

        def unpack(boundary):
            value = self.unpack(boundary)
            previous = boundary.previous() if boundary.previous is not None else None
            if previous is not None:
                self.prefetch(previous)
            return value

        return lambda shared=None, row=0: torch.autograd.graph.saved_tensors_hooks(
            lambda x: pack(x, shared, row), unpack)

    def close(self):
        if self._copy is not None:
            self._copy.synchronize()
        self._closed = True
        self._slabs.clear()
        self._free.clear()
        for owner in reversed(self._registrations):
            owner.close()
        self._registrations.clear()
        self.history = ()
        self.reserved_bytes = 0
