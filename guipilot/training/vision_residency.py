"""A whole native vision tower per phase, optionally streaming its LoRA too."""
from __future__ import annotations

from contextlib import contextmanager
import torch


class VisionResidency:
    def __init__(self, model, store, depot, *, device, dtype):
        self.model, self.store, self.depot = model, store, depot
        self.device, self.dtype = torch.device(device), dtype
        self.visual = model.qwen.model.visual
        self.names = tuple(name for name in store.names if name.startswith("qwen.model.visual."))
        expected = {"qwen.model.visual." + name for name, p in self.visual.named_parameters()
                    if not p.requires_grad}
        if not self.names or set(self.names) != expected:
            raise RuntimeError("Frozen vision storage must contain exactly the frozen tower")
        self.workspace = getattr(model, "phase_workspace", None)
        self.loaded = self.workspace is None
        self.loads = 0
        self.registration = None
        if self.loaded:
            self._evict()
        self.visual.phase_residency = self

    def register_within_budget(self, reserve):
        """Only lock complete BF16 tower buckets, and never displace a live boundary."""
        if self.device.type != "cuda" or self.registration is not None:
            return
        if self.depot.reserved_bytes:
            raise RuntimeError("Register vision before the first checkpoint")
        from .host_registration import FrozenHostRegistrationOwner, registration_size
        from .parameter_store import ParameterPinningPlan
        if self.depot.limit_bytes <= reserve:
            return
        payload, coverage = registration_size(self.store, self.names)
        if coverage > self.depot.limit_bytes - reserve:
            return
        plan = ParameterPinningPlan(self.names, payload, (), 0)
        self.registration = FrozenHostRegistrationOwner.from_store(self.store, plan=plan, device=self.device)
        if self.registration is not None:
            self.depot.limit_bytes -= self.registration.page_covered_bytes

    def _evict(self):
        self.store.evict_from_model(self.model, self.names)
        self.loaded = False

    @contextmanager
    def phase(self, *, backward=False):
        if self.loaded:
            raise RuntimeError("overlapping vision phases")
        if self.workspace is not None:
            with self.workspace.bind("vision", backward=backward):
                self.loads += 1
                self.loaded = True
                try:
                    yield
                finally:
                    self.loaded = False
            return
        try:
            # With zero budget use synchronous pageable H2D, not an unbudgeted
            # pinned staging copy. Registered weights use the direct path.
            self.store.load_to_model(self.model, self.names, device=self.device, dtype=self.dtype,
                                     non_blocking=self.registration is not None)
            self.loaded = True
            self.loads += 1
            yield
        finally:
            self._evict()

    def run(self, hidden, cu_seqlens, positions):
        # Frozen patch embedding produces no grad_fn. A scalar anchor ensures
        # backward runs even when only the adapters require gradients.
        anchor = hidden.new_zeros((), requires_grad=True)
        return _Tower.apply(hidden, anchor, self, cu_seqlens, positions)

    def close(self):
        if self.loaded:
            self._evict()
        self.visual.phase_residency = None
        if self.registration is not None:
            self.registration.close()
            self.registration = None


class _Tower(torch.autograd.Function):
    """First-order checkpoint with separate lifetime for base weights and inputs."""
    @staticmethod
    def forward(ctx, hidden, anchor, owner, cu_seqlens, positions):
        ctx.set_materialize_grads(False)
        ctx.owner = owner
        ctx.args = cu_seqlens, positions
        ctx.boundaries = []
        ctx.amp = torch.is_autocast_enabled(hidden.device.type)
        ctx.amp_dtype = torch.get_autocast_dtype(hidden.device.type)
        for block in owner.visual.blocks:
            ctx.boundaries.append(owner.depot.pack(hidden))
            hidden = block(hidden, *ctx.args)
        ctx.boundaries.append(owner.depot.pack(hidden))
        return hidden, owner.visual.merger(hidden)

    @staticmethod
    def backward(ctx, d_last, d_merged):
        owner = ctx.owner
        depot = owner.depot
        boundaries = ctx.boundaries
        with owner.phase(backward=True), torch.enable_grad(), torch.autocast(
            owner.device.type, enabled=ctx.amp, dtype=ctx.amp_dtype,
        ):
            grad = d_merged
            blocks = owner.visual.blocks
            for index in range(len(blocks), -1, -1):
                hidden = depot.unpack(boundaries.pop()).detach().requires_grad_()
                if boundaries:
                    depot.prefetch(boundaries[-1])
                if grad is not None:
                    output = (owner.visual.merger(hidden) if index == len(blocks)
                              else blocks[index](hidden, *ctx.args))
                    torch.autograd.backward(output, grad)
                    grad = hidden.grad
                    del output
                if index == len(blocks) and d_last is not None:
                    grad = d_last if grad is None else grad + d_last
                del hidden
        return grad, None, None, None, None
