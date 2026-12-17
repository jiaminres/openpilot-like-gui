"""First-order resident parameter gradients in real-sized contiguous storage.

Each dtype has one allocation; each parameter has an independent ``set_`` root
and version counter. Persistent mode binds zeroed slots at startup and tracks
actual backward participation separately: its optimizer must use has_gradient,
not ``grad is not None``, to preserve unused-parameter AdamW/decay semantics.
The default library mode retains ordinary lazy ``grad is None`` semantics.

The owner must stop backward and all gradient consumers before calling close.
In particular, close the resident optimizer/drain its DMA first. CUDA close
also synchronizes the device before releasing storage, including other streams.
This arena is independent of layer KV/cache-state value and gradient arenas.
"""

from __future__ import annotations

from dataclasses import dataclass
import weakref

import torch
from torch import nn


_ALIGNMENT_BYTES = 256
# A failed CUDA synchronize does not establish that queued reads have finished.
# Retain ownership even if construction/caller unwinds; a later close can retry.
_QUARANTINED_ARENAS: dict[int, ResidentGradientArena] = {}


@dataclass(frozen=True, slots=True)
class _GradientSlot:
    parameter: weakref.ReferenceType[nn.Parameter]
    shape: torch.Size
    stride: tuple[int, ...]
    dtype: torch.dtype
    root: torch.Tensor


class ResidentGradientArena:
    """Own stable gradient slots, without changing parameters or state_dict keys.

    Only dense, contiguous, nonempty floating leaf parameters are supported.
    Create before the first backward, and do not use higher-order gradients or
    concurrently mutate/close the arena. The CPU implementation is also useful
    for exact optimizer oracles and never invokes CUDA APIs.
    """

    @classmethod
    def from_model(
        cls, model: nn.Module, *, device: torch.device, persistent: bool = False
    ) -> ResidentGradientArena | None:
        """Collect unique trainable parameters on exactly the requested device.

        Frozen and off-device parameters are intentionally left alone. ``None``
        means no eligible parameters. An index-less CUDA device resolves to the
        current device; specifying an index avoids that CUDA API call.
        """
        device = torch.device(device)
        if device.type not in {"cpu", "cuda"}:
            raise ValueError("resident gradient arena supports CPU and CUDA only")
        if device.type == "cuda" and device.index is None:
            device = torch.device("cuda", torch.cuda.current_device())
        # CPU tensors report 'cpu' even if the caller spelled it 'cpu:0'.
        if device.type == "cpu":
            device = torch.device("cpu")
        selected: list[tuple[str, nn.Parameter]] = []
        seen: set[int] = set()
        for name, parameter in model.named_parameters():
            if id(parameter) in seen:
                continue
            seen.add(id(parameter))
            if parameter.requires_grad and parameter.device == device:
                selected.append((name, parameter))
        if not selected:
            return None
        return cls(selected, device=device, persistent=persistent)

    def __init__(
        self, parameters: list[tuple[str, nn.Parameter]], *, device: torch.device,
        persistent: bool = False,
    ) -> None:
        self._device = device
        self._slots: dict[str, _GradientSlot] = {}
        self._buffers: dict[torch.dtype, torch.Tensor] = {}
        self._handles: list[torch.utils.hooks.RemovableHandle] = []
        self._closed = False
        self._persistent = persistent
        self._names_by_parameter_id: dict[int, str] = {}
        self._touched: set[str] = set()
        self._logical_bytes = 0
        self._allocated_bytes = 0
        self._parameter_count = len(parameters)
        self._storage_count = 0
        capacities: dict[torch.dtype, int] = {}
        layouts: list[tuple[str, nn.Parameter, int]] = []
        seen: set[int] = set()
        names: set[str] = set()
        for name, parameter in parameters:
            if name in names or id(parameter) in seen:
                raise ValueError("gradient arena parameters must have unique names and identities")
            names.add(name)
            seen.add(id(parameter))
            if (
                parameter.device != device
                or not parameter.requires_grad
                or not parameter.is_leaf
                or parameter.layout != torch.strided
                or not parameter.is_contiguous()
                or not parameter.is_floating_point()
                or parameter.numel() == 0
            ):
                raise ValueError(
                    f"gradient arena parameter {name!r} must be a nonempty floating "
                    "dense contiguous trainable leaf on the requested device"
                )
            if parameter.grad is not None:
                raise ValueError(f"gradient arena parameter {name!r} already has a gradient")
            width = parameter.element_size()
            if _ALIGNMENT_BYTES % width:
                raise ValueError(f"gradient arena parameter {name!r} has unsupported element size")
            offset = _align(capacities.get(parameter.dtype, 0))
            size = parameter.numel() * width
            capacities[parameter.dtype] = offset + size
            layouts.append((name, parameter, offset // width))
            self._logical_bytes += size
        self._storage_count = len(capacities)
        try:
            shifts: dict[torch.dtype, int] = {}
            for dtype, capacity in capacities.items():
                width = torch.empty((), dtype=dtype, device="meta").element_size()
                # At most 255 bytes to align the allocation's first slot, plus
                # at most 255 bytes between parameters; no arbitrary capacity.
                buffer = torch.empty(
                    capacity // width + _ALIGNMENT_BYTES // width - 1,
                    dtype=dtype,
                    device=device,
                )
                self._buffers[dtype] = buffer
                shifts[dtype] = ((-buffer.data_ptr()) % _ALIGNMENT_BYTES) // width
                self._allocated_bytes += buffer.numel() * width
            for name, parameter, offset in layouts:
                buffer = self._buffers[parameter.dtype]
                # A slice/view would share a version counter with its siblings.
                # Independent roots also support optimizer grad.detach_().
                root = torch.empty(0, dtype=parameter.dtype, device=device).set_(
                    buffer.untyped_storage(),
                    shifts[parameter.dtype] + offset,
                    parameter.shape,
                    parameter.stride(),
                )
                self._slots[name] = _GradientSlot(
                    weakref.ref(parameter), parameter.shape, parameter.stride(),
                    parameter.dtype, root,
                )
                self._names_by_parameter_id[id(parameter)] = name
            owner = weakref.ref(self)
            for name, parameter, _offset in layouts:
                # Parameter owns the callback, which owns neither parameter nor
                # arena. No backward graph or strong-reference cycle is kept.
                def callback(param, key=name, arena_ref=owner):
                    arena = arena_ref()
                    if arena is not None:
                        arena._accept(key, param)

                self._handles.append(parameter.register_post_accumulate_grad_hook(callback))
                if persistent:
                    # Runs before AccumulateGrad. A sparse incoming gradient
                    # must be rejected here, before adding it to a dense slot
                    # would hide its sparse origin. No incoming tensor is kept.
                    def prepare(gradient, key=name, arena_ref=owner):
                        arena = arena_ref()
                        if arena is not None:
                            arena._prepare_accumulation(key, gradient)
                        return gradient

                    self._handles.append(parameter.register_hook(prepare))
            if persistent:
                self._reset_slots()
        except BaseException as error:
            # Locals in a retained constructor traceback must not pin storage
            # after successful rollback, or keep trainable parameters alive.
            buffer = root = parameter = None
            layouts.clear()
            parameters = []
            try:
                self.close()
            except Exception as cleanup:
                error.add_note(f"gradient arena rollback failed: {type(cleanup).__name__}")
            raise

    @property
    def logical_bytes(self) -> int:
        return self._logical_bytes

    @property
    def allocated_bytes(self) -> int:
        """Requested tensor storage bytes, including minimal alignment padding."""
        return self._allocated_bytes

    @property
    def parameter_count(self) -> int:
        return self._parameter_count

    @property
    def storage_count(self) -> int:
        return self._storage_count

    @property
    def closed(self) -> bool:
        """Whether gradient acceptance is disabled (cleanup may need retry)."""
        return self._closed

    @property
    def persistent(self) -> bool:
        return self._persistent

    @property
    def touched_parameter_count(self) -> int:
        return sum(
            self.has_gradient(parameter)
            for slot in self._slots.values()
            if (parameter := slot.parameter()) is not None
        )

    def owns_parameter(self, parameter: nn.Parameter) -> bool:
        name = self._names_by_parameter_id.get(id(parameter))
        return name is not None and self._slots[name].parameter() is parameter

    def has_gradient(self, parameter: nn.Parameter) -> bool:
        """Whether this parameter received a real gradient in this G window.

        A numerically zero gradient counts; a prebound zero slot alone does not.
        Parameters outside this arena retain ordinary native presence semantics.
        """
        if self._closed:
            raise RuntimeError("resident gradient arena is closed")
        name = self._names_by_parameter_id.get(id(parameter))
        if name is None or self._slots[name].parameter() is not parameter or not self._persistent:
            return parameter.grad is not None
        if name not in self._touched or parameter.grad is None:
            return False
        if not self._owns(self._slots[name], parameter.grad):
            raise RuntimeError("persistent gradient arena binding was replaced outside window reset")
        return True

    def begin_window(self) -> None:
        """Drain prior CUDA readers, then zero/rebind fixed slots and reset use.

        Call exactly at an accumulation-window boundary, never between its
        microbatches or nested history VJPs. The owner must stop new old-window
        consumers before calling; synchronization covers already queued reads.
        """
        if self._closed:
            raise RuntimeError("resident gradient arena is closed")
        if not self._persistent:
            raise RuntimeError("begin_window requires a persistent gradient arena")
        if self._device.type == "cuda":
            try:
                torch.cuda.synchronize(self._device)
            except BaseException:
                self.quarantine()
                raise
        self._reset_slots()

    def _validate_parameter(self, slot: _GradientSlot, parameter: nn.Parameter) -> None:
        if (
            slot.parameter() is not parameter
            or parameter.device != self._device
            or parameter.dtype != slot.dtype
            or parameter.shape != slot.shape
            or parameter.stride() != slot.stride
            or parameter.layout != torch.strided
            or not parameter.is_contiguous()
            or not parameter.is_leaf
            or not parameter.requires_grad
        ):
            raise RuntimeError("parameter layout/dtype/device changed after gradient arena construction")

    def _reset_slots(self) -> None:
        # Validate all live parameters before overwriting any existing gradients.
        for slot in self._slots.values():
            parameter = slot.parameter()
            if parameter is not None:
                self._validate_parameter(slot, parameter)
        for buffer in self._buffers.values():
            buffer.zero_()
        for slot in self._slots.values():
            parameter = slot.parameter()
            if parameter is not None:
                parameter.grad = slot.root
        self._touched.clear()

    def _prepare_accumulation(self, name: str, gradient: torch.Tensor) -> None:
        if self._closed:
            raise RuntimeError("resident gradient arena is closed")
        if torch.is_grad_enabled():
            raise RuntimeError("resident gradient arena supports first-order backward only, not create_graph")
        slot = self._slots[name]
        parameter = slot.parameter()
        if parameter is None:
            raise RuntimeError("gradient arena parameter was released during backward")
        self._validate_parameter(slot, parameter)
        if (gradient.layout != torch.strided or gradient.requires_grad
                or gradient.shape != slot.shape or gradient.dtype != slot.dtype
                or gradient.device != self._device):
            raise RuntimeError("gradient arena requires first-order dense contiguous gradients with original dtype/device")
        if parameter.grad is None:
            # Recover a caller's external zero_grad(None) before AccumulateGrad:
            # zero+rebind the slot, never copy the incoming operator gradient.
            # External resets obey the same no-concurrent-consumer contract.
            slot.root.zero_()
            parameter.grad = slot.root
            self._touched.discard(name)
        elif not self._owns(slot, parameter.grad):
            raise RuntimeError("persistent gradient arena binding was replaced outside window reset")

    def quarantine(self) -> None:
        """Retain storage when producers cannot yet guarantee safe shutdown.

        This performs no CUDA calls or resource release. Hooks remain installed
        but reject further gradients. Strong retention survives a caller/runtime
        being dropped after a cleanup error; successful ``close()`` removes it.
        Stop/drain all producers before retrying close.
        """
        self._closed = True
        _QUARANTINED_ARENAS[id(self)] = self

    def _accept(self, name: str, parameter: nn.Parameter) -> None:
        if self._closed:
            raise RuntimeError("resident gradient arena is closed")
        if torch.is_grad_enabled():
            raise RuntimeError("resident gradient arena supports first-order backward only, not create_graph")
        slot = self._slots[name]
        self._validate_parameter(slot, parameter)
        gradient = parameter.grad
        if gradient is None:
            return
        if (
            gradient.layout != torch.strided
            or not gradient.is_contiguous()
            or gradient.shape != slot.shape
            or gradient.dtype != slot.dtype
            or gradient.device != self._device
            or gradient.requires_grad
        ):
            raise RuntimeError("gradient arena requires first-order dense contiguous gradients with original dtype/device")
        if self._persistent:
            if not self._owns(slot, gradient):
                raise RuntimeError("persistent gradient arena binding changed during accumulation")
            self._touched.add(name)
        elif not self._owns(slot, gradient):
            # A first gradient overwrites stale bytes after zero_grad(None).
            # Subsequent native AccumulateGrad already performed += in place.
            slot.root.copy_(gradient)
            parameter.grad = slot.root

    @staticmethod
    def _owns(slot: _GradientSlot, gradient: torch.Tensor) -> bool:
        return (
            gradient.layout == torch.strided
            and gradient.dtype == slot.dtype
            and gradient.device == slot.root.device
            and gradient.shape == slot.shape
            and gradient.stride() == slot.stride
            and gradient.storage_offset() == slot.root.storage_offset()
            and gradient.untyped_storage().data_ptr() == slot.root.untyped_storage().data_ptr()
        )

    def close(self) -> None:
        """Disable hooks and release owned grads after all device work finishes.

        Removes only gradients still backed by this arena. Hook-removal failure
        keeps failed handles for retry. CUDA synchronization failure additionally
        quarantines storage and owned grads, rather than risking asynchronous
        use-after-free. The caller must stop enqueueing new consumers first.
        """
        if self._closed and not self._handles and not self._buffers:
            _QUARANTINED_ARENAS.pop(id(self), None)
            return
        self._closed = True
        failed, errors = [], []
        for handle in self._handles:
            try:
                handle.remove()
            except Exception as error:
                failed.append(handle)
                errors.append(error)
        self._handles[:] = failed
        if self._device.type == "cuda" and self._buffers:
            try:
                torch.cuda.synchronize(self._device)
            except BaseException:
                self.quarantine()
                raise
        for slot in self._slots.values():
            parameter = slot.parameter()
            if parameter is not None and parameter.grad is not None and self._owns(slot, parameter.grad):
                parameter.grad = None
        self._slots.clear()
        self._buffers.clear()
        self._names_by_parameter_id.clear()
        self._touched.clear()
        _QUARANTINED_ARENAS.pop(id(self), None)
        # Do not leave a final slot/storage in a close-error traceback.
        slot = parameter = None
        if errors:
            raise RuntimeError("gradient arena close could not remove all hooks") from errors[0]


def _align(value: int) -> int:
    return (value + _ALIGNMENT_BYTES - 1) // _ALIGNMENT_BYTES * _ALIGNMENT_BYTES
