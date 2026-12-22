"""CPU-authoritative numerical cache values and canonical Full-KV adjoints.

Full K/V coordinates are immutable once published. Every boundary in one
parameter-version/segment chain reads a prefix of the same preallocated CPU
storage. Its Full gradients scatter into one per-token bank. Linear states
and their gradients remain boundary-specific because they are not prefixes.
The module owns no CUDA storage and never imports the training loop.
"""
from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from numbers import Integral
from threading import RLock

import torch


def _integer(value: object, name: str, minimum: int = 0) -> int:
    if isinstance(value, bool) or not isinstance(value, Integral) or value < minimum:
        raise ValueError(f"{name} must be an integer >= {minimum}: {value!r}")
    return int(value)


@dataclass(frozen=True, slots=True)
class CacheBoundaryId:
    segment_id: int
    token_count: int
    history_count: int
    parameter_version: int

    def __post_init__(self) -> None:
        for name in ('segment_id', 'token_count', 'history_count', 'parameter_version'):
            object.__setattr__(self, name, _integer(getattr(self, name), name))

    @classmethod
    def from_identity(cls, identity: object) -> CacheBoundaryId:
        if isinstance(identity, cls):
            return identity
        fields = ('segment_id', 'token_count', 'history_count', 'parameter_version')
        try:
            values = {name: identity[name] if isinstance(identity, Mapping) else getattr(identity, name)
                      for name in fields}
        except (KeyError, AttributeError) as error:
            raise TypeError('cache boundary identity is missing required coordinates') from error
        return cls(**values)

    @property
    def segment_key(self) -> tuple[int, int]:
        return self.parameter_version, self.segment_id


@dataclass(frozen=True, slots=True)
class LayerCacheSpec:
    layer_index: int
    kind: str
    full_key_shape: tuple[int, ...] = ()
    full_value_shape: tuple[int, ...] = ()
    conv_shape: tuple[int, ...] = ()
    recurrent_shape: tuple[int, ...] = ()
    full_dtype: torch.dtype = torch.bfloat16
    conv_dtype: torch.dtype = torch.bfloat16
    recurrent_dtype: torch.dtype = torch.float32

    @classmethod
    def full(cls, layer_index: int, kv_shape: Sequence[int], *,
             value_shape: Sequence[int] | None = None,
             dtype: torch.dtype = torch.bfloat16) -> LayerCacheSpec:
        return cls(layer_index, 'full_attention', tuple(kv_shape),
                   tuple(kv_shape if value_shape is None else value_shape), full_dtype=dtype)

    @classmethod
    def linear(cls, layer_index: int, conv_shape: Sequence[int], recurrent_shape: Sequence[int], *,
               conv_dtype: torch.dtype = torch.bfloat16,
               recurrent_dtype: torch.dtype = torch.float32) -> LayerCacheSpec:
        return cls(layer_index, 'linear_attention', conv_shape=tuple(conv_shape),
                   recurrent_shape=tuple(recurrent_shape), conv_dtype=conv_dtype,
                   recurrent_dtype=recurrent_dtype)

    def __post_init__(self) -> None:
        object.__setattr__(self, 'layer_index', _integer(self.layer_index, 'layer_index'))
        if self.kind not in {'full_attention', 'linear_attention'}:
            raise ValueError(f'unsupported cache layer kind: {self.kind}')
        fields = ('full_key_shape', 'full_value_shape') if self.kind == 'full_attention' else ('conv_shape', 'recurrent_shape')
        for name in fields:
            shape = tuple(_integer(dim, name, 1) for dim in getattr(self, name))
            if not shape:
                raise ValueError(f'{name} cannot be empty')
            object.__setattr__(self, name, shape)
        for dtype in self.state_dtypes.values():
            if not isinstance(dtype, torch.dtype) or not dtype.is_floating_point:
                raise ValueError('cache state dtypes must be floating point')

    @property
    def packed_kv(self) -> bool:
        return self.kind == 'full_attention' and self.full_dtype == torch.float8_e4m3fn

    @property
    def state_shapes(self) -> dict[str, tuple[int, ...]]:
        if self.kind == 'full_attention':
            return {'full_key': self.full_key_shape, 'full_value': self.full_value_shape}
        return {'linear_conv': self.conv_shape, 'linear_recurrent': self.recurrent_shape}

    @property
    def state_dtypes(self) -> dict[str, torch.dtype]:
        if self.kind == 'full_attention':
            return {'full_key': self.full_dtype, 'full_value': self.full_dtype}
        return {'linear_conv': self.conv_dtype, 'linear_recurrent': self.recurrent_dtype}


@dataclass(slots=True)
class _FullLayer:
    values: dict[str, torch.Tensor]
    grads: dict[str, torch.Tensor]


@dataclass(slots=True)
class _Segment:
    full_layers: dict[int, _FullLayer]
    latest: CacheBoundaryId | None = None
    boundaries: set[CacheBoundaryId] = field(default_factory=set)
    parents: dict[CacheBoundaryId, CacheBoundaryId | None] = field(default_factory=dict)
    linear_values: dict[CacheBoundaryId, dict[int, dict[str, torch.Tensor]]] = field(default_factory=dict)
    linear_grads: dict[CacheBoundaryId, dict[int, dict[str, torch.Tensor]]] = field(default_factory=dict)
    active_append: CacheAppendTransaction | None = None
    reverse_started: bool = False
    reverse_boundary: CacheBoundaryId | None = None
    pending_seeds: dict[tuple[CacheBoundaryId, int], int] = field(default_factory=dict)
    consumed_seeds: set[tuple[CacheBoundaryId, int]] = field(default_factory=set)
    retired_root_values: CacheBoundaryId | None = None


class CpuCacheBank:
    def __init__(self, layer_specs: Sequence[LayerCacheSpec], max_tokens: int, *,
                 pin_memory: bool = False, gradient_dtype: torch.dtype | None = None) -> None:
        self.max_tokens = _integer(max_tokens, 'max_tokens', 1)
        self.layer_specs = {spec.layer_index: spec for spec in layer_specs}
        if not self.layer_specs or len(self.layer_specs) != len(layer_specs):
            raise ValueError('cache layer specs must be nonempty and have unique layer indices')
        if gradient_dtype is not None and (
                not isinstance(gradient_dtype, torch.dtype) or not gradient_dtype.is_floating_point):
            raise ValueError('gradient_dtype must be floating point')
        self.pin_memory = bool(pin_memory)
        self.gradient_dtype = gradient_dtype
        self._segments: dict[tuple[int, int], _Segment] = {}
        self._lock = RLock()

    def _empty(self, shape: tuple[int, ...], dtype: torch.dtype, *, zero: bool = False) -> torch.Tensor:
        result = torch.empty(shape, dtype=dtype, device='cpu', pin_memory=self.pin_memory)
        if zero:
            result.zero_()
        return result

    def _new_segment(self) -> _Segment:
        layers = {}
        for layer, spec in self.layer_specs.items():
            if spec.kind != 'full_attention':
                continue
            values, grads = {}, {}
            for name, shape in spec.state_shapes.items():
                dtype = spec.state_dtypes[name]
                values[name] = self._empty((self.max_tokens, *shape), dtype)
                # Row scales describe values, never differentiable cache states.
                if spec.packed_kv:
                    values[name + '_scale'] = self._empty((self.max_tokens, *shape[:-1]), torch.float32)
                grad_dtype = torch.bfloat16 if spec.packed_kv else dtype
                grads[name] = self._empty((self.max_tokens, *shape), self.gradient_dtype or grad_dtype, zero=True)
            layers[layer] = _FullLayer(values, grads)
        return _Segment(layers)

    def _spec(self, layer: int) -> LayerCacheSpec:
        layer = _integer(layer, 'layer_index')
        try:
            return self.layer_specs[layer]
        except KeyError as error:
            raise ValueError(f'unknown cache layer: {layer}') from error

    def _published(self, boundary: object) -> tuple[CacheBoundaryId, _Segment]:
        identity = CacheBoundaryId.from_identity(boundary)
        segment = self._segments.get(identity.segment_key)
        if segment is None or identity not in segment.boundaries:
            raise ValueError(f'cache boundary is not published: {identity}')
        return identity, segment

    def begin(self, boundary: object, input_boundary: object | None = None) -> CacheAppendTransaction:
        identity = CacheBoundaryId.from_identity(boundary)
        if identity.token_count > self.max_tokens:
            raise ValueError('cache append exceeds max_tokens')
        with self._lock:
            segment = self._segments.get(identity.segment_key)
            created = segment is None
            if segment is None:
                if input_boundary is not None:
                    raise ValueError('a new segment cannot append from an unpublished parent')
                segment = self._new_segment()
                self._segments[identity.segment_key] = segment
            if segment.active_append is not None or segment.reverse_started:
                raise RuntimeError('segment append is busy or reverse consumption has started')
            if identity in segment.boundaries:
                raise ValueError('published cache values cannot be overwritten')
            parent = segment.latest if input_boundary is None else CacheBoundaryId.from_identity(input_boundary)
            if parent != segment.latest:
                raise ValueError('append input must match the latest published boundary')
            start = 0 if parent is None else parent.token_count
            if identity.token_count < start or (identity.token_count == start and parent is not None):
                raise ValueError('cache values must append a strictly newer token boundary')
            if parent is not None and identity.history_count < parent.history_count:
                raise ValueError('history_count cannot go backwards within an append chain')
            transaction = CacheAppendTransaction(self, segment, identity, parent, start, created)
            segment.active_append = transaction
            return transaction

    def read_layer(self, boundary: object, layer: int) -> dict[str, torch.Tensor]:
        """Borrow CPU numerical views; callers must not mutate them."""
        with self._lock:
            identity, segment = self._published(boundary)
            spec = self._spec(layer)
            if segment.retired_root_values is not None and (
                    spec.kind == 'full_attention' or identity == segment.retired_root_values):
                raise ValueError('cache numerical values were retired for root replay')
            if spec.kind == 'full_attention':
                return {name: value[:identity.token_count]
                        for name, value in segment.full_layers[layer].values.items()}
            try:
                return dict(segment.linear_values[identity][layer])
            except KeyError as error:
                raise ValueError('linear values have not been captured or were released') from error

    def latest_boundary(self, parameter_version: int, segment_id: int) -> CacheBoundaryId | None:
        """Return the last atomically published boundary, not a staged tail."""
        with self._lock:
            key = (_integer(parameter_version, 'parameter_version'), _integer(segment_id, 'segment_id'))
            segment = self._segments.get(key)
            return None if segment is None else segment.latest

    def _checked_grads(self, identity: CacheBoundaryId, layer: int,
                       mapping: Mapping[str, torch.Tensor | None]) -> dict[str, torch.Tensor | None]:
        spec = self._spec(layer)
        if set(mapping) != set(spec.state_shapes):
            raise ValueError('gradient state names do not match the layer cache spec')
        for name, shape in spec.state_shapes.items():
            expected = (identity.token_count, *shape) if spec.kind == 'full_attention' else shape
            tensor = mapping[name]
            if tensor is not None and (not isinstance(tensor, torch.Tensor)
                                      or tuple(tensor.shape) != expected or not tensor.is_floating_point()):
                raise ValueError(f'cache gradient geometry is invalid: layer={layer} state={name}')
        return dict(mapping)

    def _add_grads(self, identity: CacheBoundaryId, segment: _Segment, layer: int,
                   mapping: Mapping[str, torch.Tensor | None]) -> None:
        checked = self._checked_grads(identity, layer, mapping)
        spec = self._spec(layer)
        if spec.kind == 'full_attention':
            targets = {name: tensor[:identity.token_count]
                       for name, tensor in segment.full_layers[layer].grads.items()}
        else:
            targets = segment.linear_grads.setdefault(identity, {}).get(layer)
            if targets is None:
                targets = {name: self._empty(shape, self.gradient_dtype or spec.state_dtypes[name], zero=True)
                           for name, shape in spec.state_shapes.items()}
                segment.linear_grads[identity][layer] = targets
        with torch.no_grad():
            for name, gradient in checked.items():
                if gradient is not None:
                    targets[name].add_(gradient.detach().to(device='cpu', dtype=targets[name].dtype))

    def add_layer_grads(self, boundary: object, layer: int,
                        mapping: Mapping[str, torch.Tensor | None]) -> None:
        """Scatter an already-normalized suffix cotangent, without rescaling."""
        with self._lock:
            identity, segment = self._published(boundary)
            if segment.reverse_started:
                raise RuntimeError('new forward feedback cannot be mixed into reverse consumption')
            self._add_grads(identity, segment, layer, mapping)

    def add_input_feedback(self, parent: object, layer: int,
                           mapping: Mapping[str, torch.Tensor | None]) -> None:
        """Add only indirect feedback from newly-produced Full/Linear outputs."""
        with self._lock:
            identity, segment = self._published(parent)
            current = segment.reverse_boundary
            if not segment.reverse_started or current is None or segment.parents[current] != identity:
                raise ValueError('input feedback must target the parent of the active reverse boundary')
            self._add_grads(identity, segment, layer, mapping)

    def _seed_coordinates(self, boundary: object, input_boundary: object | None,
                           layer: int) -> tuple[CacheBoundaryId, _Segment, int]:
        identity, segment = self._published(boundary)
        self._spec(layer)
        if input_boundary is None:
            if segment.parents[identity] is not None:
                raise ValueError('a non-root reverse boundary requires its recorded parent')
            start = 0
        else:
            parent, parent_segment = self._published(input_boundary)
            if parent_segment is not segment or parent.token_count >= identity.token_count:
                raise ValueError('reverse seed cannot cross versions/segments or run forwards')
            if segment.parents[identity] != parent:
                raise ValueError('reverse input must match the recorded append parent')
            start = parent.token_count
        return identity, segment, start

    def take_output_seed(self, boundary: object, input_boundary: object | None,
                          layer: int) -> dict[str, torch.Tensor]:
        """Copy new Full range and whole Linear seed; never seed old Full again."""
        return self._take_output_seed(boundary, input_boundary, layer, borrow=False)

    def _borrow_output_seed(self, boundary: object, input_boundary: object | None,
                            layer: int) -> dict[str, torch.Tensor]:
        """Internal replay-only read lease, valid until consume_output_seed.

        Never mutate or save these tensors as version-checked autograd inputs.
        Parent feedback writes a disjoint Full range or a distinct Linear
        boundary. The complete replay backward must finish before consumption
        zeroes/pops this seed; aborting a replay requires discarding its window.
        Missing Linear adjoints still need independently owned zero tensors.
        """
        return self._take_output_seed(boundary, input_boundary, layer, borrow=True)

    def _take_output_seed(self, boundary: object, input_boundary: object | None,
                           layer: int, *, borrow: bool) -> dict[str, torch.Tensor]:
        with self._lock:
            identity, segment, start = self._seed_coordinates(boundary, input_boundary, layer)
            key = (identity, layer)
            if key in segment.pending_seeds or key in segment.consumed_seeds:
                raise RuntimeError('this layer boundary seed was already taken or consumed')
            reverse_boundary = segment.reverse_boundary if segment.reverse_started else segment.latest
            if identity != reverse_boundary:
                raise RuntimeError('cache seeds must be consumed in reverse append order')
            spec = self._spec(layer)
            if spec.kind == 'full_attention':
                result = {name: (gradient[start:identity.token_count] if borrow else
                                 gradient[start:identity.token_count].clone())
                          for name, gradient in segment.full_layers[layer].grads.items()}
            else:
                gradients = segment.linear_grads.get(identity, {}).get(layer, {})
                result = {name: ((gradients[name].view_as(gradients[name]) if borrow else gradients[name].clone())
                                 if name in gradients else self._empty(
                                     shape, self.gradient_dtype or spec.state_dtypes[name], zero=True))
                          for name, shape in spec.state_shapes.items()}
            # Allocation/copy failure must not publish a half-acquired lease,
            # or make a missing Linear seed look ready for root retirement.
            segment.reverse_boundary = reverse_boundary
            segment.reverse_started = True
            segment.pending_seeds[key] = start
            return result

    def consume_output_seed(self, boundary: object, input_boundary: object | None,
                             layer: int) -> None:
        """Call only after backward and input feedback are complete."""
        with self._lock:
            identity, segment, start = self._seed_coordinates(boundary, input_boundary, layer)
            key = (identity, layer)
            if segment.pending_seeds.get(key) != start:
                raise RuntimeError('seed must be taken with matching coordinates before consumption')
            if self._spec(layer).kind == 'full_attention':
                for gradient in segment.full_layers[layer].grads.values():
                    gradient[start:identity.token_count].zero_()
            else:
                segment.linear_grads.get(identity, {}).pop(layer, None)
            del segment.pending_seeds[key]
            segment.consumed_seeds.add(key)
            if all((identity, index) in segment.consumed_seeds for index in self.layer_specs):
                segment.reverse_boundary = segment.parents[identity]

    def release_linear_values(self, boundary: object, layer: int | None = None) -> None:
        """Release snapshots after their forward/replay readers are finished."""
        with self._lock:
            identity, segment = self._published(boundary)
            if layer is None:
                segment.linear_values.pop(identity, None)
            else:
                segment.linear_values.get(identity, {}).pop(layer, None)

    def retire_root_values(self, boundary: object) -> None:
        """Internal final-root replay: retire numerical C, never adjoints G.

        All descendants must have completed reverse consumption and every
        root layer seed must already be leased. Root replay has no numerical
        parent and may no longer read this segment's Full or root Linear C.
        Borrowed numerical views held elsewhere can still retain their storage;
        this drops bank ownership, not a guarantee about process RSS/commit.
        """
        with self._lock:
            identity, segment = self._published(boundary)
            if segment.retired_root_values is not None:
                raise RuntimeError('root numerical values were already retired')
            if (segment.active_append is not None or not segment.reverse_started
                    or segment.reverse_boundary != identity or segment.parents[identity] is not None):
                raise RuntimeError('numerical values may retire only at the active final reverse root')
            if any(segment.pending_seeds.get((identity, layer)) != 0 for layer in self.layer_specs):
                raise RuntimeError('all root layer seeds must be acquired before retiring numerical values')
            for full in segment.full_layers.values():
                full.values.clear()
            segment.linear_values.pop(identity, None)
            segment.retired_root_values = identity

    def release_segment(self, parameter_version: int, segment_id: int) -> None:
        with self._lock:
            key = (_integer(parameter_version, 'parameter_version'), _integer(segment_id, 'segment_id'))
            segment = self._segments.pop(key, None)
            if segment is not None:
                if segment.active_append is not None:
                    segment.active_append._closed = True
                    segment.active_append._linear.clear()
                    segment.active_append = None
                # A caller may still hold a closed transaction object. Retire
                # the segment's owned storage immediately rather than waiting
                # for that object's lifetime or cyclic GC. Borrowed tensor
                # views naturally keep only their own referenced storage alive.
                segment.full_layers.clear()
                segment.linear_values.clear()
                segment.linear_grads.clear()
                segment.boundaries.clear()
                segment.parents.clear()
                segment.pending_seeds.clear()
                segment.consumed_seeds.clear()

    def release_window(self, parameter_version: int | None = None) -> None:
        with self._lock:
            keys = tuple(self._segments) if parameter_version is None else tuple(
                key for key in self._segments if key[0] == _integer(parameter_version, 'parameter_version'))
            for version, segment in keys:
                self.release_segment(version, segment)

    @property
    def segment_count(self) -> int:
        with self._lock:
            return len(self._segments)

    @property
    def boundary_count(self) -> int:
        with self._lock:
            return sum(len(segment.boundaries) for segment in self._segments.values())

    @staticmethod
    def _bytes(tensors) -> int:
        return sum(tensor.numel()*tensor.element_size() for tensor in tensors)

    @property
    def value_bytes(self) -> int:
        """Owned tensor capacity, not RSS or the sum of borrowed prefix views."""
        with self._lock:
            full = self._bytes(tensor for segment in self._segments.values()
                               for layer in segment.full_layers.values() for tensor in layer.values.values())
            linear = self._bytes(tensor for segment in self._segments.values()
                                 for boundary in segment.linear_values.values()
                                 for layer in boundary.values() for tensor in layer.values())
            return full + linear

    @property
    def gradient_bytes(self) -> int:
        with self._lock:
            full = self._bytes(tensor for segment in self._segments.values()
                               for layer in segment.full_layers.values() for tensor in layer.grads.values())
            linear = self._bytes(tensor for segment in self._segments.values()
                                 for boundary in segment.linear_grads.values()
                                 for layer in boundary.values() for tensor in layer.values())
            return full + linear

    @property
    def total_bytes(self) -> int:
        with self._lock:
            return self.value_bytes + self.gradient_bytes


class CacheAppendTransaction:
    def __init__(self, bank: CpuCacheBank, segment: _Segment, identity: CacheBoundaryId,
                 parent: CacheBoundaryId | None, start: int, created_segment: bool) -> None:
        self.bank, self.segment, self.identity, self.parent = bank, segment, identity, parent
        self.start, self.end = start, identity.token_count
        self._created_segment = created_segment
        self._full_written: set[int] = set()
        self._linear: dict[int, dict[str, torch.Tensor]] = {}
        self._closed = False

    def _active(self) -> None:
        if self._closed or self.segment.active_append is not self:
            raise RuntimeError('cache append transaction is closed')

    def append_full(self, layer: int, key: torch.Tensor, value: torch.Tensor, *,
                    scales: tuple[torch.Tensor, torch.Tensor] | None = None,
                    start: int | None = None, end: int | None = None) -> None:
        with self.bank._lock:
            self._active()
            if ((start is not None and _integer(start, 'start') != self.start)
                    or (end is not None and _integer(end, 'end') != self.end)):
                raise ValueError('append start/end must match the transaction token range')
            spec = self.bank._spec(layer)
            if spec.kind != 'full_attention' or layer in self._full_written:
                raise ValueError('Full layer is invalid or already appended in this transaction')
            mapping = {'full_key': key, 'full_value': value}
            if spec.packed_kv != (scales is not None):
                raise ValueError('FP8 cache values require both per-token/head scales')
            for name, tensor in mapping.items():
                if (not isinstance(tensor, torch.Tensor) or not tensor.is_floating_point()
                        or tuple(tensor.shape) != (self.end-self.start, *spec.state_shapes[name])):
                    raise ValueError(f'Full append geometry is invalid: {name}')
                if spec.packed_kv and tensor.dtype != spec.full_dtype:
                    raise ValueError('expected prequantized E4M3 cache rows')
            if scales is not None:
                for name, scale in zip(('full_key', 'full_value'), scales, strict=True):
                    tensor = mapping[name]
                    if (scale.dtype != torch.float32 or scale.device != tensor.device
                            or scale.shape != tensor.shape[:-1] or scale.requires_grad):
                        raise ValueError('invalid FP32 cache scale geometry or dtype')
                    mapping[name + '_scale'] = scale
            # Writes are strictly outside the old published prefix. Publication
            # waits for every layer; a rollback merely abandons this hidden tail.
            with torch.no_grad():
                for name, tensor in mapping.items():
                    self.segment.full_layers[layer].values[name][self.start:self.end].copy_(tensor.detach())
            self._full_written.add(layer)

    def capture_linear(self, layer: int, conv: torch.Tensor, recurrent: torch.Tensor) -> None:
        with self.bank._lock:
            self._active()
            spec = self.bank._spec(layer)
            if spec.kind != 'linear_attention' or layer in self._linear:
                raise ValueError('Linear layer is invalid or already captured in this transaction')
            mapping = {'linear_conv': conv, 'linear_recurrent': recurrent}
            for name, tensor in mapping.items():
                if (not isinstance(tensor, torch.Tensor) or not tensor.is_floating_point()
                        or tuple(tensor.shape) != spec.state_shapes[name]):
                    raise ValueError(f'Linear snapshot geometry is invalid: {name}')
            values = {name: self.bank._empty(spec.state_shapes[name], spec.state_dtypes[name])
                      for name in mapping}
            with torch.no_grad():
                for name, tensor in mapping.items():
                    values[name].copy_(tensor.detach())
            self._linear[layer] = values

    def publish(self) -> CacheBoundaryId:
        with self.bank._lock:
            self._active()
            required_full = {i for i, spec in self.bank.layer_specs.items() if spec.kind == 'full_attention'}
            required_linear = set(self.bank.layer_specs)-required_full
            if self._full_written != required_full or set(self._linear) != required_linear:
                raise RuntimeError('all Full and Linear layers must complete before atomic publication')
            self.segment.linear_values[self.identity] = self._linear
            self.segment.boundaries.add(self.identity)
            self.segment.parents[self.identity] = self.parent
            self.segment.latest = self.identity
            self.segment.active_append = None
            self._closed = True
            return self.identity

    def rollback(self) -> None:
        with self.bank._lock:
            if self._closed:
                return
            self.segment.active_append = None
            self._closed = True
            self._linear.clear()
            if self._created_segment and not self.segment.boundaries:
                self.bank.release_segment(*self.identity.segment_key)

    def __enter__(self) -> CacheAppendTransaction:
        self._active()
        return self

    def __exit__(self, exc_type, exc, traceback) -> bool:
        if not self._closed:
            self.rollback()
        return False
