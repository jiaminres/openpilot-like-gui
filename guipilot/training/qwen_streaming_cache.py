"""CPU-authoritative cache training, with R-layer GPU values/gradient arenas.

The cache checkpoint is a reentrant, first-order checkpoint. Cache leases are
retired only AFTER the segment's complete backward, never from an early leaf
hook. Full feedback is accumulated in canonical token coordinates.
"""
from __future__ import annotations

from dataclasses import dataclass
from contextlib import contextmanager, nullcontext
import os
from typing import Any

import torch

from guipilot.training.cpu_cache_bank import CacheBoundaryId, CpuCacheBank, LayerCacheSpec
from guipilot.training.layer_cache_arena import LayerCacheArena, plan_qwen_layer_cache_layout


def _core():
    from guipilot.training import qwen_lora_resident_training
    return qwen_lora_resident_training


def _root_scratch_under_pressure(device, reserved):
    """Keep reusable segment scratch when both host and device have headroom."""
    import psutil
    try:
        available = psutil.virtual_memory().available
    except (OSError, RuntimeError):
        return True
    if available < 16 * 1024**3:
        return True
    free, total = torch.cuda.mem_get_info(device)
    return reserved >= total * .80 or free < 1536 * 1024**2


class _ExternalFeedback(torch.autograd.Function):
    @staticmethod
    def forward(ctx, state, seed_cpu):
        if state.shape != seed_cpu.shape:
            raise ValueError("streamed cache seed geometry changed")
        ctx.seed = seed_cpu
        ctx.device, ctx.dtype = state.device, state.dtype
        return state.new_zeros(())

    @staticmethod
    def backward(ctx, coefficient):
        # This is an ordinary graph edge, not a nested backward or a new loss.
        return ctx.seed.to(device=ctx.device, dtype=ctx.dtype) * coefficient, None


@dataclass
class _ForwardState:
    cpu_rng: torch.Tensor
    cuda_rng: torch.Tensor | None
    amp: bool
    amp_dtype: torch.dtype

    @classmethod
    def capture(cls, device):
        return cls(torch.get_rng_state(), torch.cuda.get_rng_state(device) if device.type == "cuda" else None,
                   torch.is_autocast_enabled(device.type), torch.get_autocast_dtype(device.type))

    @contextmanager
    def restore(self, device):
        with torch.random.fork_rng(devices=[device.index] if device.type == "cuda" else []):
            torch.set_rng_state(self.cpu_rng)
            if self.cuda_rng is not None:
                torch.cuda.set_rng_state(self.cuda_rng, device)
            with torch.enable_grad(), torch.autocast(device.type, enabled=self.amp, dtype=self.amp_dtype):
                yield


@dataclass
class _HistoryInput:
    """One owned input for a single-row history segment, without a live graph."""
    packed: Any
    state: _ForwardState
    layers: tuple[int, ...]


def _segment_vjp(call, saved, state, hidden_gradient, seed_gradient):
    """Run exactly one gradient-enabled segment; no value-only pass here."""
    workspace = getattr(call.engine, "workspace", None)
    with (workspace.bind("text", layers=call.segment.layer_indices, backward=True)
          if workspace is not None else nullcontext()):
        return _bound_segment_vjp(call, saved, state, hidden_gradient, seed_gradient)


def _bound_segment_vjp(call, saved, state, hidden_gradient, seed_gradient):
    hidden = saved.detach().requires_grad_(True)
    cache = None
    try:
        with state.restore(saved.device):
            # 这里才重建当前段的计算图。若想让反向复用 FP8 权重，应考察这次重算，
            # 而不是让首次无梯度前向的临时张量一直存活到窗口末尾。
            output, seed, cache = call.compute(hidden, grad=True)
        outputs, gradients = [], []
        for value, gradient in ((output, hidden_gradient), (seed, seed_gradient)):
            if gradient is not None and value.requires_grad:
                outputs.append(value)
                gradients.append(gradient)
        if outputs:
            torch.autograd.backward(outputs, gradients)
        cache.finish_backward()
        return hidden.grad
    except BaseException:
        if cache is not None:
            cache.abort()
        call.engine.abort_execution()
        raise


class _SegmentCheckpoint(torch.autograd.Function):
    @staticmethod
    def forward(ctx, hidden, call):
        ctx.set_materialize_grads(False)
        ctx.call = call
        ctx.save_for_backward(hidden)
        ctx.state = _ForwardState.capture(hidden.device)
        # autograd.Function.forward is already no_grad.
        return call.compute(hidden, grad=False)

    @staticmethod
    def backward(ctx, hidden_gradient, seed_gradient):
        (saved,) = ctx.saved_tensors
        result = _segment_vjp(ctx.call, saved, ctx.state, hidden_gradient, seed_gradient)
        del saved
        if ctx.call.replay and ctx.call.base is None:
            ctx.call.engine._trim_root_replay_scratch("backward")
        elif not ctx.call.replay:
            ctx.call.engine._trim_private_checkpoint_scratch("backward")
        return result, None


class _LayerState:
    def __init__(self, cache, index):
        self.cache, self.model_layer_index = cache, index
        self.layer_type = cache.engine.layer_types[index]

    @property
    def has_previous_state(self):
        return self.cache.base is not None and self.cache.base.token_count > 0

    @property
    def conv_states(self):
        value = self.cache.input(self.model_layer_index, "linear_conv")
        return value.expand(self.cache.batch_size, *value.shape[1:]).clone()

    @property
    def recurrent_states(self):
        value = self.cache.input(self.model_layer_index, "linear_recurrent")
        return value.expand(self.cache.batch_size, *value.shape[1:]).contiguous()


class _SegmentCache:
    checkpoint_safe = True
    differentiable_transition_cache = True

    def __init__(self, call, batch_size, grad):
        self.call, self.engine, self.base = call, call.engine, call.base
        self.batch_size, self.grad = batch_size, grad
        self.initial_prefill = bool(getattr(call, "initial_prefill", False)) and not grad
        self.read_only_training_cache = not call.replay and not self.initial_prefill
        self.layers = [_LayerState(self, i) for i in range(len(self.engine.layer_types))]
        self.leases = {}
        self.outputs = {}
        self.boundary_delta_tokens = 0 if call.transaction is None else call.transaction.end-call.transaction.start
        self.split_attention = False
        self.finished = False
        self.parameter_execution = None

    def get_seq_length(self, layer_idx=0):
        return 0 if self.base is None else self.base.token_count

    def normalize_linear_attention_qk(self, query, key):
        # The same project backend also avoids FLA's shape-bin L2 norm
        # autotuning. Preserve normalization AFTER GQA head replication and
        # leave the single-token recurrent (FP32-inline) branch untouched.
        if not self.engine.shared_prefix_attention_enabled or query.device.type != "cuda":
            return query, key, True
        from guipilot.training.dynamic_l2norm import dynamic_l2norm
        self.engine.dynamic_linear_norm_calls += 2
        return dynamic_l2norm(query), dynamic_l2norm(key), False

    def normalize_linear_attention_output(self, value, gate, norm):
        # Native adapter checks the exact RMS+SiLU module type. Keep a safe
        # fallback for other devices/dtypes/geometries and disabled backends.
        weight = getattr(norm, "weight", None)
        if (not self.engine.shared_prefix_attention_enabled or value.device.type != "cuda"
                or value.dtype not in (torch.float16, torch.bfloat16, torch.float32)
                or gate.dtype != value.dtype or not 1 <= value.shape[-1] <= 512
                or weight is None or weight.dtype not in (torch.float16, torch.bfloat16, torch.float32)):
            return norm(value, gate)
        from guipilot.training.dynamic_norm_gate import dynamic_norm_gate
        self.engine.dynamic_norm_gate_calls += 1
        return dynamic_norm_gate(value, gate, weight, eps=norm.eps)

    @property
    def boundary_capture_row(self):
        return (self.call.commit_row if self.call.transaction is not None and not self.grad
                and self.boundary_delta_tokens > 0 else None)

    def capture_selected_linear_attention_boundary(
        self, *, layer_idx, selected_row, conv_states, recurrent_states,
    ):
        if (self.boundary_capture_row is None or selected_row != self.boundary_capture_row
                or isinstance(selected_row, bool) or not isinstance(selected_row, int)
                or conv_states.shape[0] != 1 or recurrent_states.shape[0] != 1):
            raise ValueError("selected linear cache snapshot does not match its transaction row")
        self.call.transaction.capture_linear(layer_idx, conv_states, recurrent_states)

    def get_mask_sizes(self, query_length, layer_idx=0):
        return self.get_seq_length()+query_length, 0

    def has_previous_state(self, layer_idx=None):
        return self.base is not None and self.base.token_count > 0

    def input(self, layer, name):
        if self.base is None:
            raise RuntimeError("empty history has no cached state")
        if layer not in self.leases:
            lease = self.engine.arena.load_layer(
                layer, self.engine.bank.read_layer(self.base, layer),
                parameter_version=self.base.parameter_version, segment_id=self.base.segment_id,
                boundary_id=self.base, requires_grad=self.grad, block=True,
            )
            self.engine.arena.wait_ready(lease)
            self.leases[layer] = lease
        return self.leases[layer].values[name]

    def _record_full_births(self, key_states, value_states, layer_idx):
        # The mutable CPU bank accepts only the selected PURE HISTORY delta.
        tx = self.call.transaction
        if tx is not None and not self.grad:
            row = self.call.commit_row
            count = tx.end-tx.start
            if getattr(self.engine, "packed_kv", False):
                def capture(k8, v8, ks, vs):
                    tx.append_full(layer_idx, k8[row, :count], v8[row, :count],
                                   scales=(ks[row, :count], vs[row, :count]))
                return capture
            tx.append_full(
                layer_idx, key_states[row, :, :count].permute(1, 0, 2),
                value_states[row, :, :count].permute(1, 0, 2),
            )
        if self.call.replay:
            # Only births receive seeds: old Full identity feedback is already
            # in the canonical CPU gradient bank.
            self.outputs[(layer_idx, "full_key")] = key_states[0].permute(1, 0, 2)
            self.outputs[(layer_idx, "full_value")] = value_states[0].permute(1, 0, 2)

    def update(self, key_states, value_states, layer_idx):
        if getattr(self.engine, "packed_kv", False):
            raise RuntimeError("packed KV cannot be concatenated with BF16 private tokens")
        self._record_full_births(key_states, value_states, layer_idx)
        if self.base is None:
            return key_states, value_states
        key = self.input(layer_idx, "full_key").permute(1, 0, 2).unsqueeze(0)
        value = self.input(layer_idx, "full_value").permute(1, 0, 2).unsqueeze(0)
        return (torch.cat((key.expand(self.batch_size, -1, -1, -1), key_states), 2),
                torch.cat((value.expand(self.batch_size, -1, -1, -1), value_states), 2))

    def try_shared_prefix_attention(
        self, query_states, key_states, value_states, *, layer_idx,
        attention_mask, dropout, scaling,
    ):
        """No B-fold history cat; receive this layer's boundary VJP directly.

        The cache is an explicit delayed-VJP boundary. Detached numerical
        prefix inputs avoid a second AccumulateGrad addition to these buffers;
        current Q/new K/V keep their ordinary autograd paths intact.
        """
        compute = getattr(self.engine, "frozen_compute", None)
        mx = getattr(self.engine, "packed_kv", False)
        if mx and not self.engine.shared_prefix_attention_enabled:
            raise RuntimeError("MXFP8 cache requires shared-prefix attention")
        has_base = self.base is not None and self.base.token_count > 0
        if not self.engine.shared_prefix_attention_enabled or not (has_base or mx):
            return None
        if dropout:
            raise ValueError("shared-prefix training attention requires zero attention dropout")
        if self.engine.layer_types[layer_idx] != "full_attention":
            raise ValueError("shared-prefix attention requires a full-attention layer")
        prefix_scales = None
        if has_base:
            prefix_key = self.input(layer_idx, "full_key")
            prefix_value = self.input(layer_idx, "full_value")
            if mx:
                prefix_scales = (self.input(layer_idx, "full_key_scale"),
                                 self.input(layer_idx, "full_value_scale"))
        else:
            # Pure root: no lease. Its newborn K/V are still recorded below.
            prefix_key = key_states.new_empty((0, key_states.shape[1], key_states.shape[3]))
            prefix_value = value_states.new_empty(prefix_key.shape)
        lengths = (self.call.shared_suffix_lengths
                   if getattr(self.call, "shared_suffix_lengths_ready", False)
                   else _shared_suffix_lengths(
                       attention_mask, int(query_states.shape[0]), int(query_states.shape[2]),
                       self.get_seq_length(), query_states.device))
        capture = self._record_full_births(key_states, value_states, layer_idx)
        from guipilot.training.shared_prefix_attention import shared_prefix_attention
        self.split_attention = True
        lease = self.leases.get(layer_idx)
        names = ("full_key", "full_value")
        direct = bool(self.grad and has_base)
        buffers = self.engine.arena.direct_gradient_buffers(lease, names) if direct else None

        def ready():
            self.engine.arena.finish_direct_gradient_write(lease, names)

        output = shared_prefix_attention(
            query_states.transpose(1, 2), key_states.transpose(1, 2), value_states.transpose(1, 2),
            prefix_key.detach(), prefix_value.detach(), valid_suffix_lengths=lengths,
            softmax_scale=scaling, prefix_grad_buffers=buffers,
            prefix_grad_mode="direct" if direct else "return",
            prefix_grad_ready=ready if direct else None,
            **({"mxfp8": True, "prefix_scales": prefix_scales, "capture_kv": capture} if mx else {}),
        )
        if mx and compute is not None:
            compute.counts["mx_attention_prefix" if has_base else "mx_attention_root"] += 1
        if direct:
            # An output hook runs BEFORE the operator backward. In particular,
            # stale/reused leases must be rejected before any direct stores.
            def guard(gradient):
                self.engine.arena.validate_direct_gradient_write(lease, names)
                return gradient
            if not output.requires_grad:
                raise RuntimeError("direct cache attention has no differentiable suffix path")
            output.register_hook(guard)
        self.engine.shared_prefix_attention_calls += 1
        return output

    def update_conv_state(self, state, layer_idx):
        self.outputs[(layer_idx, "linear_conv")] = state
        return state

    def update_recurrent_state(self, state, layer_idx):
        self.outputs[(layer_idx, "linear_recurrent")] = state
        if self.initial_prefill:
            # This transaction covers the entire first, single-row history
            # prefix. The ordinary FLA call already produced its final S;
            # capture it with the U published before the convolution instead
            # of replaying the complete recurrence solely for a snapshot.
            conv = self.outputs.get((layer_idx, "linear_conv"))
            if conv is None:
                raise RuntimeError("initial prefill must publish conv state before recurrent state")
            self.call.transaction.capture_linear(layer_idx, conv, state)
            # No VJP seed is attached to this numerical prefill. Once the
            # synchronous CPU snapshot is complete, do not retain all R
            # layers' final U/S tensors in an otherwise-unused output table.
            self.outputs.pop((layer_idx, "linear_conv"))
            self.outputs.pop((layer_idx, "linear_recurrent"))
        return state

    def capture_linear_attention_boundary(self, *, layer_idx, conv_states, recurrent_states):
        if self.call.transaction is not None and not self.grad:
            row = self.call.commit_row
            self.call.transaction.capture_linear(
                layer_idx, conv_states[row:row+1], recurrent_states[row:row+1],
            )

    def feedback_scalar(self, reference):
        total = reference.new_zeros(())
        if self.call.replay:
            for layer in self.call.segment.layer_indices:
                for name, seed in self.call.seeds[layer].items():
                    total = total + _ExternalFeedback.apply(self.outputs[(layer, name)], seed)
        return total

    def finish_nograd(self):
        for lease in self.leases.values():
            self.engine.arena.release(lease, discard_gradients=True)
        self._drop_completed_references()

    def finish_backward(self):
        if self.finished:
            raise RuntimeError("cache segment feedback was consumed twice")
        for layer, lease in tuple(self.leases.items()):
            transfer = self.engine.arena.offload_gradients(
                lease, require_all=not self.call.replay,
            )
            transfer.wait()
            if self.call.replay:
                self.engine.bank.add_input_feedback(self.base, layer, transfer.cpu_tensors)
            else:
                self.engine.bank.add_layer_grads(self.base, layer, transfer.cpu_tensors)
            self.engine.arena.release(lease)
        self.leases.clear()
        self.outputs.clear()
        self.engine.manager.finish_segment_backward(self.parameter_execution)
        self.finished = True
        self._drop_completed_references()

    def _drop_completed_references(self):
        # _LayerState.cache otherwise creates a cycle that retains this call's
        # CUDA masks/RoPE and CPU seeds until periodic Python cyclic GC. The
        # checkpoint ctx owns its own call for later recomputation; each such
        # recomputation creates a fresh _SegmentCache.
        self.layers.clear()
        self.leases.clear()
        self.outputs.clear()
        self.parameter_execution = None
        self.call = None
        self.engine = None
        self.base = None

    def abort(self):
        # No further work from this failed graph may be scheduled. The arena
        # abort path synchronizes before destroying storage.
        # GPU/DMA ownership remains with the arena until abort_execution has
        # synchronized. Only break this temporary Python reference graph.
        self._drop_completed_references()


@dataclass
class _SegmentCall:
    engine: Any
    segment: Any
    base: CacheBoundaryId | None
    mask: torch.Tensor
    position_ids: Any
    position_embeddings: Any
    masks_by_kind: Any
    replay: bool = False
    transaction: Any = None
    commit_row: int = 0
    seeds: Any = None
    next_layers: tuple[int, ...] = ()
    forward_layers: tuple[int, ...] = ()
    initial_prefill: bool = False
    shared_suffix_lengths_ready: bool = False
    shared_suffix_lengths: torch.Tensor | None = None

    def compute(self, hidden, *, grad):
        workspace = getattr(self.engine, "workspace", None)
        if not grad and workspace is not None:
            with workspace.bind("text", layers=self.segment.layer_indices):
                return self._bound_compute(hidden, grad=False)
        return self._bound_compute(hidden, grad=grad)

    def _bound_compute(self, hidden, *, grad):
        core = _core()
        cache = _SegmentCache(self, int(hidden.shape[0]), grad)
        try:
            compute = getattr(self.engine, "frozen_compute", None)
            with self.engine.manager.parameter_execution(
                self.segment.layer_indices, retain_for_backward=grad,
                prefetch_layer_indices=self.next_layers if grad else self.forward_layers,
            ) as execution:
                cache.parameter_execution = execution
                output = core.run_qwen_window_layers(
                    self.engine.model.qwen.model.language_model, hidden, window=self.segment,
                    attention_mask=self.mask, text_position_ids=self.position_ids,
                    position_embeddings=self.position_embeddings, cache_params=cache,
                    attention_masks_by_layer_type=self.masks_by_kind,
                )
                meter = getattr(compute, "training_work", None)
                if meter is not None:
                    text = self.engine.model.qwen.model.language_model
                    for layer_index in self.segment.layer_indices:
                        meter.decoder(text.layers[layer_index], hidden.shape[0], hidden.shape[1],
                            cache.get_seq_length(), grad=grad, split=cache.split_attention,
                            cached_delta=cache.boundary_delta_tokens if cache.read_only_training_cache and not grad else 0)
                seed = cache.feedback_scalar(output)
            if grad:
                return output, seed, cache
            cache.finish_nograd()
            return output, seed
        except BaseException:
            cache.abort()
            self.engine.abort_execution()
            raise


class StreamingStepContext:
    def __init__(self, engine, base, transaction=None, commit_row=0):
        self.engine, self.base = engine, base
        self.transaction, self.commit_row = transaction, commit_row
        if transaction is not None and hasattr(engine, "_embedding_states"):
            engine._embedding_states[transaction.identity] = _ForwardState.capture(engine.device)

    def get_seq_length(self, layer_idx=0):
        return self.base.token_count

    def get_mask_sizes(self, query_length, layer_idx=0):
        return self.base.token_count+query_length, 0

    def has_previous_state(self, layer_idx=None):
        return self.base.token_count > 0

    def run_backbone(self, hidden, *, attention_mask, text_position_ids, position_embeddings):
        return self.engine.run_layers(
            hidden, base=self.base, attention_mask=attention_mask, position_ids=text_position_ids,
            position_embeddings=position_embeddings, transaction=self.transaction,
            commit_row=self.commit_row, checkpointed=True,
        )[0]


def _shared_suffix_lengths(mask, batch, suffix, prefix, device):
    if mask is None:
        return None
    if mask.ndim != 2 or int(mask.shape[0]) != batch:
        raise ValueError("shared-prefix attention requires a two-dimensional padding mask")
    if int(mask.shape[1]) == prefix + suffix:
        if not bool(mask[:, :prefix].to(dtype=torch.bool).all().item()):
            raise ValueError("shared historical prefix must contain only valid tokens")
        mask = mask[:, prefix:]
    elif int(mask.shape[1]) != suffix:
        raise ValueError("shared-prefix padding mask has incompatible suffix length")
    mask = mask.to(device=device, dtype=torch.bool)
    lengths = mask.sum(1, dtype=torch.int32)
    expected = torch.arange(suffix, device=device)[None, :] < lengths[:, None]
    if not torch.equal(mask, expected):
        raise ValueError("shared-prefix attention accepts right padding only")
    return lengths.contiguous()


class StreamingCacheRuntime:
    def __init__(self, model, manager, schedule, layout, *, max_tokens, device,
                 shared_prefix_attention_enabled=None, packed_kv=False, defer_storage=False):
        self.model, self.manager, self.schedule = model, manager, schedule
        self.layer_types = tuple(schedule.layer_types)
        self.device = torch.device(device)
        requested = os.environ.get("GUIPILOT_SHARED_PREFIX_ATTENTION", "1")
        if requested not in {"0", "1"}:
            raise ValueError("GUIPILOT_SHARED_PREFIX_ATTENTION must be 0 or 1")
        self.shared_prefix_attention_enabled = (
            requested == "1" and self.device.type == "cuda"
            if shared_prefix_attention_enabled is None else bool(shared_prefix_attention_enabled))
        self.shared_prefix_attention_calls = 0
        self.dynamic_linear_norm_calls = 0
        self.dynamic_norm_gate_calls = 0
        self.packed_kv = packed_kv
        if packed_kv and not self.shared_prefix_attention_enabled:
            raise ValueError("MXFP8 training requires shared-prefix attention")
        self.arena = LayerCacheArena(layout, device=self.device, packed_kv=packed_kv, defer_storage=defer_storage)
        specs = []
        for index, layer in layout.layers.items():
            tensors = {item.spec.name: item.spec for item in layer.tensors}
            if self.layer_types[index] == "full_attention":
                spec = tensors["full_key"]
                specs.append(LayerCacheSpec.full(index, spec.max_shape[1:],
                                                 dtype=torch.float8_e4m3fn if packed_kv else spec.dtype))
            else:
                conv, recur = tensors["linear_conv"], tensors["linear_recurrent"]
                specs.append(LayerCacheSpec.linear(
                    index, conv.max_shape, recur.max_shape, conv_dtype=conv.dtype,
                    recurrent_dtype=recur.dtype,
                ))
        self.bank = CpuCacheBank(specs, max_tokens)
        self.base = None
        self.transitions = {}
        self.parameter_version = 0
        self.checkpoint_activation_storage = "cpu"
        self.activation_depot = None
        self.vision_residency = None
        self.workspace = None
        self.frozen_compute = None
        self._history_inputs = {}
        self._embedding_states = {}
        self.history_stats = self._empty_history_stats()
        self.root_replay_memory = {}
        self.private_checkpoint_idle_trims = {}
        self.root_retired_cpu_value_bytes = 0
        self.closed = False

    @classmethod
    def for_runtime(cls, model, manager, schedule, parameter_layout, *, max_tokens, device, dtype,
                    packed_kv=False, defer_storage=False):
        home_by_layer = {layer: parameter_layout.bucket_home_slots[bucket]
                         for layer, bucket in parameter_layout.layer_to_bucket.items()}
        layout = plan_qwen_layer_cache_layout(
            model.qwen.model.language_model.config, schedule.layer_types, max_tokens,
            home_by_layer, dtype=dtype,
        )
        return cls(model, manager, schedule, layout, max_tokens=max_tokens, device=device,
                   packed_kv=packed_kv, defer_storage=defer_storage)

    def begin_window(self, parameter_version):
        self.bank.release_window()
        self.release_checkpoints()
        self.base, self.transitions = None, {}
        self.history_stats = self._empty_history_stats()
        self.parameter_version = parameter_version
        self.root_replay_memory = {}
        self.private_checkpoint_idle_trims = {}
        self.root_retired_cpu_value_bytes = 0

    @staticmethod
    def _empty_history_stats():
        return {"root_tokens": 0, "delta_tokens": 0, "saved_bytes": 0,
                "segment_vjps": 0, "rebuild_tokens": 0}

    def release_checkpoints(self):
        self._history_inputs.clear()
        self._embedding_states.clear()

    @property
    def live_history_segments(self):
        return sum(len(items) for items in self._history_inputs.values())

    def _save_history_input(self, transaction, row, hidden, segment):
        count = transaction.end - transaction.start
        if (not 0 <= row < hidden.shape[0] or not 0 < count <= hidden.shape[1]
                or transaction.identity.parameter_version != self.parameter_version):
            raise RuntimeError("History checkpoint does not match the active window")
        selected = hidden[row:row+1, :count].detach()
        if self.activation_depot is None:
            packed = selected.to("cpu", copy=True, memory_format=torch.contiguous_format)
        elif getattr(self.activation_depot, "history", ()):
            packed = self.activation_depot.pack_history(
                len(self._history_inputs.get(transaction.identity, ())), transaction.start, selected)
        else:
            # CUDA pack does the D2H copy. An already-host view needs its own
            # storage too, otherwise it keeps all private rows alive.
            packed = self.activation_depot.pack(selected if selected.is_cuda else selected.clone())
        saved = _HistoryInput(packed, _ForwardState.capture(hidden.device), segment.layer_indices)
        history = self._history_inputs.setdefault(transaction.identity, [])
        if not history:
            key = "root_tokens" if transaction.parent is None else "delta_tokens"
            self.history_stats[key] += count
        history.append(saved)
        self.history_stats["saved_bytes"] += selected.numel() * selected.element_size()
        return packed

    def _trim_root_replay_scratch(self, stage):
        """Retire only idle CUDA blocks at complete-root segment boundaries.

        A root replay keeps every depth checkpoint input on CPU. Letting its
        old GPU scratch remain reserved at the same time can exhaust Windows
        commit even with ample physical RAM. Live weights, prefetches, fixed
        gradients, cache leases, returned hidden/grad and CPU checkpoints are
        not allocator-free blocks and cannot be released by empty_cache.
        Never call from within a layer or before cache consumers have drained.
        """
        if self.device.type != "cuda" or not torch.cuda.is_initialized():
            return
        before = int(torch.cuda.memory_reserved(self.device))
        # Trim unconditionally at the transition to long-prefix replay, but
        # avoid cudaFree/alloc churn on every one of 64 identical segments.
        if stage != "entry" and getattr(self, "activation_depot", None) is not None:
            idle = before - int(torch.cuda.memory_allocated(self.device))
            if idle < 512 * 1024**2 or not _root_scratch_under_pressure(self.device, before):
                return
        with torch.cuda.device(self.device):
            torch.cuda.empty_cache()
        after = int(torch.cuda.memory_reserved(self.device))
        stats = self.root_replay_memory.setdefault(stage, {
            "count": 0, "reserved_before_max_bytes": 0,
            "reserved_after_max_bytes": 0, "allocated_max_bytes": 0,
            "released_sum_bytes": 0,
        })
        stats["count"] += 1
        stats["reserved_before_max_bytes"] = max(stats["reserved_before_max_bytes"], before)
        stats["reserved_after_max_bytes"] = max(stats["reserved_after_max_bytes"], after)
        stats["allocated_max_bytes"] = max(
            stats["allocated_max_bytes"], int(torch.cuda.memory_allocated(self.device)))
        stats["released_sum_bytes"] += max(0, before-after)

    def _trim_private_checkpoint_scratch(self, stage):
        """Bound idle GPU backing while private CPU checkpoints accumulate.

        A large batch's padded private activations can exceed the B1 root's
        checkpoint footprint. Use only completed segment boundaries, after
        save_on_cpu packing / nested backward and cache consumers have ended.
        Live graph tensors, parameter homes, cache and gradient arenas stay
        owned; the allocator alone decides which whole blocks are reclaimable.
        """
        if self.device.type != "cuda" or not torch.cuda.is_initialized():
            return
        reserved = int(torch.cuda.memory_reserved(self.device))
        allocated = int(torch.cuda.memory_allocated(self.device))
        total = int(torch.cuda.get_device_properties(self.device).total_memory)
        if reserved < int(total * 0.8) or reserved - allocated < 1024**3:
            return
        result = _core().release_idle_training_phase_cache(self.device, minimum_idle_bytes=1024**3)
        stats = self.private_checkpoint_idle_trims.setdefault(stage, {
            "requests": 0, "applied": 0, "reserved_before_max_bytes": 0,
            "reserved_after_max_bytes": 0, "allocated_max_bytes": 0, "released_sum_bytes": 0,
        })
        stats["requests"] += 1
        stats["applied"] += int(bool(result.get("applied", False)))
        stats["reserved_before_max_bytes"] = max(stats["reserved_before_max_bytes"], reserved)
        stats["reserved_after_max_bytes"] = max(stats["reserved_after_max_bytes"], int(result.get("reserved_after", reserved)))
        stats["allocated_max_bytes"] = max(stats["allocated_max_bytes"], allocated)
        stats["released_sum_bytes"] += int(result.get("released_bytes", 0))

    def abort_execution(self):
        self.manager.reset_execution_state()
        self.release_checkpoints()
        # An exception aborts this runtime, never reuse unknown GPU leases.
        self.arena.close(force=True)

    def run_layers(self, hidden, *, base, attention_mask, position_ids,
                   position_embeddings, transaction=None, commit_row=0,
                   checkpointed=True, initial_prefill=False):
        if initial_prefill:
            # Validate once per full prefill, not once per R-layer segment.
            # In particular, a checkpoint's no_grad first pass is NOT enough
            # to authorize this mode for a private current-image suffix.
            valid = (
                base is None and not torch.is_grad_enabled() and not checkpointed
                and transaction is not None and commit_row == 0
                and hidden.ndim == 3 and int(hidden.shape[0]) == 1
                and int(hidden.shape[1]) > 0 and transaction.parent is None
                and transaction.start == 0 and transaction.end == int(hidden.shape[1])
                and attention_mask.ndim == 2
                and tuple(attention_mask.shape) == tuple(hidden.shape[:2])
            )
            if not valid or not bool(attention_mask.to(dtype=torch.bool).all().item()):
                raise ValueError("initial prefill requires one complete no-grad history prefix transaction")
        core = _core()
        segments = core.layer_span_chunks(
            start=0, end_exclusive=self.schedule.num_layers,
            chunk_size=self.schedule.max_resident_layers, layer_types=self.layer_types,
        )
        context = StreamingStepContext(self, base) if base is not None else None
        masks = core.qwen_attention_masks_by_layer_type(
            self.model.qwen.model.language_model, layer_types=self.layer_types,
            hidden_states=hidden, attention_mask=attention_mask, past_key_values=context,
        )
        shared_lengths_ready = (self.shared_prefix_attention_enabled and base is not None
                                and "full_attention" in self.layer_types)
        shared_lengths = (_shared_suffix_lengths(
            masks.get("full_attention"), int(hidden.shape[0]), int(hidden.shape[1]),
            base.token_count, hidden.device) if shared_lengths_ready else None)
        # Even a frozen text-only prefix needs a differentiable checkpoint input.
        if checkpointed and not hidden.requires_grad:
            hidden = hidden + hidden.new_zeros((), requires_grad=True)
        scalar = hidden.new_zeros(())
        lengths = None
        if (self.workspace is not None and checkpointed and attention_mask is not None
                and attention_mask.shape == hidden.shape[:2] and hidden.shape[0] > 1
                and os.environ.get("GUIPILOT_PACK_RIGHT_PADDING", "1") == "1"):
            # Only compact proven right padding in private causal training.
            # Reject interior/left holes, all-masked rows and unusual mask types.
            keep = attention_mask.detach().cpu()
            sizes = keep.long().sum(1)
            if (int(sizes.min()) > 0 and int(sizes.sum()) < keep.numel() * .95
                    and torch.equal(keep, torch.arange(keep.shape[1])[None, :] < sizes[:, None])):
                lengths = tuple(sizes.tolist())
        checkpoint_hooks = (self.activation_depot.decoder_hooks(lengths)
                            if checkpointed and self.activation_depot is not None else None)
        for index, segment in enumerate(segments):
            previous = segments[index-1].layer_indices if index else ()
            following = segments[index+1].layer_indices if index+1 < len(segments) else ()
            call = _SegmentCall(
                self, segment, base, attention_mask, position_ids, position_embeddings, masks,
                transaction=transaction, commit_row=commit_row,
                next_layers=previous if checkpointed else (),
                forward_layers=following,
                initial_prefill=initial_prefill,
                shared_suffix_lengths_ready=shared_lengths_ready,
                shared_suffix_lengths=shared_lengths,
            )
            shared = None
            if transaction is not None:
                packed = self._save_history_input(transaction, commit_row, hidden, segment)
                if getattr(self.activation_depot, "history", ()):
                    shared = packed
            if checkpointed:
                # Only this Function's saved segment input is packed: forward
                # runs no_grad, and backward recomputation occurs after this
                # scope has exited. Saved W/cache/MLP tensors of that later
                # recomputation therefore keep their normal GPU lifetime.
                with (checkpoint_hooks(shared, commit_row) if checkpoint_hooks
                      else torch.autograd.graph.save_on_cpu(pin_memory=False)):
                    hidden, loss = _SegmentCheckpoint.apply(hidden, call)
            else:
                hidden, loss = call.compute(hidden, grad=False)
            scalar = scalar+loss
            if checkpointed:
                self._trim_private_checkpoint_scratch("forward")
        return hidden, scalar

    def _inputs(self, batch, base):
        core = _core()
        ids = batch.input_ids.to(device=self.device)
        mask = batch.attention_mask.to(device=self.device)
        offset = 0 if base is None else base.token_count

        hidden, position = core.prepare_qwen_training_inputs(
            self.model, batch, input_ids=ids, attention_mask=mask, device=self.device,
            cache_params=None, position_offset=offset,
        )
        if position is not None:
            raise RuntimeError("history replay must not contain current native image tokens")
        text_pos, rope_pos = core.split_qwen_text_and_rope_position_ids(
            position_ids=None, batch_size=int(ids.shape[0]), seq_len=int(ids.shape[1]),
            device=self.device, position_offset=offset,
        )
        position = core.qwen_rotary_position_embeddings(
            self.model.qwen.model.language_model, hidden, rope_pos,
        )
        return hidden, mask, text_pos, position

    def prefill(self, batch, identity):
        if self.base is not None:
            raise RuntimeError("streaming prefill requires an empty window")
        tx = self.bank.begin(identity)
        try:
            with torch.no_grad():
                self._embedding_states[identity] = _ForwardState.capture(self.device)
                hidden, mask, pos, rope = self._inputs(batch, None)
                self.run_layers(
                    hidden, base=None, attention_mask=mask, position_ids=pos,
                    position_embeddings=rope, transaction=tx, checkpointed=False,
                    initial_prefill=True,
                )
            tx.publish()
        except BaseException:
            self._history_inputs.pop(identity, None)
            self._embedding_states.pop(identity, None)
            tx.rollback()
            raise
        self.transitions[identity] = (None, batch)
        self.base = identity

    def append_history(self, batch, identity):
        """Publish one pure-history delta now; retain its exact input for the later VJP."""
        parent = self.base
        if parent is None:
            raise RuntimeError("history append requires a published root")
        if (identity.segment_id != parent.segment_id or identity.parameter_version != parent.parameter_version
                or identity.token_count <= parent.token_count or identity.history_count < parent.history_count
                or batch.input_ids.ndim != 2 or batch.input_ids.shape[0] != 1
                or batch.input_ids.shape[1] != identity.token_count-parent.token_count):
            raise ValueError("history append must match one forward-only same-version cache delta")
        if (batch.attention_mask.shape != batch.input_ids.shape
                or not bool(batch.attention_mask.to(dtype=torch.bool).all())):
            raise ValueError("pure-history append must contain one unpadded complete delta")
        for name, expected in (("continuous_prefix_lengths",parent.token_count),
                ("continuous_prefix_history_lengths",parent.history_count),
                ("continuous_safe_commit_lengths",identity.token_count),
                ("continuous_safe_commit_history_lengths",identity.history_count)):
            values=getattr(batch,name,())
            if values and tuple(values)!=(expected,):
                raise ValueError(f"pure-history append has inconsistent {name}")
        for name in ("pixel_values", "pixel_values_videos", "image_grid_thw", "video_grid_thw"):
            if getattr(batch, name, None) is not None:
                raise ValueError("history append cannot load the current native image")
        if (getattr(batch, "labels", None) is not None and bool((batch.labels != -100).any())
                or getattr(batch, "mm_token_type_ids", None) is not None
                and bool((batch.mm_token_type_ids == 1).any())):
            raise ValueError("history append cannot include prediction targets or native image tokens")
        tx = self.bank.begin(identity, parent)
        try:
            with torch.no_grad():
                self._embedding_states[identity] = _ForwardState.capture(self.device)
                hidden, mask, pos, rope = self._inputs(batch, parent)
                self.run_layers(hidden, base=parent, attention_mask=mask, position_ids=pos,
                    position_embeddings=rope, transaction=tx, commit_row=0, checkpointed=False)
            tx.publish()
        except BaseException:
            self._history_inputs.pop(identity, None)
            self._embedding_states.pop(identity, None)
            tx.rollback()
            raise
        self.transitions[identity] = (parent, batch)
        self.base = identity

    def _backward_saved_history(self, current, parent, batch, seeds):
        """Use original segment inputs in reverse; never build a second forward chain."""
        core = _core()
        segments = core.layer_span_chunks(
            start=0, end_exclusive=self.schedule.num_layers,
            chunk_size=self.schedule.max_resident_layers, layer_types=self.layer_types,
        )
        history = self._history_inputs.pop(current)
        start = parent.token_count if parent is not None else 0
        length = current.token_count - start
        if (current.parameter_version != self.parameter_version or len(segments) != len(history)
                or tuple(batch.input_ids.shape) != (1, length)):
            raise RuntimeError("History VJP does not match saved window geometry")
        mask = batch.attention_mask.to(device=self.device)
        positions, rope_ids = core.split_qwen_text_and_rope_position_ids(
            position_ids=None, batch_size=1, seq_len=length, device=self.device, position_offset=start)
        context = StreamingStepContext(self, parent) if parent is not None else None
        depot = self.activation_depot
        gradient = None
        with torch.no_grad():
            for index in reversed(range(len(segments))):
                item = history.pop()
                if item.layers != segments[index].layer_indices:
                    raise RuntimeError("History checkpoint layer order changed")
                saved = depot.unpack(item.packed) if depot else item.packed.to(self.device)
                if tuple(saved.shape[:2]) != (1, length):
                    raise RuntimeError("History checkpoint token range changed")
                if depot and history:
                    depot.prefetch(history[-1].packed)
                if index == len(segments)-1:
                    text = self.model.qwen.model.language_model
                    rope = core.qwen_rotary_position_embeddings(text, saved, rope_ids)
                    masks = core.qwen_attention_masks_by_layer_type(
                        text, layer_types=self.layer_types, hidden_states=saved,
                        attention_mask=mask, past_key_values=context)
                    ready = (self.shared_prefix_attention_enabled and parent is not None
                             and "full_attention" in self.layer_types)
                    lengths = (_shared_suffix_lengths(masks.get("full_attention"), 1, length,
                               start, saved.device) if ready else None)
                    unit = saved.new_ones(())
                call = _SegmentCall(
                    self, segments[index], parent, mask, positions, rope, masks,
                    replay=True, seeds=seeds,
                    next_layers=segments[index-1].layer_indices if index else (),
                    shared_suffix_lengths_ready=ready, shared_suffix_lengths=lengths)
                gradient = _segment_vjp(call, saved, item.state, gradient, unit)
                self.history_stats["segment_vjps"] += 1
                del item, saved, call
                if parent is None:
                    self._trim_root_replay_scratch("backward")

        # The first checkpoint was detached. Reconnect dX to the trainable
        # embedding / history encoder / bridge only, not to the decoder.
        embed_state = self._embedding_states.pop(current, None)
        if gradient is not None:
            if self.workspace is not None:
                # Inputs have already been checkpointed. Route only the historical
                # token adjoints to the encoder+bridge, without a second text lookup.
                if batch.history_clips is not None:
                    slots = getattr(batch, "history_memory_mask", None)
                    if slots is None:
                        slots = batch.input_ids == self.model.config.gui_frame_memory_pad_id
                    selected = gradient[slots.to(device=gradient.device)]
                    with embed_state.restore(gradient.device) if embed_state else torch.enable_grad():
                        self.workspace.history_backward(batch.history_clips, selected)
                return
            with embed_state.restore(gradient.device) if embed_state else torch.enable_grad():
                inputs, pos = core.prepare_qwen_training_inputs(
                    self.model, batch, input_ids=batch.input_ids.to(self.device), attention_mask=mask,
                    device=self.device, cache_params=None, position_offset=start)
                if pos is not None:
                    raise RuntimeError("History VJP cannot contain current image tokens")
            if inputs.requires_grad:
                torch.autograd.backward(inputs, gradient)

    def flush(self):
        # All direct losses are already normalized. Only seed newborn Full
        # coordinates; canonical old-prefix feedback must NOT be added twice.
        current = self.base
        while current is not None:
            parent, batch = self.transitions[current]
            # Pending read-only seed views remain owned by the bank until the
            # WHOLE replay backward completes. Input feedback writes the old
            # Full range / Linear parent, not these newborn/current seeds.
            # The public take_output_seed API retains its independent copies.
            seeds = {layer: self.bank._borrow_output_seed(current, parent, layer)
                     for layer in range(self.schedule.num_layers)}
            if parent is None:
                before = self.bank.value_bytes
                # No predecessor cache will be read again: root reconstructs
                # C from recorded inputs. Retire only the bank's C ownership,
                # never G, metadata or an arena lease's DMA keepalive.
                self.bank.retire_root_values(current)
                self.root_retired_cpu_value_bytes = before-self.bank.value_bytes
            self.manager.reset_execution_state()
            if parent is None:
                # Delta VJPs can leave idle allocator blocks behind. Do not
                # carry them into the much longer complete-root replay.
                self._trim_root_replay_scratch("entry")
            self._backward_saved_history(current, parent, batch, seeds)
            for layer in range(self.schedule.num_layers):
                self.bank.consume_output_seed(current, parent, layer)
            self.bank.release_linear_values(current)
            current = parent
            del seeds
        self.manager.reset_execution_state()

    def close(self):
        if self.closed:
            return
        # Attempt all cleanup, including vision unregistration and DMA drain.
        failure = None
        actions = [item.close for item in (self.frozen_compute, self.vision_residency, getattr(self, "workspace", None),
                                           self.activation_depot) if item is not None]
        actions.extend((self.bank.release_window, lambda: self.arena.close(force=True)))
        for action in actions:
            try:
                action()
            except BaseException as exc:
                if failure is None:
                    failure = exc
                else:
                    failure.add_note(f"Additional cleanup failure: {exc!r}")
        self.release_checkpoints()
        self.transitions.clear()
        self.base = None
        if failure is not None:
            raise failure
        self.closed = True
