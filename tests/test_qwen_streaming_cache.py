"""Connected-graph numerical oracles for the real streamed cache controller.

Only the decoder math/input preparation are tiny replacements. The actual
CPU bank, two arenas, parameter homes, hooks and segment checkpoint execute.
"""
import copy
import math
import gc
import weakref
from types import SimpleNamespace

import pytest
import torch
from torch import nn
import torch.nn.functional as F

from guipilot.training import qwen_lora_resident_training as core
from guipilot.training import qwen_streaming_cache as streaming
from guipilot.training.cpu_cache_bank import CacheAppendTransaction, CacheBoundaryId
from guipilot.training.layer_cache_arena import LayerCacheTensorSpec, plan_layer_cache_layout
from guipilot.training.layer_residency_layout import plan_layer_residency
from guipilot.training.parameter_residency import ParameterBucketResidentManager
from guipilot.training.parameter_store import CpuMasterParameterStore
from guipilot.training.schedule import TrainingScheduleConfig


class TinyLayer(nn.Module):
    def __init__(self, index, kind, dtype):
        super().__init__()
        self.index, self.kind = index, kind
        self.q_proj = nn.Linear(2, 2, bias=False, dtype=dtype)
        self.k_proj = nn.Linear(2, 2, bias=False, dtype=dtype)
        self.v_proj = nn.Linear(2, 2, bias=False, dtype=dtype)
        self.out_proj = nn.Linear(2, 2, bias=False, dtype=dtype)
        self.adapter = nn.Linear(2, 2, bias=False, dtype=dtype)
        for projection in (self.q_proj, self.k_proj, self.v_proj, self.out_proj):
            projection.requires_grad_(False)
        self.register_buffer("conv_kernel", torch.tensor([.1, .2, .3, .4], dtype=dtype))

    def forward(self, hidden, cache=None):
        transformed = hidden+.2*self.adapter(hidden)
        q, k, v = self.q_proj(transformed), self.k_proj(transformed), self.v_proj(transformed)
        if self.kind == "full_attention":
            return self.full(hidden, q, k, v, cache)
        return self.linear(hidden, q, k, v, cache)

    def full(self, hidden, q, k, v, cache):
        keys, values = k.unsqueeze(1), v.unsqueeze(1)
        prefix = 0 if cache is None else cache.get_seq_length(self.index)
        if cache is not None:
            keys, values = cache.update(keys, values, self.index)
        outputs = []
        for position in range(hidden.shape[1]):
            end = prefix+position+1
            scores = (q[:, position:position+1]*keys[:, 0, :end]).sum(-1)/math.sqrt(2)
            weights = scores.softmax(-1)
            outputs.append((weights[..., None]*values[:, 0, :end]).sum(1))
        return hidden+.2*self.out_proj(torch.stack(outputs, dim=1))

    def linear(self, hidden, q, k, v, cache):
        batch = hidden.shape[0]
        if cache is not None and cache.has_previous_state(self.index):
            conv = cache.layers[self.index].conv_states
            recur = cache.layers[self.index].recurrent_states[:, 0]
        else:
            conv = hidden.new_zeros((batch, 6, 4))
            recur = hidden.new_zeros((batch, 2, 2))
        raw = torch.cat((q, k, v), -1)
        outputs = []
        capture = 0 if cache is None else cache.boundary_delta_tokens
        for position in range(hidden.shape[1]):
            conv = torch.cat((conv[:, :, 1:], raw[:, position, :, None]), -1)
            mixed = F.silu((conv*self.conv_kernel).sum(-1))
            query, key, value = mixed.split(2, -1)
            query, key = F.normalize(query, dim=-1), F.normalize(key, dim=-1)
            decay = torch.exp(-.08-.03*torch.sigmoid(hidden[:, position].sum(-1)))
            beta = torch.sigmoid(.1*hidden[:, position].sum(-1)-.4)
            decayed = decay[:, None, None]*recur
            prediction = (key[:, :, None]*decayed).sum(1)
            recur = decayed+beta[:, None, None]*key[:, :, None]*(value-prediction)[:, None, :]
            outputs.append((query[:, :, None]*recur).sum(1)/math.sqrt(2))
            if cache is not None and cache.read_only_training_cache and capture == position+1:
                cache.capture_linear_attention_boundary(
                    layer_idx=self.index, conv_states=conv, recurrent_states=recur[:, None])
        if cache is not None:
            cache.update_conv_state(conv, self.index)
            cache.update_recurrent_state(recur[:, None], self.index)
        return hidden+.2*self.out_proj(torch.stack(outputs, 1))


class TinyModel(nn.Module):
    def __init__(self, kinds, dtype):
        super().__init__()
        self.qwen = nn.Module()
        self.qwen.embed = nn.Embedding(64, 2, dtype=dtype)
        self.qwen.get_input_embeddings = lambda: self.qwen.embed
        self.qwen.model = nn.Module()
        self.qwen.model.language_model = nn.Module()
        self.qwen.model.language_model.layers = nn.ModuleList(
            TinyLayer(index, kind, dtype) for index, kind in enumerate(kinds))

    def reference(self, ids):
        value = self.qwen.embed(ids)
        for layer in self.qwen.model.language_model.layers:
            value = layer(value)
        return value


def patch_tiny_decoder(monkeypatch):
    def run(text_model, hidden, *, window, cache_params, **_kwargs):
        for index in window.layer_indices:
            hidden = text_model.layers[index](hidden, cache_params)
        return hidden
    def prepare(model, batch, *, input_ids, **_kwargs):
        return model.qwen.embed(input_ids), None
    monkeypatch.setattr(core, "run_qwen_window_layers", run)
    monkeypatch.setattr(core, "prepare_qwen_training_inputs", prepare)
    monkeypatch.setattr(core, "qwen_attention_masks_by_layer_type", lambda _model, **kwargs: {kind: None for kind in kwargs["layer_types"]})
    monkeypatch.setattr(core, "qwen_rotary_position_embeddings", lambda *_args: None)


def history_batch(start, end):
    ids = torch.tensor([list(range(start, end))], dtype=torch.long)
    return SimpleNamespace(input_ids=ids, attention_mask=torch.ones_like(ids))


def tiny_runtime(reference, kinds, resident_layers, device):
    target = copy.deepcopy(reference)
    names = tuple(name for name, param in reference.named_parameters() if not param.requires_grad)
    dtype = reference.qwen.embed.weight.dtype
    store = CpuMasterParameterStore.from_model(reference, names=names, dtype=dtype, bucket_by_layer=True)
    schedule = core.derive_layer_resident_schedule(TrainingScheduleConfig(
        num_layers=len(kinds), max_resident_layers=resident_layers, layer_types=kinds), store)
    parameter_layout = plan_layer_residency(store, schedule.max_resident_layers)
    home_by_layer = {layer: parameter_layout.bucket_home_slots[bucket]
                     for layer, bucket in parameter_layout.layer_to_bucket.items()}
    target.to(device)
    store.evict_from_model(target, store.names)
    pool = core.build_shared_parameter_transfer_pool(target, store, resolved_schedule=schedule, target_device=torch.device(device))
    manager = ParameterBucketResidentManager(target, schedule, store, device=device, parameter_transfer_pool=pool)
    specs = {}
    for index, kind in enumerate(kinds):
        if kind == "full_attention":
            specs[index] = (LayerCacheTensorSpec("full_key", dtype, (16, 1, 2), 0),
                            LayerCacheTensorSpec("full_value", dtype, (16, 1, 2), 0))
        else:
            specs[index] = (LayerCacheTensorSpec("linear_conv", dtype, (1, 6, 4)),
                            LayerCacheTensorSpec("linear_recurrent", dtype, (1, 1, 2, 2)))
    layout = plan_layer_cache_layout(specs, home_by_layer)
    engine = streaming.StreamingCacheRuntime(target, manager, schedule, layout, max_tokens=16, device=device)
    return target, engine, manager, pool


def assert_window(monkeypatch, kinds, resident_layers, device, sample_weights=None, zero_microbatches=()):
    patch_tiny_decoder(monkeypatch)
    dtype = torch.float64 if device == "cpu" else torch.float32
    torch.manual_seed(67)
    reference = TinyModel(kinds, dtype)
    target, engine, manager, pool = tiny_runtime(reference, kinds, resident_layers, device)
    reference.to(device)
    cache_pointers = (engine.arena.value_arena.data_ptr(), engine.arena.grad_arena.data_ptr())
    parameter_pointers = tuple(storage.data_ptr() for storage in pool._slot_storage)
    actual_load = engine.arena.load_layer
    maximum_leases, maximum_output_layers = 0, 0
    feedback = []
    original_offload = engine.arena.offload_gradients
    def load_checked(*args, **kwargs):
        nonlocal maximum_leases
        lease = actual_load(*args, **kwargs)
        count = sum(value is not None for value in engine.arena._leases)
        maximum_leases = max(maximum_leases, count)
        assert count <= min(resident_layers, len(kinds))
        assert (engine.arena.value_arena.data_ptr(), engine.arena.grad_arena.data_ptr()) == cache_pointers
        return lease
    def offload_checked(lease, **kwargs):
        result = original_offload(lease, **kwargs)
        result.wait()
        feedback.append((lease.identity.layer_index, bool(kwargs.get("require_all", True)),
                         {name: value.detach().clone() for name, value in result.cpu_tensors.items()}))
        return result
    original_feedback = streaming._SegmentCache.feedback_scalar
    def feedback_checked(cache, value):
        nonlocal maximum_output_layers
        layers = {index for index, _name in cache.outputs}
        maximum_output_layers = max(maximum_output_layers, len(layers))
        assert layers.issubset(cache.call.segment.layer_indices)
        assert len(layers) <= min(resident_layers, len(kinds))
        return original_feedback(cache, value)
    monkeypatch.setattr(engine.arena, "load_layer", load_checked)
    monkeypatch.setattr(engine.arena, "offload_gradients", offload_checked)
    monkeypatch.setattr(streaming._SegmentCache, "feedback_scalar", feedback_checked)
    def finish_phase_events():
        # A CUDA release marker may still be queued for a few microseconds
        # after backward returns. This numerical oracle explicitly closes the
        # phase; it does not mistake a retiring lease for a memory leak.
        for lease in tuple(engine.arena._leases):
            if lease is not None:
                assert lease.release_requested
                assert engine.arena._try_retire(lease, block=True)
        assert not any(engine.arena._leases)
    tolerance = {"rtol": 1e-9, "atol": 1e-11} if device == "cpu" else {"rtol": 3e-4, "atol": 3e-6}
    microbatches = 4 if sample_weights is None else len(sample_weights) // 2
    weights = (1.0,) * (2 * microbatches) if sample_weights is None else sample_weights
    weight_mass = math.fsum(weights)
    try:
        for version in range(2):
            target.zero_grad(set_to_none=True)
            reference.zero_grad(set_to_none=True)
            engine.begin_window(version)
            initial = CacheBoundaryId(0, 3, 3, version)
            engine.prefill(history_batch(0, 3), initial)
            reference_losses = []
            actual_loss = 0.0
            for step in range(microbatches):
                rows = (3+2*step, 4+2*step)
                base = engine.base
                branches = [list(range(base.token_count, row))+[32+row] for row in rows]
                width = max(map(len, branches))
                ids = torch.zeros((2, width), dtype=torch.long, device=device)
                for index, tokens in enumerate(branches):
                    ids[index, :len(tokens)] = torch.tensor(tokens, device=device)
                new = CacheBoundaryId(0, rows[-1], rows[-1], version) if step < microbatches - 1 else None
                if step in zero_microbatches:
                    assert weights[2*step:2*step+2] == (0.0, 0.0)
                    if new is not None:
                        engine.append_history(history_batch(base.token_count, new.token_count), new)
                    finish_phase_events()
                    continue
                tx = engine.bank.begin(new, base) if new is not None else None
                hidden, seed = engine.run_layers(
                    target.qwen.embed(ids), base=base, attention_mask=torch.ones_like(ids),
                    position_ids=None, position_embeddings=None, transaction=tx, commit_row=1)
                losses = []
                for index, row in enumerate(rows):
                    full_ids = torch.tensor([list(range(row))+[32+row]], dtype=torch.long, device=device)
                    expected = reference.reference(full_ids)[0, -1]
                    actual = hidden[index, len(branches[index])-1]
                    torch.testing.assert_close(actual, expected, **tolerance)
                    goal = actual.new_tensor([.1*math.sin(row), -.15*math.cos(row)])
                    coefficient = weights[2 * step + index] / weight_mass
                    losses.append((actual-goal).square().mean() * coefficient)
                    reference_losses.append((expected-goal).square().mean() * coefficient)
                loss = sum(losses)
                actual_loss += float(loss.detach())
                loss.backward()
                if tx is not None:
                    tx.publish()
                    engine.transitions[new] = (base, history_batch(base.token_count, new.token_count))
                    engine.base = new
                finish_phase_events()
                assert (engine.arena.value_arena.data_ptr(), engine.arena.grad_arena.data_ptr()) == cache_pointers
                del hidden, seed, loss
            reference_loss = sum(reference_losses)
            reference_loss.backward()
            assert abs(actual_loss-float(reference_loss.detach())) < (1e-10 if device == "cpu" else 1e-5)
            engine.flush()
            assert not engine._history_inputs and not engine._embedding_states
            assert engine.history_stats["rebuild_tokens"] == 0
            for (name, actual), (_, expected) in zip(target.named_parameters(), reference.named_parameters(), strict=True):
                if actual.requires_grad:
                    assert actual.grad is not None and expected.grad is not None, name
                    torch.testing.assert_close(actual.grad, expected.grad, msg=lambda message, name=name: name+": "+message, **tolerance)
            finish_phase_events()
            assert manager.submitted_bucket_indices == ()
            assert tuple(storage.data_ptr() for storage in pool._slot_storage) == parameter_pointers
        if "linear_attention" in kinds:
            linear_feedback = [mapping for layer, direct, mapping in feedback if direct and kinds[layer] == "linear_attention"]
            assert any(float(item["linear_conv"].abs().sum()) > 0 for item in linear_feedback)
            assert any(float(item["linear_recurrent"].abs().sum()) > 0 for item in linear_feedback)
        top_replay = [mapping for layer, direct, mapping in feedback if not direct and layer == len(kinds)-1]
        if kinds[-1] == "full_attention":
            assert any(all(not torch.count_nonzero(value) for value in item.values()) for item in top_replay)
        return {"maximum_live_cache_leases": maximum_leases, "maximum_segment_output_layers": maximum_output_layers,
                "cache_arena_bytes": engine.arena.allocated_bytes}
    finally:
        engine.close()
        manager.close()
        pool.close()


@pytest.mark.parametrize("kinds", [
    ("full_attention",)*3,
    ("full_attention", "linear_attention", "full_attention"),
])
@pytest.mark.parametrize("resident_layers", [1, 2])
def test_cpu_streamed_cache_four_microbatches_matches_connected_graph(monkeypatch, kinds, resident_layers):
    assert_window(monkeypatch, kinds, resident_layers, "cpu")


@pytest.mark.parametrize("kinds", [("full_attention",)*3,
    ("linear_attention", "full_attention", "linear_attention")])
@pytest.mark.parametrize("empty", [(0, 2), (1, 3)])
def test_pure_history_empty_microbatches_and_final_empty_match_connected_gradients(monkeypatch,kinds,empty):
    weights=tuple(0.0 if step in empty else 1.0 for step in range(4) for _ in range(2))
    assert_window(monkeypatch,kinds,1,"cpu",weights,zero_microbatches=empty)


@pytest.mark.parametrize("kinds", [("full_attention",)*3,
                                    ("full_attention", "linear_attention", "full_attention")])
@pytest.mark.parametrize("resident_layers", [1, 2])
def test_inverse_mass_three_microbatches_and_delayed_vjp_match_connected_graph(monkeypatch, kinds, resident_layers):
    # Global target weights are deliberately highly unequal. The CPU bank's G
    # already contains them; replay must not multiply or normalize them again.
    assert_window(monkeypatch, kinds, resident_layers, "cpu", (.001, 1.504, .002, 2.0, .004, 3.0))


@pytest.mark.parametrize(("resident_layers", "expected_chunks"), [
    pytest.param(3, ((0, 1, 2), (3, 4, 5), (6, 7)), id="R3-short-two-layer-tail"),
    pytest.param(4, ((0, 1, 2, 3), (4, 5, 6, 7)), id="R4-two-complete-hybrid-groups"),
])
def test_cpu_streamed_eight_layer_three_linear_one_full_matches_connected_graph(
        monkeypatch, resident_layers, expected_chunks):
    # Match the production L,L,L,F cadence while keeping every projection 2x2.
    # R3 crosses attention-kind/group boundaries and leaves a short final
    # checkpoint; R4 aligns both groups. The shared float64 oracle checks all
    # trainable gradients over four B2 microbatches and two parameter versions.
    kinds = ("linear_attention",) * 3 + ("full_attention",)
    kinds *= 2
    original_chunks = core.layer_span_chunks
    observed_chunks = []

    def record_chunks(*args, **kwargs):
        chunks = original_chunks(*args, **kwargs)
        observed_chunks.append(tuple(tuple(chunk.layer_indices) for chunk in chunks))
        return chunks

    monkeypatch.setattr(core, "layer_span_chunks", record_chunks)
    result = assert_window(monkeypatch, kinds, resident_layers, "cpu")
    assert observed_chunks and all(chunks == expected_chunks for chunks in observed_chunks)
    assert result["maximum_live_cache_leases"] == resident_layers
    assert result["maximum_segment_output_layers"] == resident_layers


@pytest.mark.parametrize("completion", ["nograd", "backward", "abort"])
def test_segment_cache_drops_layer_state_call_and_seed_cycles_without_gc(completion):
    def completed():
        engine = SimpleNamespace(
            layer_types=("full_attention", "linear_attention"),
            manager=SimpleNamespace(finish_segment_backward=lambda _execution: None))
        mask = torch.ones((2, 3))
        seed = torch.ones((4, 2))
        call = SimpleNamespace(engine=engine, base=None, replay=False, transaction=None,
                               mask=mask, position_embeddings=(mask, mask), seeds={"G": seed})
        cache = streaming._SegmentCache(call, batch_size=2, grad=completion == "backward")
        references = (weakref.ref(cache), weakref.ref(call.mask), weakref.ref(seed))
        if completion == "nograd":
            cache.finish_nograd()
        elif completion == "backward":
            cache.finish_backward()
        else:
            cache.abort()
        assert cache.layers == [] and cache.call is None and cache.engine is None
        assert cache.parameter_execution is None
        return references
    previously_enabled = gc.isenabled()
    gc.disable()
    try:
        references = completed()
        assert all(reference() is None for reference in references)
    finally:
        if previously_enabled:
            gc.enable()


def test_initial_prefill_single_recurrence_captures_complete_linear_state_once(monkeypatch):
    """Model the real GDN update/capture sequence, not an alternate recurrence."""
    patch_tiny_decoder(monkeypatch)
    reference = TinyModel(("linear_attention",), torch.float64)
    _target, engine, manager, pool = tiny_runtime(reference, ("linear_attention",), 1, "cpu")
    calls = {"recurrence": 0, "boundary_capture": 0, "linear_snapshot": 0}
    original_snapshot = CacheAppendTransaction.capture_linear
    def linear_snapshot(transaction, *args, **kwargs):
        calls["linear_snapshot"] += 1
        return original_snapshot(transaction, *args, **kwargs)
    monkeypatch.setattr(CacheAppendTransaction, "capture_linear", linear_snapshot)
    original_capture = streaming._SegmentCache.capture_linear_attention_boundary
    def read_only_capture(cache, **kwargs):
        calls["boundary_capture"] += 1
        return original_capture(cache, **kwargs)
    monkeypatch.setattr(streaming._SegmentCache, "capture_linear_attention_boundary", read_only_capture)
    def run(_model, hidden, *, cache_params, **_kwargs):
        cache = cache_params
        conv = hidden.new_full((int(hidden.shape[0]), 6, 4), 3)
        recurrent = hidden.new_full((int(hidden.shape[0]), 1, 2, 2), 7)
        # This is the production GDN sequencing: writable publishes U,
        # read-only separately computes the requested boundary S, and then
        # the ordinary core always computes its output once.
        if not cache.read_only_training_cache:
            cache.update_conv_state(conv, 0)
        elif cache.boundary_delta_tokens:
            calls["recurrence"] += 1
            cache.capture_linear_attention_boundary(layer_idx=0, conv_states=conv, recurrent_states=recurrent)
        calls["recurrence"] += 1
        if not cache.read_only_training_cache:
            cache.update_recurrent_state(recurrent, 0)
            if cache.initial_prefill:
                assert (0, "linear_conv") not in cache.outputs
                assert (0, "linear_recurrent") not in cache.outputs
        return hidden
    monkeypatch.setattr(core, "run_qwen_window_layers", run)
    try:
        engine.begin_window(0)
        initial = CacheBoundaryId(0, 4, 4, 0)
        engine.prefill(history_batch(0, 4), initial)
        assert calls == {"recurrence": 1, "boundary_capture": 0, "linear_snapshot": 1}
        actual = engine.bank.read_layer(initial, 0)
        torch.testing.assert_close(actual["linear_conv"], torch.full_like(actual["linear_conv"], 3))
        torch.testing.assert_close(actual["linear_recurrent"], torch.full_like(actual["linear_recurrent"], 7))

        # Generic no-grad calls stay read-only unless explicitly marked as
        # the validated initial full-prefix prefill.
        control = CacheBoundaryId(1, 4, 4, 0)
        tx = engine.bank.begin(control)
        with torch.no_grad():
            engine.run_layers(reference.qwen.embed(torch.tensor([[0, 1, 2, 3]])), base=None,
                attention_mask=torch.ones((1, 4), dtype=torch.long), position_ids=None,
                position_embeddings=None, transaction=tx, checkpointed=False)
        tx.publish()
        assert calls == {"recurrence": 3, "boundary_capture": 1, "linear_snapshot": 2}
        expected = engine.bank.read_layer(control, 0)
        for name in actual:
            torch.testing.assert_close(actual[name], expected[name])

        # The real suffix case remains the existing boundary+output path.
        child = CacheBoundaryId(0, 5, 5, 0)
        tx = engine.bank.begin(child, initial)
        with torch.no_grad():
            engine.run_layers(torch.zeros((2, 3, 2), dtype=torch.float64), base=initial,
                attention_mask=torch.ones((2, 3), dtype=torch.long), position_ids=None,
                position_embeddings=None, transaction=tx, commit_row=1, checkpointed=False)
        tx.publish()
        assert calls == {"recurrence": 5, "boundary_capture": 2, "linear_snapshot": 3}
        assert engine.bank.latest_boundary(0, 0) == child
    finally:
        engine.close()
        manager.close()
        pool.close()


@pytest.mark.parametrize("violation", [
    "base", "checkpoint", "batch", "length", "mask", "commit_row", "grad", "parent", "empty",
])
def test_initial_writable_prefill_cannot_be_used_for_suffix_replay_or_partial_prefix(violation):
    # Every invalid path is rejected before touching the model or GPU arena.
    engine = object.__new__(streaming.StreamingCacheRuntime)
    arguments = dict(base=None, attention_mask=torch.ones((1, 4), dtype=torch.long),
        position_ids=None, position_embeddings=None,
        transaction=SimpleNamespace(start=0, end=4, parent=None), commit_row=0,
        checkpointed=False, initial_prefill=True)
    hidden = torch.zeros((1, 4, 2))
    if violation == "base":
        arguments["base"] = CacheBoundaryId(0, 1, 1, 0)
    elif violation == "checkpoint":
        arguments["checkpointed"] = True
    elif violation == "batch":
        hidden = torch.zeros((2, 4, 2))
        arguments["attention_mask"] = torch.ones((2, 4), dtype=torch.long)
    elif violation == "length":
        arguments["transaction"].end = 3
    elif violation == "mask":
        arguments["attention_mask"][0, -1] = 0
    elif violation == "commit_row":
        arguments["commit_row"] = 1
    elif violation == "parent":
        arguments["transaction"].parent = CacheBoundaryId(0, 0, 0, 0)
    elif violation == "empty":
        hidden = torch.zeros((1, 0, 2))
        arguments["transaction"].end = 0
        arguments["attention_mask"] = torch.ones((1, 0), dtype=torch.long)
    with torch.set_grad_enabled(violation == "grad"):
        with pytest.raises(ValueError, match="one complete no-grad history prefix"):
            engine.run_layers(hidden, **arguments)


def record_cpu_checkpoint_hooks(monkeypatch):
    """Wrap the official context, without replacing its pack/unpack behavior."""
    official = torch.autograd.graph.save_on_cpu
    state = {"depth": 0, "packed": [], "unpacked": [], "trace": [], "references": []}
    class RecordingCPU(official):
        def __init__(self, *args, **kwargs):
            assert kwargs.get("pin_memory") is False
            super().__init__(*args, **kwargs)
            pack, unpack = self.pack_hook, self.unpack_hook
            def record_pack(tensor):
                packed = pack(tensor)
                state["packed"].append((tuple(tensor.shape), tensor.dtype, tensor.device, packed[1].device))
                state["references"].append(weakref.ref(packed[1]))
                state["trace"].append("pack")
                assert state["depth"] == 1
                return packed
            def record_unpack(packed):
                restored = unpack(packed)
                state["unpacked"].append((restored.device, packed[0]))
                state["trace"].append("unpack")
                assert restored.device == packed[0]
                return restored
            self.pack_hook, self.unpack_hook = record_pack, record_unpack

        def __enter__(self):
            state["depth"] += 1
            state["trace"].append("enter")
            return super().__enter__()

        def __exit__(self, *args):
            try:
                return super().__exit__(*args)
            finally:
                state["trace"].append("exit")
                state["depth"] -= 1
    monkeypatch.setattr(torch.autograd.graph, "save_on_cpu", RecordingCPU)
    return state


def test_cpu_checkpoint_hooks_pack_only_X_before_apply_returns_and_not_recompute(monkeypatch):
    patch_tiny_decoder(monkeypatch)
    reference = TinyModel(("full_attention", "linear_attention", "full_attention"), torch.float64)
    target, engine, manager, pool = tiny_runtime(reference,
        ("full_attention", "linear_attention", "full_attention"), 1, "cpu")
    hooks = record_cpu_checkpoint_hooks(monkeypatch)
    original_compute = streaming._SegmentCall.compute
    def record_compute(call, hidden, *, grad):
        assert hooks["depth"] == (0 if grad else 1)
        hooks["trace"].append("recompute" if grad else "forward")
        result = original_compute(call, hidden, grad=grad)
        hooks["trace"].append("recompute_return" if grad else "forward_return")
        return result
    monkeypatch.setattr(streaming._SegmentCall, "compute", record_compute)
    try:
        value = torch.randn((2, 3, 2), dtype=torch.float64, requires_grad=True)
        expected_input = value.detach().clone().requires_grad_()
        expected = expected_input
        for layer in reference.qwen.model.language_model.layers:
            expected = layer(expected)
        actual, _unused_seed = engine.run_layers(value, base=None,
            attention_mask=torch.ones((2, 3), dtype=torch.long),
            position_ids=None, position_embeddings=None)
        assert engine.checkpoint_activation_storage == "cpu"
        assert hooks["depth"] == 0
        assert len(hooks["packed"]) == 3 and not hooks["unpacked"]
        assert all(shape == (2, 3, 2) and dtype == torch.float64 and packed_device.type == "cpu"
                   for shape, dtype, _source, packed_device in hooks["packed"])
        # The Function's ctx.save_for_backward is packed after forward has
        # returned but before apply leaves the official context.
        assert hooks["trace"] == [item for _ in range(3)
                                   for item in ("enter", "forward", "forward_return", "pack", "exit")]
        torch.testing.assert_close(actual, expected)
        actual.square().mean().backward()
        expected.square().mean().backward()
        torch.testing.assert_close(value.grad, expected_input.grad)
        assert len(hooks["packed"]) == len(hooks["unpacked"]) == 3
        assert hooks["trace"].count("recompute") == 3
        for (name, actual_param), (_, expected_param) in zip(target.named_parameters(), reference.named_parameters(), strict=True):
            if "adapter" in name:
                torch.testing.assert_close(actual_param.grad, expected_param.grad)
    finally:
        engine.close()
        manager.close()
        pool.close()


def test_cpu_checkpoint_saved_inputs_release_after_backward_without_cyclic_gc(monkeypatch):
    patch_tiny_decoder(monkeypatch)
    hooks = record_cpu_checkpoint_hooks(monkeypatch)
    def completed():
        reference = TinyModel(("full_attention", "linear_attention"), torch.float64)
        _target, engine, manager, pool = tiny_runtime(reference,
            ("full_attention", "linear_attention"), 1, "cpu")
        try:
            value = torch.randn((1, 3, 2), dtype=torch.float64, requires_grad=True)
            output, seed = engine.run_layers(value, base=None,
                attention_mask=torch.ones((1, 3), dtype=torch.long),
                position_ids=None, position_embeddings=None)
            output.square().mean().backward()
            assert len(hooks["references"]) == 2
            del output, seed, value
        finally:
            engine.close()
            manager.close()
            pool.close()
    previously_enabled = gc.isenabled()
    gc.disable()
    try:
        completed()
        assert all(reference() is None for reference in hooks["references"])
    finally:
        if previously_enabled:
            gc.enable()


@pytest.mark.parametrize("resident_layers", [1, 2])
def test_root_trim_waits_for_cpu_pack_and_complete_nested_backward(monkeypatch, resident_layers):
    hooks = record_cpu_checkpoint_hooks(monkeypatch)
    events = []
    finish = streaming._SegmentCache.finish_backward

    def record_finish(cache):
        result = finish(cache)
        hooks["trace"].append("cache_backward_finished")
        return result

    def trim(engine, stage):
        assert hooks["depth"] == 0
        assert not any(engine.arena._leases)
        if stage == "forward":
            assert hooks["trace"][-1] == "exit"
        elif stage == "backward":
            assert hooks["trace"][-1] == "cache_backward_finished"
        else:
            assert stage == "entry"
        events.append(stage)

    monkeypatch.setattr(streaming._SegmentCache, "finish_backward", record_finish)
    monkeypatch.setattr(streaming.StreamingCacheRuntime, "_trim_root_replay_scratch", trim)
    # Connected float64 oracle still checks every parameter/input gradient,
    # fixed cache/weight pointers and two complete accumulation windows.
    assert_window(monkeypatch,
        ("linear_attention", "full_attention", "linear_attention", "full_attention"),
        resident_layers, "cpu")
    segments = math.ceil(4 / resident_layers)
    # All segment inputs already exist at flush entry; the old extra
    # value-only pass must never sneak back in.
    assert events == (["entry"] + ["backward"] * segments) * 2


def test_prefill_replays_segments_without_external_task_state(monkeypatch):
    kinds = ("linear_attention", "linear_attention", "full_attention")
    patch_tiny_decoder(monkeypatch)
    _, engine, manager, pool = tiny_runtime(TinyModel(kinds, torch.float64), kinds, 1, "cpu")
    engine.frozen_compute = SimpleNamespace(close=lambda: None)
    try:
        engine.begin_window(0)
        root = CacheBoundaryId(0, 4, 4, 0)
        engine.prefill(history_batch(0, 4), root)
        assert all(set(vars(item)) == {"layers", "packed", "state"} for item in engine._history_inputs[root])
        engine.flush()
        assert engine.history_stats["segment_vjps"] == 3
        assert not engine._history_inputs and not engine._embedding_states
    finally:
        engine.close()
        manager.close()
        pool.close()


def test_failed_compute_cleanup_does_not_skip_pin_and_cache_cleanup():
    sequence = []

    def fail():
        sequence.append("compute")
        raise RuntimeError("compute cleanup failed")

    engine = object.__new__(streaming.StreamingCacheRuntime)
    engine.closed = False
    engine.frozen_compute = SimpleNamespace(close=fail)
    engine.vision_residency = SimpleNamespace(close=lambda: sequence.append("unregister"))
    engine.activation_depot = SimpleNamespace(close=lambda: sequence.append("depot"))
    engine.bank = SimpleNamespace(release_window=lambda: sequence.append("release"))
    engine.arena = SimpleNamespace(close=lambda force: sequence.append("arena"))
    engine._history_inputs = {1: [None]}
    engine._embedding_states = {1: None}
    engine.transitions = {1: (None, None)}
    with pytest.raises(RuntimeError, match="compute cleanup failed"):
        engine.close()
    assert sequence == ["compute", "unregister", "depot", "release", "arena"]
    assert not engine._history_inputs and not engine._embedding_states and not engine.transitions


@pytest.mark.parametrize("resident_layers", [1, 2])
@pytest.mark.parametrize("use_depot", [False, True])
def test_saved_row_is_owned_and_replay_visits_each_segment_only_once(monkeypatch, resident_layers, use_depot):
    from guipilot.training.activation_depot import ActivationDepot
    kinds = ("linear_attention", "full_attention", "linear_attention")
    patch_tiny_decoder(monkeypatch)
    model, engine, manager, pool = tiny_runtime(TinyModel(kinds, torch.float64), kinds, resident_layers, "cpu")
    if use_depot:
        engine.activation_depot = ActivationDepot("cpu", 0)
    seen = []
    compute = streaming._SegmentCall.compute

    def measured(call, hidden, *, grad):
        if call.segment.layer_indices[0] == 0:
            seen.append((tuple(hidden.shape[:2]), grad, call.replay))
        return compute(call, hidden, grad=grad)

    monkeypatch.setattr(streaming._SegmentCall, "compute", measured)
    try:
        engine.begin_window(0)
        base = CacheBoundaryId(0, 3, 3, 0)
        engine.prefill(history_batch(0, 3), base)
        child = CacheBoundaryId(0, 5, 5, 0)
        tx = engine.bank.begin(child, base)
        data = model.qwen.embed(torch.tensor([[3, 40, 41, 42], [3, 4, 50, 51]]))
        expected = data.detach()[1:2, :2].clone()
        y, _ = engine.run_layers(data, base=base, attention_mask=torch.ones((2, 4), dtype=torch.long),
                                 position_ids=None, position_embeddings=None, transaction=tx, commit_row=1)
        y.square().mean().backward()
        tx.publish()
        engine.transitions[child] = (base, history_batch(3, 5))
        engine.base = child
        with torch.no_grad():
            data.zero_()
        def value(item):
            return engine.activation_depot.unpack(item.packed) if use_depot else item.packed
        torch.testing.assert_close(value(engine._history_inputs[child][0]), expected)
        assert engine.live_history_segments == 2 * math.ceil(len(kinds)/resident_layers)
        for item in engine._history_inputs[child]:
            saved = value(item)
            assert saved.shape == (1, 2, 2) and not saved.requires_grad
            assert saved.untyped_storage().nbytes() == saved.numel() * saved.element_size()
        engine.flush()
        assert seen == [((1, 3), False, False), ((2, 4), False, False),
                        ((2, 4), True, False), ((1, 2), True, True), ((1, 3), True, True)]
        num = math.ceil(len(kinds)/resident_layers)
        assert engine.history_stats == dict(root_tokens=3, delta_tokens=2, saved_bytes=5*2*8*num,
                                            segment_vjps=2*num, rebuild_tokens=0)
        assert not engine._history_inputs
        assert engine.live_history_segments == 0
    finally:
        engine.close()
        manager.close()
        pool.close()


def test_aborted_prefill_drops_partial_depth_and_embedding_checkpoints(monkeypatch):
    kinds = ("linear_attention", "full_attention", "linear_attention")
    patch_tiny_decoder(monkeypatch)
    _, engine, manager, pool = tiny_runtime(TinyModel(kinds, torch.float64), kinds, 1, "cpu")
    original = engine._save_history_input

    def fail_after_pack(transaction, row, hidden, segment):
        original(transaction, row, hidden, segment)
        if segment.layer_indices == (1,):
            raise RuntimeError("injected after pack")

    try:
        monkeypatch.setattr(engine, "_save_history_input", fail_after_pack)
        engine.begin_window(0)
        with pytest.raises(RuntimeError, match="injected after pack"):
            engine.prefill(history_batch(0, 4), CacheBoundaryId(0, 4, 4, 0))
        assert engine.base is None and not engine.transitions
        assert not engine._history_inputs and not engine._embedding_states
        engine.begin_window(1)
        assert engine.history_stats["saved_bytes"] == 0
    finally:
        engine.close()
        manager.close()
        pool.close()


def test_root_trim_reuses_scratch_until_real_pressure(monkeypatch):
    import psutil
    from types import SimpleNamespace
    from contextlib import nullcontext
    gib = 1024 ** 3
    engine = object.__new__(streaming.StreamingCacheRuntime)
    engine.device = torch.device("cuda:0")
    engine.root_replay_memory = {}
    engine.activation_depot = object()
    ram = SimpleNamespace(available=50 * gib)
    mem = {"reserved": 18 * gib, "free": 10 * gib}
    monkeypatch.setattr(torch.cuda, "is_initialized", lambda: True)
    monkeypatch.setattr(torch.cuda, "memory_reserved", lambda device: mem["reserved"])
    monkeypatch.setattr(torch.cuda, "memory_allocated", lambda device: 10 * gib)
    monkeypatch.setattr(torch.cuda, "mem_get_info", lambda device: (mem["free"], 32 * gib))
    monkeypatch.setattr(psutil, "virtual_memory", lambda: ram)
    monkeypatch.setattr(torch.cuda, "device", lambda device: nullcontext())
    monkeypatch.setattr(torch.cuda, "empty_cache", lambda: None)
    engine._trim_root_replay_scratch("entry")
    engine._trim_root_replay_scratch("forward")
    assert list(engine.root_replay_memory) == ["entry"]
    ram.available = 9 * gib
    engine._trim_root_replay_scratch("forward")
    ram.available = 50 * gib
    mem["free"] = gib
    engine._trim_root_replay_scratch("backward")
    mem.update(reserved=26 * gib, free=4 * gib)
    engine._trim_root_replay_scratch("backward")
    assert engine.root_replay_memory["forward"]["count"] == 1
    assert engine.root_replay_memory["backward"]["count"] == 2


def test_root_trim_releases_only_idle_blocks_and_records_real_reserved_bytes(monkeypatch):
    from contextlib import nullcontext
    engine = object.__new__(streaming.StreamingCacheRuntime)
    engine.device = torch.device("cpu")
    engine.root_replay_memory = {}
    monkeypatch.setattr(torch.cuda, "is_initialized", lambda: pytest.fail("CPU must not query CUDA"))
    engine._trim_root_replay_scratch("entry")
    assert engine.root_replay_memory == {}
    engine.device = torch.device("cuda:0")
    monkeypatch.setattr(torch.cuda, "is_initialized", lambda: False)
    engine._trim_root_replay_scratch("entry")
    assert engine.root_replay_memory == {}
    monkeypatch.setattr(torch.cuda, "is_initialized", lambda: True)
    reserved = iter((120, 80, 140, 90))
    calls = []
    monkeypatch.setattr(torch.cuda, "memory_reserved", lambda device: next(reserved))
    monkeypatch.setattr(torch.cuda, "memory_allocated", lambda device: 70)
    monkeypatch.setattr(torch.cuda, "device", lambda device: nullcontext())
    monkeypatch.setattr(torch.cuda, "empty_cache", lambda: calls.append("idle_only"))
    engine._trim_root_replay_scratch("forward")
    engine._trim_root_replay_scratch("forward")
    assert calls == ["idle_only", "idle_only"]
    assert engine.root_replay_memory == {"forward": {
        "count": 2, "reserved_before_max_bytes": 140,
        "reserved_after_max_bytes": 90, "allocated_max_bytes": 70,
        "released_sum_bytes": 90,
    }}


@pytest.mark.skipif(not torch.cuda.is_available(), reason="tiny CUDA streamed-cache controller oracle")
@pytest.mark.parametrize("resident_layers", [1, 2])
def test_cuda_streamed_hybrid_gradients_and_fixed_memory(monkeypatch, resident_layers, record_property):
    result = assert_window(monkeypatch, ("full_attention", "linear_attention", "full_attention"), resident_layers, "cuda")
    for name, value in result.items():
        record_property(name, value)
