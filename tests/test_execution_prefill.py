"""Execution prefill: observations change, committed history does not."""
from concurrent.futures import ThreadPoolExecutor
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from guipilot.capture.preprocess import rgb_frame_to_qwen_native_image_features, rgb_to_yuv420_6ch
from guipilot.inference.prefill_image import CurrentImage, ImageLayout, patch_rows
from guipilot.mission.chat_history import ChatHistory
from guipilot.mission.timeline import Cut
from guipilot.models.qwen3_5_moe_local import GuiPilotQwen3_5MoeModel
from tests.test_mission_runtime import config, example


class Geometry:
    config = SimpleNamespace(vision_config=SimpleNamespace(spatial_merge_size=2))
    get_rope_index = GuiPilotQwen3_5MoeModel.get_rope_index
    get_vision_position_ids = GuiPilotQwen3_5MoeModel.get_vision_position_ids


@pytest.mark.parametrize("hw", [(32, 32), (100, 128), (768, 1344)])
def test_current_image_matches_training_and_replaces_every_pixel(hw):
    cfg = config()
    layout = ImageLayout(Geometry(), cfg.tokenizer, cfg.token_schema, *hw)
    tower = SimpleNamespace(dtype=torch.bfloat16,
                            patch_embed=SimpleNamespace(proj=SimpleNamespace(weight=torch.empty(0))))
    current = CurrentImage(tower, layout)
    rng = np.random.default_rng(27)
    for rgb in (rng.integers(0, 256, (*hw, 3), dtype=np.uint8), np.zeros((*hw, 3), dtype=np.uint8)):
        ref = rgb_frame_to_qwen_native_image_features(rgb)
        current.upload(rgb)
        torch.testing.assert_close(patch_rows(current.pixels, current.lookup),
                                   torch.from_numpy(ref.pixel_values).bfloat16(), rtol=0, atol=0)
        assert tuple(layout.grid[0].tolist()) == tuple(ref.image_grid_thw)
        assert layout.stop - layout.start == ref.image_token_count
    for count in (0, 6, 158, 12):
        ids = torch.tensor([layout.ids + (123,) * count])
        positions, delta = Geometry().get_rope_index(
            ids, (ids == layout.pad).int(), image_grid_thw=layout.grid, attention_mask=torch.ones_like(ids))
        assert torch.equal(layout.extend(ids.shape[1]), positions)
        assert torch.equal(layout.delta, delta)


def test_async_previous_image_owns_snapshot_and_seals_once():
    hist = ChatHistory(config(), SimpleNamespace(training_mode="joint"))
    rgb = np.random.default_rng(41).integers(0, 256, (64, 96, 3), dtype=np.uint8)
    expected = rgb_to_yuv420_6ch(rgb)
    with ThreadPoolExecutor(max_workers=1) as pool:
        hist.observe(rgb, 0, Cut(), encoder=pool)
        rgb.fill(0)
        hist.seal(example().executed_ids)
        hist.seal(example().executed_ids)
    assert len(hist.turns) == 1
    assert np.array_equal(hist.turns[0].clip, expected)
    assert hist._materialize(0)[3].data_ptr() == torch.from_numpy(hist.turns[0].clip).data_ptr()


def tiny_config():
    return SimpleNamespace(
        layer_types=["linear_attention", "full_attention"],
        num_key_value_heads=1, head_dim=2, hidden_size=4, linear_conv_kernel_dim=4,
        linear_num_key_heads=1, linear_key_head_dim=2, linear_num_value_heads=2,
        linear_value_head_dim=2,
    )


def test_live_cache_does_not_advance_over_right_padding():
    from guipilot.inference.prefill_cache import LiveCache, storage_bytes

    cfg = tiny_config()
    cache = LiveCache(cfg, 1536, "cpu", torch.bfloat16, attend=lambda: None)
    tensor_bytes = sum(t.nbytes for pair in (*cache.kv.values(), *cache.saved) for t in pair)
    assert tensor_bytes == storage_bytes(cfg, 1536, torch.bfloat16)
    gen = torch.Generator().manual_seed(1234)
    for n, size in [(31, 32), (1, 32), (33, 48), (17, 128), (744, 768), (896, 896)]:
        cache.set_real_rows(torch.arange(size), torch.tensor(n))
        # Include the unmodified last 4 conv elements from the previous turn.
        mixed = torch.randn((1, 8, size+4), generator=gen)
        assert torch.equal(cache.prefill_conv_window(mixed), mixed[..., n:n+4])
        g, beta = (torch.rand((1, size, 2), generator=gen) for _ in range(2))
        gm, bm = cache.prefill_gates(-g, beta)
        assert torch.equal(gm[:, :n], -g[:, :n]) and torch.equal(bm[:, :n], beta[:, :n])
        assert not gm[:, n:].any() and not bm[:, n:].any()
        state = torch.rand((1, 2), generator=gen)
        assert torch.equal((state * gm[:, n:].exp().prod(1)) + bm[:, n:].sum(1), state)
        cache.clear_real_rows()
        assert cache.conv_indices is None


def test_expired_branch_rejected_and_old_state_restored():
    from guipilot.inference.prefill_cache import LiveCache
    from guipilot.inference.resident_prefill import LiveBranch, ResidentPrefill

    with torch.inference_mode():
        cache = LiveCache(tiny_config(), 65, "cpu", torch.bfloat16, attend=lambda: None)
        cache.cursor = 17
        cache.length.fill_(17)
        for tensor, _ in cache.saved:
            tensor.fill_(3)
        cache.commit()
        branch = LiveBranch(SimpleNamespace(cache=cache), torch.ones(8))
        assert branch(SimpleNamespace(prefix_token_ids=())).numel() == 8
        # Pretend the screenshot branch generated a different conv/recurrent state.
        for tensor, _ in cache.saved:
            tensor.zero_()
        cache.cursor = 49
        cache.length.fill_(49)
        cache.restore(17)
        assert cache.length.item() == 17
        for tensor, _ in cache.saved:
            assert tensor.min().item() == 3
        with pytest.raises(RuntimeError, match="已经失效"):
            branch(SimpleNamespace(prefix_token_ids=(7,)))
        with pytest.raises(ValueError, match="容量"):
            cache.require(49)
        with pytest.raises(RuntimeError, match="Stale"):
            cache.restore(18)
    # In the actual worker, clear() runs OUTSIDE torch.inference_mode().
    ResidentPrefill.invalidate(SimpleNamespace(cache=cache))
    assert not cache.cursor and not cache.committed


def test_cpu_handle_stays_on_reference_path():
    from guipilot.inference.resident_prefill import prepare_execution_prefill
    handle = SimpleNamespace(model=SimpleNamespace(), device="cpu")
    assert not prepare_execution_prefill(handle, None, None)
    assert not hasattr(handle.model, "execution_prefill")


def compare_observations(model, engine, device):
    from dataclasses import replace
    from guipilot.mission.dialogue import Message
    from guipilot.mission.history import History

    cfg = replace(config(device), max_native_new_tokens=64)
    hist = ChatHistory(cfg, model)
    ref = ChatHistory(cfg, model)
    model.execution_prefill = engine
    previous = None
    for h in (hist, ref):
        h.message(Message("user", "向右走"))
    for step, pending in enumerate([0, 6, 158, 12, 24, 2, 36, 0]):
        frame = np.random.default_rng(40 + step).integers(0, 256, (64, 128, 3), dtype=np.uint8)
        cut = Cut(prefix_ids=(357, 20) * (pending // 2))
        for h in (hist, ref):
            if step:
                h.seal(example().executed_ids)
            if step == 3:
                h.message(Message("user", "改为按 X"))
            if step == 5:
                h.configure(replace(cfg, system_prompt="另一套系统"))
            h.observe(frame, step, Cut())
        inner = model.qwen.model
        # Bypass the worker-only optimization to use the old DynamicCache.
        slow = History.provider(ref, model, frame, cut, local_qwen=inner)
        fast = hist.provider(model, frame, cut, local_qwen=inner)
        assert hist.reused == ref.reused
        assert hist.cache.get_seq_length() == ref.cache.get_seq_length() == hist.length
        assert engine.cache.committed == hist.length
        if previous is not None:
            with pytest.raises(RuntimeError, match="已经失效"):
                previous(SimpleNamespace(prefix_token_ids=(357, 20, 99)))
        previous = fast
        for ids in ((), (357,), (357, 20)):
            req = SimpleNamespace(prefix_token_ids=ids)
            a, b = fast(req).float(), slow(req).float()
            assert torch.isfinite(a).all() and a.std() > 1.e-4
            assert torch.nn.functional.cosine_similarity(a, b, dim=0) > .9999
            assert fast.seen == slow.seen == engine.cache.length.item()
            assert fast.cache.committed == hist.length
        for i, layer in enumerate(slow.cache.layers):
            if i in engine.cache.kv:
                for src, dest in zip((layer.keys, layer.values), engine.cache.kv[i], strict=True):
                    torch.testing.assert_close(src.transpose(1, 2), dest[:, :fast.seen], atol=.02, rtol=.02)
            else:
                for field in ("conv_states", "recurrent_states"):
                    torch.testing.assert_close(getattr(layer, field), getattr(engine.cache.layers[i], field),
                                               atol=.02, rtol=.02)
    return hist


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires FlashAttention + FLA")
@pytest.mark.parametrize("joint", (True, False))
@torch.inference_mode()
def test_real_tiny_gpu_execution_graph_matches_dynamic(joint):
    from tests.test_mission_runtime import tiny_execution_model
    from guipilot.inference.resident_prefill import ResidentPrefill

    model, _ = tiny_execution_model(joint)
    cfg = config("cuda")
    layout = ImageLayout(model.qwen.model, cfg.tokenizer, cfg.token_schema, 64, 128)
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        engine = ResidentPrefill(model, layout, limit=1024, decode=64)
        engine.warm(history_sizes=(48,), image_tails=(34, 162))
    stream.synchronize()
    compare_observations(model, engine, "cuda")


@torch.inference_mode()
def test_real_model_cpu_prefill_protocol_with_reference_kernels(monkeypatch):
    """Test glue, slots and cancellation without claiming CPU simulates GPU numerics."""
    from guipilot.models import qwen3_5_moe_local as local
    from guipilot.inference import resident_prefill as prefill
    from tests.test_mission_runtime import tiny_execution_model
    import torch.nn.functional as F

    def attn(q, k, v, *, softmax_scale, causal, **kwargs):
        ratio = q.shape[2] // k.shape[2]
        key, val = (t.repeat_interleave(ratio, dim=2).transpose(1, 2) for t in (k, v))
        mask = torch.ones(q.shape[1], k.shape[1], dtype=torch.bool).tril(k.shape[1] - q.shape[1])
        return F.scaled_dot_product_attention(q.transpose(1, 2), key, val, mask if causal else None,
                                              scale=softmax_scale).transpose(1, 2)

    def append(q, ks, vs, *, k, v, cache_seqlens, **kwargs):
        start = int(cache_seqlens.item())
        end = start + q.shape[1]
        ks[:, start:end].copy_(k)
        vs[:, start:end].copy_(v)
        return attn(q, ks[:, :end], vs[:, :end], **kwargs)

    def convolution(x, weight, **kwargs):
        return F.conv1d(F.pad(x, (weight.shape[-1]-1, 0)), weight[:, None], groups=x.shape[1])

    def update(x, state, weight, bias, activation):
        state.copy_(torch.cat((state[:, :, 1:], x), dim=-1))
        return convolution(state, weight)[:, :, -1:]

    def linear(q, k, v, g, beta, initial_state, **kw):
        state = initial_state
        if state is None:
            state = k.new_zeros(k.shape[0], k.shape[2], k.shape[-1], v.shape[-1])
        out = []
        for i in range(q.shape[1]):
            state = state * g[:, i, :, None, None].exp()
            state += k[:, i, :, :, None] * v[:, i, :, None, :] * beta[:, i, :, None, None]
            out.append((q[:, i, :, None, :] @ state).squeeze(-2))
        return torch.stack(out, dim=1), state

    class Norm(torch.nn.Module):
        def __init__(self, *args, **kwargs):
            super().__init__()

        def forward(self, x, z):
            return F.normalize(x, dim=-1) * F.silu(z)

    monkeypatch.setattr(local, "causal_conv1d_fn", convolution)
    monkeypatch.setattr(local, "causal_conv1d_update", update)
    monkeypatch.setattr(local, "FusedRMSNormGated", Norm)
    monkeypatch.setattr(local, "chunk_gated_delta_rule", linear)
    monkeypatch.setattr(local, "fused_recurrent_gated_delta_rule", linear)
    monkeypatch.setattr(local, "flash_attn_func", attn)
    monkeypatch.setattr(local, "flash_attn_varlen_func",
                        lambda q, k, v, **kw: attn(q[None], k[None], v[None], **kw)[0])
    monkeypatch.setattr(local, "apply_flash_attn_vision_rotary", lambda q, k, *args: (q, k))
    monkeypatch.setattr(prefill, "Graph", lambda fn: fn)
    threads = torch.get_num_threads()
    try:
        torch.set_num_threads(2)
        model, _ = tiny_execution_model(True, "cpu")
        cfg = config()
        layout = ImageLayout(model.qwen.model, cfg.tokenizer, cfg.token_schema, 64, 128)
        engine = prefill.ResidentPrefill(model, layout, limit=2048, decode=64, attend=append)
        engine.warm(history_sizes=(48,), image_tails=(34, 162))
        hist = compare_observations(model, engine, "cpu")
        assert engine.last_sizes[True] == len(layout.ids) + 34

        def cancel():
            raise InterruptedError("pause")

        hist.check = cancel
        frame = np.zeros((64, 128, 3), dtype=np.uint8)
        with pytest.raises(InterruptedError, match="pause"):
            engine.provider(hist, frame, Cut())
        assert hist.cache is engine.prefix is None and engine.cache.cursor == 0
        hist.check = None
        engine.provider(hist, frame, Cut())
        assert not hist.reused and engine.cache.committed == hist.length
        # A changed aspect ratio cannot reuse a graph with the same patch
        # count but a different grid. Dynamic and static caches never mix.
        from guipilot.mission.dialogue import Message
        other = ChatHistory(hist.config, model)
        other.message(Message("user", "新会话"))
        stale = hist.cache
        other.provider(model, frame, Cut(), local_qwen=model.qwen.model)
        assert other.reused == 0 and other.cache is not stale
        hist.provider(model, frame, Cut(), local_qwen=model.qwen.model)
        assert hist.reused == 0
        hist.provider(model, frame.transpose(1, 0, 2), Cut(), local_qwen=model.qwen.model)
        assert engine.prefix is None and not isinstance(hist.cache, prefill.Prefix)
        hist.provider(model, frame, Cut(), local_qwen=model.qwen.model)
        assert hist.reused == 0 and isinstance(hist.cache, prefill.Prefix)
    finally:
        torch.set_num_threads(threads)


def test_warmup_oom_falls_back_but_real_errors_propagate(monkeypatch):
    from guipilot.inference import resident_prefill as prefill

    def fail(error, *_):
        raise error

    monkeypatch.setattr(prefill, "_prepare", fail)
    monkeypatch.setattr(torch.cuda, "empty_cache", lambda: None)
    assert not prefill.prepare_execution_prefill(torch.cuda.OutOfMemoryError(), None, None)
    with pytest.raises(RuntimeError, match="bad model"):
        prefill.prepare_execution_prefill(RuntimeError("bad model"), None, None)
