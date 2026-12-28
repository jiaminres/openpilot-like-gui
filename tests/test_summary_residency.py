"""Small CPU replica: switch from a single training slot to full frozen text and back."""
import copy
from contextlib import contextmanager
import json
from types import SimpleNamespace

import pytest
import torch

from guipilot.training import intent_summary
from guipilot.training.summary_decode import summary_decode_scope
from guipilot.training.parameter_residency import ParameterBucketResidentManager
from guipilot.training.parameter_store import CpuMasterParameterStore
from guipilot.training.qwen_lora_resident_training import (
    build_shared_parameter_transfer_pool, derive_layer_resident_schedule,
)
from guipilot.training.schedule import TrainingScheduleConfig
from tests.test_layer_residency_execution import VariableModel, checkpointed_forward


def test_summary_decode_scope_restores_training_even_on_capture_failure():
    freq = torch.ones(4)
    text = SimpleNamespace(training=False, rotary_emb=SimpleNamespace(inv_freq=freq))
    compute = SimpleNamespace(summary_decode=False)
    with torch.enable_grad(), pytest.raises(RuntimeError, match="no-grad"):
        with summary_decode_scope(text, compute, "cpu"):
            pytest.fail("must not enter while computing gradients")
    with torch.no_grad(), pytest.raises(ValueError, match="capture failed"):
        with summary_decode_scope(text, compute, "cpu"):
            assert compute.summary_decode
            raise ValueError("capture failed")
    assert not compute.summary_decode and text.rotary_emb.inv_freq is freq


@pytest.mark.skipif(not torch.cuda.is_available() or torch.cuda.get_device_capability() != (12, 0),
                    reason="summary MXFP8 MMA requires SM120")
@pytest.mark.parametrize("n,k", [(48, 5120), (1024, 5120), (10240, 5120), (5120, 17408)])
def test_summary_projection_uses_unit_mx_and_preserves_w4_scaling(monkeypatch, n, k):
    from guipilot.inference import w4a8_ops
    from guipilot.training.frozen_compute import FrozenCompute

    generator = torch.Generator(device="cuda").manual_seed(120)
    x = torch.randn(1, 1, k, device="cuda", dtype=torch.bfloat16, generator=generator)
    w = torch.randint(-2**31, 2**31, (n, k // 8), device="cuda", dtype=torch.int32, generator=generator)
    scales = torch.rand(n, k // 128, device="cuda", generator=generator).bfloat16()
    scales[0].zero_()
    layer = SimpleNamespace(weight=None, weight_packed=w, weight_scale=scales, bias=None, training=False)
    compute = FrozenCompute("mxfp8")
    text = SimpleNamespace(training=False, rotary_emb=SimpleNamespace(inv_freq=torch.ones(4)))
    original = w4a8_ops.w4a8_linear
    plain, mx = {}, {}
    expected = original(x, w, scales, fast_unpack=True, _debug=plain)
    monkeypatch.setattr(w4a8_ops, "w4a8_linear",
                        lambda *args, **kwargs: original(*args, **kwargs, _debug=mx))
    with torch.no_grad(), summary_decode_scope(text, compute, "cuda"):
        actual = compute.project(layer, x)
    assert not compute.summary_decode
    old, new = (entry["kernel"].asm["ptx"] for entry in (plain, mx))
    instruction = "kind::mxf8f6f4.block_scale.scale_vec::1X.f32.e4m3.e4m3.f32.ue8m0"
    assert instruction not in old and "mma.sync." in old
    assert new.count("mma.sync.") == new.count(instruction) > 0
    torch.testing.assert_close(actual, expected, atol=0, rtol=0)


@pytest.fixture
def pair():
    ref = VariableModel((4, 8, 12, 4))
    target = copy.deepcopy(ref)
    names = [n for n, p in target.named_parameters() if not p.requires_grad]
    store = CpuMasterParameterStore.from_model(ref, dtype=torch.float32, names=names, bucket_by_layer=True)
    schedule = derive_layer_resident_schedule(TrainingScheduleConfig(
        num_layers=4, layer_types=("linear_attention",)*4, max_resident_layers=1), store)
    store.evict_from_model(target, names)
    pool = build_shared_parameter_transfer_pool(target, store, resolved_schedule=schedule,
                                                target_device=torch.device("cpu"))
    manager = ParameterBucketResidentManager(target, schedule, store, device="cpu", parameter_transfer_pool=pool)
    try:
        yield ref, target, manager
    finally:
        manager.close()
        pool.close()


def test_temporary_residency_preserves_live_adapters_and_r1_gradients(pair):
    ref, target, manager = pair
    adapters = [p for p in target.parameters() if p.requires_grad]
    hooks = manager.persistent_hook_count
    value = torch.randn(2, 4)
    with torch.no_grad(), manager.temporary_full_backbone():
        assert not manager.submitted_bucket_indices
        assert all(not p.is_meta for p in target.parameters())
        for _ in range(3):
            torch.testing.assert_close(target(value), ref(value), rtol=0, atol=0)
        with pytest.raises(RuntimeError, match="idle"):
            with manager.temporary_full_backbone():
                pass
        with torch.enable_grad(), pytest.raises(RuntimeError, match="inference-only"):
            target(value)
    assert hooks == manager.persistent_hook_count
    assert manager.free_parameter_transfer_slots == 1
    assert all(target.get_parameter(n).is_meta for n in manager.backbone_store.names)
    assert all(a is b for a, b in zip(adapters, (p for p in target.parameters() if p.requires_grad), strict=True))
    x, y = value.clone().requires_grad_(), value.clone().requires_grad_()
    checkpointed_forward(target, manager, x).sum().backward()
    ref(y).sum().backward()
    torch.testing.assert_close(x.grad, y.grad)
    assert all(p.grad is not None for p in adapters)


def test_partial_load_failure_and_decoder_exception_restore_meta(pair, monkeypatch):
    ref, target, manager = pair
    store = manager.backbone_store
    with pytest.raises(RuntimeError, match="idle"):
        with manager.temporary_full_backbone():
            pass
    with torch.no_grad(), pytest.raises(ValueError, match="decode"):
        with manager.temporary_full_backbone():
            raise ValueError("decode")
    assert not store._materialized_bucket_storages
    original = store.load_to_model

    def partial(model, names, **options):
        original(model, names[:1], **options)
        raise torch.cuda.OutOfMemoryError("probe")

    monkeypatch.setattr(store, "load_to_model", partial)
    with torch.no_grad(), pytest.raises(torch.cuda.OutOfMemoryError):
        with manager.temporary_full_backbone():
            pass
    assert not store._materialized_bucket_storages
    assert all(target.get_parameter(n).is_meta for n in store.names)
    with torch.no_grad(), manager.parameter_execution(range(4), retain_for_backward=False):
        torch.testing.assert_close(target(torch.ones(1,4)), ref(torch.ones(1,4)))


def test_missing_summaries_rebuild_directly_from_one_source_prompt(tmp_path, monkeypatch, caplog):
    from tests.test_intent_memory import planned
    plan = planned(tmp_path, [("a","入场",420),("b","目标",160),("b",None,160),
                              ("b",None,160),("b",None,290),("c","后续",50)])
    runtime = SimpleNamespace(resolved_device=torch.device("cpu"), schedule=SimpleNamespace(max_resident_layers=1))
    cycler = SimpleNamespace(samples=plan, sample_cursor=5)
    events = []
    caplog.set_level("INFO", logger=intent_summary.LOG.name)
    monkeypatch.setattr(intent_summary.LOG, "propagate", True)

    @contextmanager
    def mounted():
        events.append("load")
        yield
        events.append("release")

    def generate(*args, resident):
        assert resident and not torch.is_grad_enabled()
        events.append("decode")
        prompt = plan.memory.tokenizer.decode(args[2])
        payload, _ = json.JSONDecoder().raw_decode(prompt[prompt.index("{"):])
        assert payload["最近归档的子任务意图（按时间顺序，最后一条最新）"] == ["入场", "目标"]
        assert payload["当前子任务意图（已知，单独保留原文）"] == ""
        assert "后续" not in str(payload)
        return "  返回城镇。\r\n检查<装备>。  "

    monkeypatch.setattr(intent_summary, "_load_text_once", lambda stack,*a: (stack.enter_context(mounted()), True)[1])
    monkeypatch.setattr(intent_summary, "generate_summary", generate)
    monkeypatch.setattr(torch.cuda, "memory_allocated", lambda *a: 0)
    monkeypatch.setattr(torch.cuda, "empty_cache", lambda: None)
    metrics = intent_summary.prepare_intent_memory(runtime, cycler)
    assert metrics["intent_summary_generated"] == 1 and "返回城镇" not in str(metrics)
    assert plan.memory.records[plan[5].intent_request.key] == "返回城镇。\r\n检查＜装备＞。"
    assert intent_summary.prepare_intent_memory(runtime, cycler)["intent_summary_generated"] == 0
    plan.memory.restore(plan.memory.checkpoint())
    assert intent_summary.prepare_intent_memory(runtime, cycler)["intent_summary_generated"] == 0
    assert [line for line in caplog.messages if "历史摘要正文" in line] == [
        "历史摘要正文 | 样本 5 | 返回城镇。 检查＜装备＞。"]
    assert "中间摘要" not in caplog.text
    assert events == ["load","decode","release"]


@pytest.mark.parametrize("second_fails", [False, True])
def test_decode_oom_releases_full_weights_before_single_streaming_retry(tmp_path, monkeypatch, second_fails):
    from tests.test_intent_memory import planned
    plan = planned(tmp_path, [("a","入场",420),("b","目标",160),("b",None,160),
                              ("b",None,160),("b",None,290),("c","后续",50)])
    runtime = SimpleNamespace(resolved_device="cpu", schedule=SimpleNamespace(max_resident_layers=1))
    cycler = SimpleNamespace(samples=plan, sample_cursor=5)
    events, prompts = [], []

    @contextmanager
    def mounted():
        events.append("load")
        try:
            yield
        finally:
            events.append("release")

    def generate(runtime, tokenizer, prompt, limit, *, resident=False):
        events.append("full" if resident else "stream")
        prompts.append(prompt)
        if resident or second_fails:
            raise torch.cuda.OutOfMemoryError("probe")
        return "历史"

    monkeypatch.setattr(intent_summary, "_load_text_once", lambda stack,*a: (stack.enter_context(mounted()), True)[1])
    monkeypatch.setattr(intent_summary, "generate_summary", generate)
    monkeypatch.setattr(torch.cuda, "memory_allocated", lambda *a: 0)
    monkeypatch.setattr(torch.cuda, "empty_cache", lambda: events.append("clear"))
    if second_fails:
        with pytest.raises(torch.cuda.OutOfMemoryError, match="probe"):
            intent_summary.prepare_intent_memory(runtime, cycler)
        assert not plan.memory.records
    else:
        metrics = intent_summary.prepare_intent_memory(runtime, cycler)
        assert metrics["intent_summary_generated"] == 1 and not metrics["intent_summary_resident"]
        assert len(plan.memory.records) == 1
        assert plan.memory.generated_count == 1
    assert events == ["load", "full", "release", "clear", "stream"]
    assert len(prompts) == 2 and prompts[0] == prompts[1]
