"""No CUDA context is required to verify the thread-local scheduling contract."""
import threading
import json

import pytest
import torch

from guipilot.training.autograd_memory import training_backward_context, use_calling_thread_backward
from guipilot.training import qwen_streaming_loop as loop
from tests.test_qwen_streaming_loop import Cycler, environment as _loop_fixture


@pytest.mark.parametrize("device,platform,expected", [
    ("cuda", "win32", True), ("cuda:0", "win32", True),
    ("cpu", "win32", False), ("meta", "win32", False),
    ("cuda", "linux", False), ("cuda", "darwin", False),
])
def test_only_windows_cuda_selects_calling_thread(device, platform, expected):
    assert use_calling_thread_backward(device, platform_name=platform) is expected


@pytest.mark.parametrize("initial", [True, False])
def test_scoped_policy_restores_previous_setting_on_success_and_exception(initial):
    with torch.autograd.set_multithreading_enabled(initial):
        with training_backward_context("cuda", platform_name="win32"):
            assert not torch.autograd.is_multithreading_enabled()
        assert torch.autograd.is_multithreading_enabled() is initial
        with pytest.raises(RuntimeError, match="injected"):
            with training_backward_context("cuda", platform_name="win32"):
                assert not torch.autograd.is_multithreading_enabled()
                raise RuntimeError("injected")
        assert torch.autograd.is_multithreading_enabled() is initial


@pytest.mark.parametrize("initial", [True, False])
def test_other_platforms_and_cpu_do_not_override_callers_policy(initial):
    with torch.autograd.set_multithreading_enabled(initial):
        for device, platform in (("cpu", "win32"), ("cuda", "linux")):
            with training_backward_context(device, platform_name=platform):
                assert torch.autograd.is_multithreading_enabled() is initial


def test_nested_backward_keeps_parameter_gradients_and_local_policy():
    seen = []
    caller = threading.get_ident()

    class Recomputed(torch.autograd.Function):
        @staticmethod
        def forward(ctx, value, weight):
            ctx.save_for_backward(value, weight)
            return value*weight

        @staticmethod
        def backward(ctx, feedback):
            seen.append((threading.get_ident(), torch.autograd.is_multithreading_enabled()))
            value, weight = ctx.saved_tensors
            value = value.detach().requires_grad_(True)
            with torch.enable_grad():
                output = value*weight
            torch.autograd.backward(output, feedback)
            return value.grad, None

    value = torch.tensor([2., 3.], requires_grad=True)
    weight = torch.nn.Parameter(torch.tensor([5., 7.]))
    with torch.autograd.set_multithreading_enabled(True):
        with training_backward_context("cuda", platform_name="win32"):
            Recomputed.apply(value, weight).sum().backward()
        assert torch.autograd.is_multithreading_enabled()
    torch.testing.assert_close(value.grad, torch.tensor([5., 7.]))
    torch.testing.assert_close(weight.grad, torch.tensor([2., 3.]))
    assert seen == [(caller, False)]


@pytest.fixture
def loop_environment(monkeypatch):
    return _loop_fixture.__wrapped__(monkeypatch)


@pytest.mark.parametrize("failure", [None, "train", "flush"])
def test_production_loop_scope_includes_history_flush_and_restores_before_save(
        loop_environment, monkeypatch, tmp_path, failure):
    env = loop_environment
    original_train, original_flush = env.core.qwen_train_step_once, env.engine.flush
    calls = []

    def train(**kwargs):
        assert not torch.autograd.is_multithreading_enabled()
        calls.append("train")
        if failure == "train":
            raise RuntimeError("injected train")
        return original_train(**kwargs)

    def flush():
        assert not torch.autograd.is_multithreading_enabled()
        calls.append("history_flush")
        if failure == "flush":
            raise RuntimeError("injected flush")
        return original_flush()

    def saved(_step, _complete):
        assert torch.autograd.is_multithreading_enabled()
        calls.append("save_callback")

    monkeypatch.setattr(env.core, "qwen_train_step_once", train)
    monkeypatch.setattr(env.engine, "flush", flush)
    # Exercise the Windows CUDA policy while keeping all tensor math on CPU.
    monkeypatch.setattr(loop, "training_backward_context", lambda _device:
                        training_backward_context("cuda", platform_name="win32"))
    path = tmp_path/"metrics.jsonl"
    kwargs = dict(runtime=env.runtime, steps=4, text_pair_cycler=Cycler([0]*4, [2]*4),
                  metrics_jsonl_path=path, on_step_complete=saved)
    with torch.autograd.set_multithreading_enabled(True):
        if failure:
            with pytest.raises(RuntimeError, match=f"injected {failure}"):
                loop.run_qwen_streaming_training_loop(**kwargs)
        else:
            loop.run_qwen_streaming_training_loop(**kwargs)
            records = [json.loads(line) for line in path.read_text().splitlines()]
            assert len(records) == 4
            assert all(row["metrics"]["autograd_multithreading_enabled_for_backward"] is False
                       for row in records)
            assert calls.count("train") == 4 and calls.count("history_flush") == 1
        assert torch.autograd.is_multithreading_enabled()


@pytest.mark.parametrize("supervised", [True, False])
def test_idle_device_cache_is_released_before_history_recompute_not_only_after_update(
        loop_environment, monkeypatch, tmp_path, supervised):
    env = loop_environment
    order = []
    original_flush = env.engine.flush

    def trim(_device):
        order.append("trim")
        return {"cuda_reserved_before_window_release": 32,
                "cuda_reserved_after_window_release": 16}

    def flush():
        assert order and order[-1] == "trim"
        order.append("history_recompute")
        return original_flush()

    monkeypatch.setattr(loop, "_release_idle_device_cache", trim)
    monkeypatch.setattr(env.engine, "flush", flush)
    path = tmp_path/"metrics.jsonl"
    loop.run_qwen_streaming_training_loop(
        runtime=env.runtime, steps=4, text_pair_cycler=Cycler([0]*4, [2 if supervised else 0]*4),
        metrics_jsonl_path=path)
    records = [json.loads(line) for line in path.read_text().splitlines()]
    if supervised:
        assert order == ["trim", "trim", "history_recompute", "trim"]
        assert records[0]["metrics"]["cuda_reserved_after_prefill_trim"] == 16
        assert records[-1]["metrics"]["cuda_reserved_before_prefix_vjp_trim"] == 32
        assert records[-1]["metrics"]["cuda_reserved_after_prefix_vjp_trim"] == 16
    else:
        assert order == ["trim", "trim"]  # Root scratch and window end, no fake VJP.
        assert "cuda_reserved_before_prefix_vjp_trim" not in records[-1]["metrics"]


@pytest.mark.skipif(not torch.cuda.is_available(), reason="tiny CUDA idle-cache trim contract")
@pytest.mark.parametrize("phase_trim", [False, True])
def test_cuda_idle_trim_preserves_live_parameters_cache_gradients_and_transfer(phase_trim):
    from guipilot.training.layer_cache_arena import LayerCacheArena
    from tests.test_layer_cache_arena import full_values, layout, load

    arena = LayerCacheArena(layout(), device="cuda")
    permanent = torch.arange(1024, device="cuda", dtype=torch.float32)
    parameter_pointer = permanent.data_ptr()
    lease = load(arena)
    arena.wait_ready(lease)
    values = lease.values
    pointers = {key: value.data_ptr() for key, value in values.items()}
    unused = torch.empty(2*1024*1024, device="cuda")
    del unused
    if phase_trim:
        from guipilot.training.qwen_lora_resident_training import release_idle_training_phase_cache
        def trim():
            return release_idle_training_phase_cache(torch.device("cuda"), minimum_idle_bytes=1)
    else:
        def trim():
            return loop._release_idle_device_cache(torch.device("cuda"))
    released = trim()
    if phase_trim:
        assert released["reserved_after"] <= released["reserved_before"]
    else:
        assert released["cuda_reserved_after_window_release"] <= released["cuda_reserved_before_window_release"]
    assert permanent.data_ptr() == parameter_pointer
    assert pointers == {key: value.data_ptr() for key, value in lease.values.items()}
    torch.testing.assert_close(permanent.cpu(), torch.arange(1024, dtype=torch.float32))
    sum(value.square().sum() for value in values.values()).backward()
    transfer = arena.offload_gradients(lease)
    # Public trim must not drop the live arena or any in-flight DMA readers.
    trim()
    feedback = transfer.wait()
    for key, source in full_values().items():
        torch.testing.assert_close(feedback[key], 2*source)
    arena.release(lease)
    arena.close()


@pytest.mark.parametrize("supervised", [True, False])
def test_cuda_microbatch_idle_release_keeps_accumulated_feedback_and_skips_NoLoss(
        loop_environment, monkeypatch, tmp_path, supervised):
    env = loop_environment
    env.runtime.resolved_device = torch.device("cuda")
    releases = []

    def trim(_device):
        assert env.engine.bank.active is None  # History publication already finished.
        releases.append(env.engine.bank.total_bytes)
        return {"cuda_reserved_before_window_release": 32,
                "cuda_reserved_after_window_release": 16}

    monkeypatch.setattr(loop, "_release_idle_device_cache", trim)
    path = tmp_path/"metrics.jsonl"
    # The actual core/cache and tensor math remain CPU fakes; no CUDA context.
    loop.run_qwen_streaming_training_loop(
        runtime=env.runtime, steps=4, text_pair_cycler=Cycler([0]*4, [2 if supervised else 0]*4),
        metrics_jsonl_path=path)
    records = [json.loads(line) for line in path.read_text().splitlines()]
    if supervised:
        assert len(releases) == 6  # Prefill, three microsteps, pre-VJP, window end.
        assert all(size > 0 for size in releases[:-1]) and releases[-1] == 0
        assert all(row["metrics"]["cuda_reserved_after_microbatch_trim"] == 16 for row in records[:-1])
        assert "cuda_reserved_after_microbatch_trim" not in records[-1]["metrics"]
        assert env.optimizer.updates == 1 and len(env.engine.flushes) == 1
    else:
        assert len(releases) == 2 and releases[0] > 0 and releases[1] == 0
        assert all("cuda_reserved_after_microbatch_trim" not in row["metrics"] for row in records)
        assert env.optimizer.updates == 0 and not env.engine.flushes
