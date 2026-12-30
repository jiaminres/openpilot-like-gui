"""Optional, single-process before-Adam check; no saved weights or gradients."""

from __future__ import annotations

from contextlib import contextmanager, ExitStack
from functools import partial
from unittest.mock import patch
from hashlib import sha256
import json
import os
from time import perf_counter

import torch


def fingerprint(optimizer):
    """All coordinates, including exact zeros. Avoid a second CPU model copy."""
    signatures = {}
    for name, p in optimizer.named_parameters().items():
        if not optimizer.has_gradient(p):
            signatures[name] = None
            continue
        grad = p.grad.detach()
        if grad.device.type != "cpu" or not grad.is_contiguous():
            raise ValueError("replay requires contiguous CPU gradients")
        signatures[name] = sha256(memoryview(grad.flatten().view(torch.uint8).numpy())).hexdigest()
    return signatures


def _differences(reference, params):
    from tools.diagnostics.replay_compare import group
    from collections import defaultdict

    totals = defaultdict(lambda: [0, 0.0, 0.0, 0.0])
    for name, p in params.items():
        if name not in reference:
            continue
        if p.grad is None:
            raise RuntimeError("missing replay gradient")
        key = group(name)
        old = reference[name].flatten()
        new = p.grad.detach().flatten()
        if torch.equal(new, old):
            continue
        totals[key][0] += 1
        for a, b in zip(old.split(1 << 20), new.split(1 << 20), strict=True):
            totals[key][1] += float(a.dot(a))
            totals[key][2] += float(b.dot(b))
            d = b - a
            totals[key][3] += float(d.dot(d))
    return {
        k: dict(
            changed=count,
            rel_changed=(diff / a) ** 0.5 if a else None,
            cosine_changed=(a + b - diff) / (2 * (a * b) ** 0.5) if a * b else None,
        )
        for k, (count, a, b, diff) in totals.items()
    }


def compare_same_weights(
    *,
    model_path,
    schedule,
    total_steps,
    text_pair_cycler,
    metrics_jsonl_path,
    device,
    dtype,
    learning_rate,
    pinned_frozen_parameter_bytes,
    lora_rank,
    lora_recipe,
    native_vision_checkpointing,
    frozen_compute,
    training_mode,
    action_representation,
    **_,
):
    """Independent cache windows sharing one model, one input plan and one kernel cache."""
    from guipilot.training.qwen_lora_resident_training import (
        build_qwen_lora_resident_training_runtime,
        run_qwen_lora_resident_training_loop,
    )
    from guipilot.training.cpu_adamw import CpuAdamWUpdateSummary
    from tools.diagnostics.replay_measure import _tuning_snapshot

    runtime = build_qwen_lora_resident_training_runtime(
        model_path=model_path,
        requested_schedule=schedule,
        device=device,
        dtype=dtype,
        learning_rate=learning_rate,
        lora_rank=lora_rank,
        lora_recipe=lora_recipe,
        native_vision_checkpointing=native_vision_checkpointing,
        frozen_compute=frozen_compute,
        training_mode=training_mode,
        action_representation=action_representation,
        qat_routed_experts=False,
        pinned_frozen_parameter_bytes=pinned_frozen_parameter_bytes,
        max_context_tokens=text_pair_cycler.max_context_tokens,
    )
    optimizer = runtime.resident_optimizer
    checks = []
    # Keep bytewise checks over all gradients, but limit additional host
    # pressure for wide batches. No copies for bit-exact text/vision comparisons.
    wide = text_pair_cycler.micro_batch_size > 8
    reference = {}
    comparisons = []

    def compare(**_):
        checks.append(fingerprint(optimizer))
        if not reference:
            reference.update(
                {
                    name: p.grad.detach().clone()
                    for name, p in optimizer.named_parameters().items()
                    if p.grad is not None and (not wide or name.startswith("memory_encoder."))
                }
            )
            comparisons.append({})
        else:
            comparisons.append(_differences(reference, optimizer.named_parameters()))
        return CpuAdamWUpdateSummary(updated_tensors=0, updated_params=0, step=0)

    cursor = text_pair_cycler.sample_cursor
    folder = metrics_jsonl_path.parent
    try:
        optimizer.step = compare
        if getattr(runtime.streaming_cache, "workspace", None) is None:
            raise ValueError("phase workspace required")
        cpu_rng, gpu_rng = torch.get_rng_state(), torch.cuda.get_rng_state()
        reports = []
        for index, compact in enumerate([False, False, True]):
            text_pair_cycler.seek_sample_cursor(cursor)
            torch.set_rng_state(cpu_rng)
            torch.cuda.set_rng_state(gpu_rng)
            torch.cuda.reset_peak_memory_stats()
            started = perf_counter()
            with _compact(compact), _repeatable():
                result = run_qwen_lora_resident_training_loop(
                    runtime=runtime,
                    steps=total_steps,
                    text_pair_cycler=text_pair_cycler,
                    metrics_jsonl_path=folder / f"trial-{index}.jsonl",
                    profile_enabled=True,
                    profile_steps=total_steps,
                )
            if len(checks) != index + 1 or optimizer.checkpoint_step != 0:
                raise RuntimeError("expected one gradient capture without an Adam update")
            diff = [k for k in checks[0] if checks[-1][k] != checks[0][k]]
            tuning = json.dumps(_tuning_snapshot(), sort_keys=True)
            reports.append(
                dict(
                    compact=compact,
                    loss=result.losses,
                    tensors=len(checks[-1]),
                    changed_outside_history=sum(not name.startswith("memory_encoder.") for name in diff),
                    groups=comparisons[-1],
                    different=len(diff),
                    first_changed=diff[:5],
                    tuning=sha256(tuning.encode()).hexdigest(),
                    seconds=perf_counter() - started,
                )
            )
            print(json.dumps(reports[-1]), flush=True)
        with (folder / "same_weights.json").open("x", encoding="utf-8") as f:
            json.dump(reports, f, indent=2)
    finally:
        runtime.close()


@contextmanager
def _repeatable():
    from guipilot.models import qwen3_5_moe_local as local

    with ExitStack() as stack:
        stack.enter_context(torch.backends.cudnn.flags(enabled=True, deterministic=True, benchmark=False))
        stack.enter_context(
            patch.object(
                local, "flash_attn_varlen_func", partial(local.flash_attn_varlen_func, deterministic=True)
            )
        )
        yield


@contextmanager
def _compact(compact):
    flag = "GUIPILOT_PACK_RIGHT_PADDING"
    old = os.environ.get(flag)
    os.environ[flag] = str(int(compact))
    try:
        yield
    finally:
        if old is None:
            os.environ.pop(flag, None)
        else:
            os.environ[flag] = old
