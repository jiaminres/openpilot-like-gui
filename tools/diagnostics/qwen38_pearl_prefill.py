"""Controlled local Pearl prefill comparison. --prepare is CPU-only.

Run via python -m tools.diagnostics.qwen38_pearl_prefill. This diagnostic
installs adapters only in the test process, never connects to a pool, and
does not send mouse/keyboard events. The same inference cache is rewound
for every observation. Timings exclude setup and the forced-hit proof check.
"""
from __future__ import annotations

import argparse
from collections import Counter
from contextlib import ExitStack
from dataclasses import replace
import gc
import hashlib
import json
import os
from pathlib import Path
import time
from unittest.mock import patch


ARMS = ("baseline", "text_prl", "vision_text_prl")
FRAME = "23c6da1c1b0dd1da43bddf55bfb53480b8f1508af3cb3804d4b2fb081bfb6f9d"


def order(repeats):
    # Rotate who goes first and reverse pair order to reduce thermal bias.
    for i in range(repeats):
        start = i % len(ARMS)
        direction = 1 if i % 6 < 3 else -1
        yield from (ARMS[(start + j * direction) % 3] for j in range(3))


def deadlines(rows):
    if not rows or any(len(r["arrivals_ms"]) < 9 for r in rows):
        raise ValueError("Need at least nine measured token arrivals")
    return {f"by_{ms}ms": {
        f"token_{i}": sum(r["arrivals_ms"][i-1] <= ms for r in rows) / len(rows)
        for i in (1, 2, 8, 9)} for ms in (250, 320, 500)}


def inventory(model, folded, tokens, grid):
    from torch import nn
    text = [(name, op, tokens, False) for name, op in model.model.language_model.named_modules()
            if isinstance(op, folded)]
    visual = model.model.visual
    merged = grid // visual.spatial_merge_size**2
    vision = [(name, op, merged if name.startswith("merger.") else grid, True)
              for name, op in visual.named_modules()
              if isinstance(op, nn.Linear) and name.startswith(("blocks.", "merger."))]
    if (len(text), len(vision)) != (256, 110):
        raise ValueError(f"Expected 256 language and 110 vision projections, got {len(text)}, {len(vision)}")
    return text + vision


def preflight(args, ab, qa):
    """Verify local artifacts, folded layout, real fused shapes and pinned validators."""
    import torch
    import pearl_gemm as g
    from importlib.metadata import version
    from pearl_gemm._utils._arch import Arch
    from tools.diagnostics.fp8_history_cost import _load_checked
    from tools.diagnostics.pearl_prefill_ops import launch_shape, fixture
    from tools.diagnostics.pearl_prefill_weights import folded_addresses
    from tools.diagnostics.qwen38_w4a8_fusion import fuse_shared_inputs
    if version("quack-kernels") != "0.6.5" or not fixture().mining_job().target:
        raise ValueError("Revalidate folded weights and offline work fixture")
    receipt = json.loads((args.model / "guipilot_download_receipt.json").read_text("utf8"))
    if (receipt["status"], receipt["model_id"], receipt["revision"]) != (
            "complete", ab.entry.MODEL_ID, ab.entry.REVISION):
        raise ValueError("Wrong model revision")
    sample, clips, _, _ = _load_checked(args.sample, args.sample.with_name("history_clips.pt"))
    rotation = torch.load(args.rotation, map_location="cpu", weights_only=True)
    if rotation.dtype != torch.float32 or rotation.shape != (5120, 5120) or not rotation.isfinite().all():
        raise ValueError("Wrong rotation")
    prefix = sample["prefix_len"]
    tokens = sample["input_ids"].size(1) - prefix
    grid = sample["image_grid_thw"].prod().item()
    frame = ab.base.Image.open(sample["metadata"]["current_frame_path"]).convert("RGB")
    if ((prefix, tokens, grid) != (32759, 734, 2880)
            or hashlib.sha256(frame.tobytes()).hexdigest() != FRAME
            or not torch.equal(ab.base.prepare_current_image(ab.base.np.asarray(frame))["image_grid_thw"],
                               sample["image_grid_thw"])):
        raise ValueError("Reference frame or prompt geometry changed")
    _, quant = qa.load_ops()
    rng = torch.Generator().manual_seed(4982)
    n, k = 128, 1024
    raw = torch.randint(256, (n, k//2), generator=rng, dtype=torch.uint8)
    sf = torch.randn((n, k//128), generator=rng).bfloat16()
    a, b = folded_addresses(torch.arange(n)[:, None], torch.arange(0, k, 2)[None, :], k)
    if (not torch.equal(quant.repack_w4a8_weight(raw).flatten()[a], raw)
            or not torch.equal(quant.repack_w4a8_sf(sf, k).flatten()[b[:, ::64]], sf)):
        raise ValueError("Quack layouts changed")
    model, groups = ab.entry.layout(args.model, dry=True)
    for shard, entries in groups.items():
        with ab.entry.safe_open(str(args.model / shard), framework="pt", device="cpu") as source:
            for name, shape, keys in entries:
                if len(keys) == 1:
                    if tuple(source.get_slice(keys[0]).get_shape()) != tuple(shape):
                        raise ValueError(f"Corrupt shard: {name}")
                    continue
                data, scales = (source.get_slice(key).get_shape() for key in keys[:2])
                layer = ab.entry.PackedLinear(torch.empty(data, dtype=torch.int32, device="meta"),
                                              torch.empty(scales, dtype=torch.bfloat16, device="meta"), shape)
                model.set_submodule(name.removesuffix(".weight"), layer.eval(), strict=True)
    fuse_shared_inputs(model)
    ops = inventory(model, ab.entry.PackedLinear, tokens, grid)
    cfg = replace(g.default_mixed_gemm_config(Arch.SM120), ltile_cols=64, tile_k=128)
    qcfg = g.default_noisy_quant_config(Arch.SM120)
    shapes = Counter()
    for label, op, rows, vis in ops:
        n, k = (op.out_features, op.in_features) if vis else (op.packed.size(0), op.packed.size(1)*8)
        dims = launch_shape(rows, n, k, vision=vis)
        if not dims:
            raise ValueError(label)
        g.validate_mixed_gemm_config(*dims, cfg, arch=Arch.SM120)
        if not dims[2] % 512:
            g.validate_noisy_quant_config(dims[0], dims[2], qcfg, Arch.SM120)
        shapes[str(dims)] += 1
    if torch.cuda.is_initialized():
        raise RuntimeError("Preflight must stay CPU-only")
    ab.emit("ready", prefix=prefix, history_images=clips["history_clips"].shape[1],
            current=tokens, shapes=dict(shapes), cuda_initialized=False, rgb=FRAME)

def capture(ab, runner, snapshot, ops, name):
    import torch
    from functools import partial

    active = {i for i, p in enumerate(ops.projections)
              if name == "vision_text_prl" or (name == "text_prl" and not p.vision)}
    ops.enabled = active
    ops.excluded = {i for i, p in enumerate(ops.projections) if not p.usable}

    class Arm(ab.PairedRun):
        # Capture the reset and status check in the graphs too. One D2H read
        # carries both the sampled token and the status (no per-layer sync).
        expect_hit = False

        def _visual(self):
            if active:
                ops.reset()
            super()._visual()

        def _prompt(self):
            logits, token = super()._prompt()
            if active:
                token = token + (ops.bad.any().long() << 32) + (ops.signal.record[0].long() << 33)
            return logits, token

        def image(self, timings):
            value, logits = super().image(timings)
            if self.vision_graph is not None and active:
                if (value >> 32) & 1:
                    raise RuntimeError(f"Activation guard changed on replay: {ops.errors()}")
                if bool(value >> 33) != self.expect_hit:
                    raise RuntimeError("Unexpected candidate status during replay")
                value &= 0xFFFFFFFF
            return value, logits

    arm = Arm.__new__(Arm)
    arm.__dict__.update(runner.__dict__)
    arm.details = dict(runner.details)

    def intercept(index, original, x):
        return ops.apply(index, x, original)

    with ExitStack() as stack:
        for i, p in enumerate(ops.projections):
            stack.enter_context(patch.object(p.op, "forward", partial(intercept, i, p.op.forward)))
        if active:
            # Discover whole-projection fallbacks on either validation frame.
            # Both checks run before timing, including when the image changes.
            original = arm.rgb
            ops.discover = True
            ops.nonfinite.clear()
            try:
                for _ in range(8):
                    before = ops.excluded.copy()
                    for frame in (original, ab.base.np.ascontiguousarray(original[:, ::-1, :])):
                        ops.reset()
                        arm.rgb = frame
                        arm.cache.rewind(snapshot)
                        arm.image({})
                    if before == ops.excluded:
                        break
                else:
                    raise RuntimeError("Projection fallbacks did not stabilize")
            finally:
                ops.discover = False
                arm.rgb = original
        ops.reset()
        arm.cache.rewind(snapshot)
        ops.calls.clear()
        first, ref = arm.image({})
        ref = ref.clone()
        counts = dict(ops.calls)
        used = active - ops.excluded
        if (sum(counts.values()) != len(ops.projections)
                or counts.get("text", 0) + counts.get("vision", 0) != len(used)
                or (active and not counts.get("text")) or (name == ARMS[-1] and not counts.get("vision"))):
            raise RuntimeError(f"Incomplete prefill coverage: {counts}")
        ops.calls.clear()
        ids, _ = arm.sequence(first, 6)
        if ops.calls != Counter(decode=5*256):
            raise RuntimeError(f"Single-row decode did not bypass Pearl: {ops.calls}")
        ab.emit("capture", arm=name, layers=counts, **ab.base.mem())
        arm.capture_prefill(snapshot, ref, ids)
        ops.calls.clear()
        arm.capture_decode(ids[-1])
        if ops.calls != Counter(decode=256):
            raise RuntimeError("Wrong decode graph")
    proof, policy_rejected = None, []
    if used:
        # A published hit need not meet the independent jackpot policy.
        # Isolate a different projection on each trial; timed targets never
        # change and no verifier errors other than that filter are ignored.
        indices = sorted(i for i in used if ops.projections[i].vision == (name == ARMS[-1]))
        for i in indices[:16]:
            try:
                arm.expect_hit = True
                ops.test_target(i, easy=True)
                arm.cache.rewind(snapshot)
                _, scored = arm.image({})
                torch.testing.assert_close(scored, ref, atol=0, rtol=0)
                proof = ops.verify_latched({i})
                if proof:
                    ab.emit("proof_checked", arm=name, policy_rejected=len(policy_rejected), **proof)
                    break
                policy_rejected.append(ops.projections[i].name)
                ab.emit("policy_rejected", arm=name, layer=ops.projections[i].name)
            finally:
                arm.expect_hit = False
                ops.test_target(i, easy=False)
                ops.reset()
        if proof is None:
            raise RuntimeError(f"No admissible local proof for {name}: {policy_rejected}")
    arm.audit = dict(calls=counts, proof=proof, decode_pearl=0, policy_rejected=policy_rejected,
                     nonfinite_fallbacks=[ops.projections[i].name for i in sorted(ops.nonfinite)],
                     excluded=[ops.projections[i].name for i in sorted(active & ops.excluded)])
    return arm


def benchmark(runner, args, *, audit_cls, ab, qa):
    import torch
    from transformers import AutoTokenizer
    from tools.diagnostics.qwen38_mx_attention import KV
    from tools.diagnostics.pearl_prefill_ops import PrefillOps
    from tools.diagnostics.qwen38_attention_ab import score_pair, ARMS as score_keys
    from guipilot.inference.native_action import analyze_native_generated_tokens
    base = ab.base
    if (runner.prefix != 32759 or runner.total-runner.prefix != 734
            or hashlib.sha256(runner.rgb.tobytes()).hexdigest() != FRAME):
        raise RuntimeError("Expected the same warm-history and image as the previous solo run")
    features = runner.live_history.encode()
    ref = runner.sample["history_embeddings"]
    similarity = torch.nn.functional.cosine_similarity(ref.float(), features.float()).mean().item()
    if not similarity > .99:
        raise ValueError("History feature mismatch")
    runner.sample["history_embeddings"] = features
    runner.live_history = None
    runner.cache = base.Cache(runner.text, runner.cache.capacity, kv_factory=lambda cap, dev: KV(cap, dev))
    gc.collect()
    torch.cuda.empty_cache()
    arms = {}
    with qa.select_mma(audit_cls.ops, True):
        runner.history()
        snapshot = runner.cache.snapshot()
        if runner.cache.cursor != runner.prefix or runner.cache.length.item() != runner.prefix:
            raise RuntimeError("Wrong history cursor")
        base.emit("shared_prefix", similarity=similarity, **base.mem())
        items = inventory(runner.model, qa.Folded, runner.total-runner.prefix,
                          runner.sample["image_grid_thw"].prod().item())
        start = base.sync()
        ops = PrefillOps(items)
        base.emit("static_ready", n=len(items), seconds=base.sync()-start, **base.mem())
        for name in ARMS:
            arms[name] = capture(ab, runner, snapshot, ops, name)
            torch.cuda.empty_cache()
    attention = [s.mx_kv.audit for s in runner.cache.layers if hasattr(s, "mx_kv")]
    if len(attention) != 16 or any(not {1, 734, runner.chunk}.issubset(a) for a in attention):
        raise RuntimeError("Incomplete MX attention coverage")
    tokenizer = AutoTokenizer.from_pretrained(args.model, local_files_only=True)
    output, scores, reference, agreement = {}, {}, {}, {}
    targets = runner.targets
    for name, arm in arms.items():
        ids, logits = ab.trajectory(arm, snapshot, args.tokens)
        del logits
        reference[name] = ids
        end = next((i+1 for i, t in enumerate(ids) if t in ab.STOPS), None)
        generated = ids[:end]
        output[name] = dict(stop=end, text=tokenizer.decode(generated, skip_special_tokens=False),
                            valid=analyze_native_generated_tokens(generated, tokenizer)["strict_parse_ok"], ids=ids)
        _, scores[name] = ab.trajectory(arm, snapshot, len(targets), targets)
        if name != ARMS[0]:
            values = score_pair(dict(zip(score_keys, (scores[ARMS[0]], scores[name]))), targets)
            for k, label in zip(score_keys, (ARMS[0], name)):
                values[label] = values.pop(k)
            agreement[name] = values
    del scores
    gc.collect()
    torch.cuda.empty_cache()
    for name, arm in arms.items():
        ab.bench_one(arm, snapshot, reference[name])
    torch.cuda.reset_peak_memory_stats()
    meter = base.DeviceMonitor()
    rows = {key: [] for key in ARMS}
    def limit():
        return meter.nv.nvmlDeviceGetEnforcedPowerLimit(meter.h) / 1000

    burst = []
    try:
        for i, name in enumerate(order(args.repeats)):
            cap = limit()
            row = ab.bench_one(arms[name], snapshot, reference[name])
            row["limit_before_w"], row["limit_after_w"] = cap, limit()
            row["order"] = i
            rows[name].append(row)
            base.emit("timed", arm=name, index=i, ttft=round(row["hot_ms"], 2),
                      decode=round(row["ms_token"], 2), token9=round(row["arrivals_ms"][8], 2))
        # Back-to-back nine-token runs are a compute budget, not an actual
        # game session. Include rewind/housekeeping and do not sleep to pace.
        name = ARMS[-1]
        start = base.sync()
        for i in range(args.repeats):
            before = base.clock()
            cap = limit()
            row = ab.bench_one(arms[name], snapshot, reference[name][:9])
            row["limit_before_w"], row["limit_after_w"] = cap, limit()
            row["cycle_ms"] = 1000*(base.clock()-before)
            burst.append(row)
        rate = len(burst)/(base.sync()-start)
        base.emit("back_to_back", fps=rate, cycle=ab.stats([r["cycle_ms"] for r in burst]))
    finally:
        telemetry = meter.finish()
    summary = {k: dict(ab.summarize(v), deadlines=deadlines(v)) for k, v in rows.items()}
    result = dict(model=ab.entry.MODEL_ID, gpu=torch.cuda.get_device_name(), torch=torch.__version__,
                  triton=ab.triton.__version__, parameters=runner.details, roles=ARMS,
                  fixture="offline V4 fixed synthetic job; timed target=1; no submission",
                  prefix=runner.prefix, additional=runner.total-runner.prefix, token_count=args.tokens,
                  rgb_sha256=FRAME, timestamp=time.time(), history_cosine=similarity,
                  audit={k: arm.audit for k, arm in arms.items()}, attention=attention,
                  verification=output, truth_tokens=targets, agreement=agreement, rows=rows,
                  monitor=telemetry, summary=summary, memory=base.mem(),
                  burst=dict(arm=name, count=len(burst), tokens=9, rows=burst, rate=rate))
    encoded = json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False)
    with args.output.open("x", encoding="utf8") as stream:
        stream.write(encoded)
    base.emit("done", artifact=str(args.output), medians={k: s["hot_ms"]["median"] for k, s in summary.items()})


def run(args, ab, qa):
    import psutil
    from functools import partial
    if any((p.info["name"] or "").lower().startswith("srbminer")
           for p in psutil.process_iter(["name"])):
        raise RuntimeError("Independent SRBMiner still present; refusing to run the isolated test")
    if ab.torch.cuda.get_device_capability() != (12, 0):
        raise RuntimeError("SM120 required")
    args.output.parent.mkdir(exist_ok=True, parents=True)
    trial = partial(benchmark, ab=ab, qa=qa)
    ab.entry.main(benchmark=partial(qa.compare, benchmark=trial),
                  argv=["--model", str(args.model), "--sample", str(args.sample),
                        "--rotation", str(args.rotation), "--output", str(args.output),
                        "--tokens", str(args.tokens), "--repeats", str(args.repeats)])


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--prepare", action="store_true", help="Only CPU checks; mask every CUDA device")
    mode.add_argument("--allow-gpu", action="store_true", help="Explicit opt-in for a standalone run")
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--sample", type=Path, required=True)
    parser.add_argument("--rotation", type=Path, required=True)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--tokens", type=int, default=64)
    parser.add_argument("--repeats", type=int, default=20)
    args = parser.parse_args(argv)
    os.environ.update(CUTE_DSL_ARCH="sm_120a", QUACK_CACHE_ENABLED="0",
                      HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1")
    if args.prepare:
        os.environ.update(CUDA_VISIBLE_DEVICES="-1", PYTORCH_NVML_BASED_CUDA_CHECK="1")
    elif not args.output or args.output.exists():
        parser.error("Choose a new results file")
    from tools.diagnostics import qwen38_mx_ab as ab, qwen38_quack_ab as qa
    from guipilot.quant.pearl_runtime import require_pearl
    require_pearl()
    if args.prepare:
        ab.torch.set_num_threads(6)
        preflight(args, ab, qa)
        return
    run(args, ab, qa)


if __name__ == "__main__":
    main()
