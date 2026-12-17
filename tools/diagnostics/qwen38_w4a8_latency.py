"""Single RTX 5090 diagnostic: QDA INT4 weights / per-token FP8 activations.

No network, remote model code, LoRA merge, MTP decoding or actuator. The real
vision, history and token tables stay resident. Quantized matrices never have
a second persistent unpacked copy. Shares the FP8 test's timing and cache code.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from tools.diagnostics import qwen38_fp8_latency as base

import torch
from torch import nn
from safetensors import safe_open

BF, emit, mem = base.BF, base.emit, base.mem
MODEL_ID = "qda-lab/QDA-Qwen3.8-27B-W4A8"
REVISION = "adc0ae33c9be69e19ea6f8ab0f9ce45b158bd85e"


class PackedLinear(nn.Module):
    def __init__(self, packed, scales, expected):
        super().__init__()
        n, k = expected
        if not (
            packed.dtype == torch.int32
            and packed.shape == (n, k // 8)
            and scales.shape == (n, k // 128)
            and scales.dtype in (BF, torch.float16, torch.float32)
        ):
            raise ValueError(
                (expected, packed.shape, scales.shape, packed.dtype, scales.dtype)
            )
        self.register_buffer("packed", packed)
        self.register_buffer("scales", scales)
        self.fast_unpack = False
        self.projection_widths = ()

    def forward(self, x):
        from tools.diagnostics.qwen38_w4a8_ops import w4a8_linear

        return w4a8_linear(x, self.packed, self.scales, fast_unpack=self.fast_unpack,
                           projection_widths=self.projection_widths)


def layout(root, dry=False, pilot=False):
    cfg = base.Qwen3_5Config.from_pretrained(root, local_files_only=True)
    qc = cfg.quantization_config
    group = qc["config_groups"]["group_0"]
    w, x = group["weights"], group["input_activations"]
    assert qc["format"] == "pack-quantized"
    assert (w["num_bits"], w["type"], w["symmetric"], w["group_size"]) == (
        4,
        "int",
        True,
        128,
    )
    assert (x["num_bits"], x["type"], x["strategy"], x["dynamic"]) == (
        8,
        "float",
        "token",
        True,
    )
    assert (
        cfg.text_config.num_hidden_layers == 64 and cfg.text_config.hidden_size == 5120
    )
    cfg._attn_implementation = "sdpa"
    if pilot:
        cfg.text_config.num_hidden_layers = 4
        cfg.text_config.layer_types = cfg.text_config.layer_types[:4]
    fused = base.qwen.FusedRMSNormGated
    if dry:
        base.qwen.FusedRMSNormGated = None
    try:
        with torch.device("meta"):
            model = base.qwen.Qwen3_5ForConditionalGeneration(cfg).eval()
    finally:
        base.qwen.FusedRMSNormGated = fused
    index = json.loads((root / "model.safetensors.index.json").read_text("utf8"))[
        "weight_map"
    ]
    groups = {}
    for name, p in model.named_parameters():
        stem = name.removesuffix(".weight")
        if name in index:
            keys = [name]
        else:
            assert name.endswith(".weight")
            keys = [
                stem + suffix
                for suffix in (".weight_packed", ".weight_scale", ".weight_shape")
            ]
        shard = index[keys[0]]
        assert all(index[k] == shard for k in keys)
        assert Path(shard).name == shard and shard.endswith(".safetensors")
        groups.setdefault(shard, []).append((name, p.shape, keys))
    used = {k for rows in groups.values() for _, _, keys in rows for k in keys}
    if not pilot:
        assert all(k.startswith("mtp.") for k in index.keys() - used)
    count = sum(k.endswith(".weight_packed") for k in used)
    emit(
        "layout",
        matrices=count,
        text_layers=len(model.model.language_model.layers),
        tensors=len(used),
        shards=sorted(groups),
    )
    assert count == (25 if pilot else 400)
    return model, groups


def load_weights(root, model, groups):
    for shard, rows in groups.items():
        with safe_open(str(root / shard), framework="pt", device="cpu") as source:
            for name, dims, keys in rows:
                if len(keys) == 1:
                    value = source.get_tensor(name)
                    assert value.shape == dims and value.dtype == BF, (
                        name,
                        value.dtype,
                        value.shape,
                    )
                    parent, attr = name.rsplit(".", 1)
                    setattr(
                        model.get_submodule(parent),
                        attr,
                        nn.Parameter(value.cuda(), requires_grad=False),
                    )
                else:
                    packed, scales, shape = [source.get_tensor(k) for k in keys]
                    assert list(dims) == shape.tolist(), (name, dims, shape.tolist())
                    op = PackedLinear(packed.cuda(), scales.cuda(), dims)
                    model.set_submodule(name.removesuffix(".weight"), op, strict=True)
        emit("weights_loaded", last=shard, **mem())
    cfg = model.config
    model.model.visual.rotary_pos_emb = base.qwen.Qwen3_5VisionRotaryEmbedding(
        cfg.vision_config.hidden_size // cfg.vision_config.num_heads // 2
    ).cuda()
    model.model.language_model.rotary_emb = base.qwen.Qwen3_5TextRotaryEmbedding(
        cfg.text_config
    ).cuda()
    tensors = [*model.parameters(), *model.buffers()]
    if not all(t.is_cuda for t in tensors):
        raise RuntimeError("Model is not fully resident")
    model.eval()
    return sum(t.numel() * t.element_size() for t in tensors) / base.GB


class ResidentHistory:
    def __init__(self, sample_path, rot):
        from tools.diagnostics.fp8_history_cost import _load_checked
        from tools.diagnostics.fp8_gui_sample import _history_modules

        _, packed, checkpoint, gui = _load_checked(
            sample_path, sample_path.with_name("history_clips.pt")
        )
        self.encoder, self.bridge = _history_modules(checkpoint, gui)
        self.clips, self.indices = packed["history_clips"], packed["frame_indices"]
        for module in (self.encoder, self.bridge):
            module.to(device="cuda", dtype=BF).eval()
            assert all(t.is_cuda for t in (*module.parameters(), *module.buffers()))
        self.rot = rot
        emit("resident_history", n=self.clips.size(1), **mem())

    def encode(self):
        ids = self.indices.cuda()
        features = self.encoder(self.clips)
        return (self.bridge(features, frame_indices=ids)[0].float() @ self.rot).to(BF)


def main(*, benchmark=None, argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--sample", type=Path, required=True)
    parser.add_argument("--rotation", type=Path, required=True)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--chunk", type=int, default=1024)
    parser.add_argument("--tokens", type=int, default=64)
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--check-layout", action="store_true")
    parser.add_argument("--no-graph", action="store_true")
    parser.add_argument(
        "--compare-prefill",
        action="store_true",
        help="AB test all three switches on one shared GPU history",
    )
    for name, description in (
        ("fusion", "Pack shared-input projections together before warmup"),
        ("fast-unpack", "Map INT4 to E4M3 via register byte selection"),
        ("prefill-graph", "Capture one image grid and its text prefill"),
    ):
        parser.add_argument(
            "--" + name,
            action=argparse.BooleanOptionalAction,
            default=True,
            help=description,
        )
    parser.add_argument(
        "--pilot",
        action="store_true",
        help="four-layer sanity check only, no timing output",
    )
    parser.add_argument(
        "--pre-encoded",
        action="store_true",
        help="exclude history tower time, use pre-encoded slots",
    )
    args = parser.parse_args(argv)
    if benchmark is not None and (args.pilot or args.compare_prefill or args.check_layout or args.pre_encoded
                                  or args.no_graph or not (args.fusion and args.fast_unpack and args.prefill_graph)):
        parser.error("The paired W4A8 trial needs the full optimized backend with live history")
    if args.no_graph:
        args.prefill_graph = False
    if args.compare_prefill and (
        args.pilot or not (args.prefill_graph and args.fast_unpack and args.fusion)
    ):
        parser.error(
            "--compare-prefill requires a complete run with all optimizations available"
        )
    args.smoke = args.pilot
    args.overlay = False
    args.live_history = not args.pre_encoded
    if args.chunk < 2 or args.tokens < 48 or args.repeats < 1:
        parser.error("invalid test configuration")
    torch.set_num_threads(6)
    sample = torch.load(args.sample, map_location="cpu", weights_only=True)
    if args.check_layout:
        model, _ = layout(args.model, dry=True, pilot=args.pilot)
        pos, delta = model.model.get_rope_index(
            sample["input_ids"],
            mm_token_type_ids=sample["mm_token_type_ids"],
            image_grid_thw=sample["image_grid_thw"],
        )
        assert torch.equal(
            pos[0, 0, : sample["prefix_len"]], torch.arange(sample["prefix_len"])
        )
        emit("positions", delta=delta.item(), shape=list(pos.shape))
        return

    if not args.smoke:
        if not args.output or args.output.exists():
            parser.error("specify a new output file")
        receipt = json.loads(
            (args.model / "guipilot_download_receipt.json").read_text("utf8")
        )
        if (receipt["status"], receipt["model_id"], receipt["revision"]) != (
            "complete",
            MODEL_ID,
            REVISION,
        ):
            parser.error("expected a completed QDA download")
    rot = torch.load(args.rotation, map_location="cpu", weights_only=True)
    assert rot.dtype == torch.float32 and rot.shape == (5120, 5120)
    with torch.inference_mode(), torch.cuda.stream(torch.cuda.Stream()):
        emit("loading", gpu=torch.cuda.get_device_name(), **mem())
        model, groups = layout(args.model, pilot=args.pilot)
        weights_gib = load_weights(args.model, model, groups)
        for module in model.modules():
            if isinstance(module, PackedLinear):
                module.fast_unpack = args.fast_unpack and not args.compare_prefill
        fusion = {}
        if args.fusion and not args.compare_prefill:
            from tools.diagnostics.qwen38_w4a8_fusion import fuse_shared_inputs

            fusion = fuse_shared_inputs(model)
            torch.cuda.empty_cache()
            emit("shared_input_fusion", **fusion, **mem())
        runner_type = base.Run
        if args.prefill_graph:
            from tools.diagnostics.qwen38_prefill_graph import GraphRun

            runner_type = GraphRun
        runner = runner_type(model, sample, args.chunk, args.tokens, False)
        rot = rot.cuda()
        sample["history_embeddings"] = (
            sample["history_embeddings"].float().cuda() @ rot
        ).to(BF)
        sample["history_positions"] = sample["history_positions"].cuda()
        sample["input_ids"] = sample["input_ids"].cuda()
        if args.live_history:
            runner.live_history = ResidentHistory(args.sample, rot)
        runner.details = dict(
            revision=REVISION,
            weights_gib=weights_gib,
            resident=True,
            backend="triton_w4a8",
            compute="int4_g128_fp8_dynamic_token",
            mtp=False,
            external_rotation=True,
            shared_input_fusion=fusion,
            fast_unpack=args.fast_unpack,
            prefill_graph=args.prefill_graph,
        )
        if benchmark is not None:
            benchmark(runner, args)
        elif args.compare_prefill:
            from tools.diagnostics.qwen38_prefill_compare import compare

            compare(runner, args)
        else:
            base.run_bench(model, sample, args, runner=runner)


if __name__ == "__main__":
    main()
