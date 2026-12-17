"""Standalone GuiPilot history-encoder cost, independent of the FP8 backbone.

First call --sample .../sample.pt --prepare with CUDA_VISIBLE_DEVICES=-1.
Then call --sample .../sample.pt --out .../history_cost.json on the GPU.
No screenshots, keyboard/mouse input, tokenizer downloads or Qwen weights.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path
import statistics
import sys
import time

import numpy as np
from PIL import Image
import torch

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from tools.diagnostics.fp8_gui_sample import _history_modules, prepare_batch
from guipilot.capture.preprocess import rgb_to_yuv420_6ch


def _sha256(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def _summary(values):
    return dict(n=len(values), median_ms=statistics.median(values),
                p95_ms=sorted(values)[math.ceil(.95*len(values))-1],
                total_ms=sum(values), samples_ms=values)


def _read(path):
    return torch.load(path, weights_only=True, map_location="cpu")


def _elapsed(start):
    return (time.perf_counter() - start) * 1000


@torch.inference_mode()
def prepare_history(sample_path: Path, clips_path: Path):
    """First check full model inputs, then benchmark preprocessing from memory.

    No network is run. The reference batch contains real YUV frames; the
    per-frame conversion below must reproduce all bytes before publication.
    """
    from guipilot.data.session_training import history_visual_entries_from_offset

    if clips_path.exists():
        raise FileExistsError(f"Refusing to overwrite {clips_path}")
    sample_id = _sha256(sample_path)
    data = _read(sample_path)
    info = data["metadata"]
    started = time.perf_counter()
    sample, batch, positions, gui = prepare_batch(Path(info["session_dir"]), Path(info["history_checkpoint"]),
                                                 index=info["sample_index"], max_prefix=32768)
    batch_ms = _elapsed(started)
    n = int(batch.context_lengths[0])
    prefix = sample.continuous_prefix_token_count
    if (n != info["prompt_tokens"] or prefix != data["prefix_len"]
            or sample.turn.source_step != info["source_step"]
            or not torch.equal(data["input_ids"], batch.input_ids[:, :n])
            or not torch.equal(data["mm_token_type_ids"], batch.mm_token_type_ids[:, :n])
            or not torch.equal(data["history_positions"], positions)
            or not torch.equal(data["target_ids"], torch.tensor([sample.target_ids]))
            or not torch.equal(data["pixel_values"], batch.pixel_values)
            or not torch.equal(data["image_grid_thw"], batch.image_grid_thw)):
        raise ValueError("Regenerated sample differs from FP8 benchmark prompt")
    entries = history_visual_entries_from_offset(sample.history_state, 0)
    clips, indices = batch.history_clips, batch.frame_indices
    if not (len(entries) == positions.numel() == data["history_embeddings"].shape[0] == clips.shape[1]):
        raise ValueError("Different history lengths")
    print(f"Verified {n} prompt IDs, current pixels and {len(entries)} history slots", flush=True)
    rgb_decode, resize, to_yuv = [], [], []
    arrays = []
    for index, entry in enumerate(entries):
        assert entry.frame_index == int(indices[0, index])
        start = time.perf_counter()
        with Image.open(sample.turn.session_dir / entry.frame_pair[0]) as picture:
            rgb = picture.convert("RGB")
        rgb_decode.append(_elapsed(start))
        start = time.perf_counter()
        frame = np.asarray(rgb.resize((sample.history_frame_width, sample.history_frame_height),
                                      resample=Image.Resampling.BICUBIC), dtype=np.uint8)
        resize.append(_elapsed(start))
        start = time.perf_counter()
        arrays.append(rgb_to_yuv420_6ch(frame))
        to_yuv.append(_elapsed(start))
    start = time.perf_counter()
    packed = torch.from_numpy(np.stack(arrays)).unsqueeze(0)
    stack_ms = _elapsed(start)
    if not torch.equal(clips, packed) or _sha256(sample_path) != sample_id:
        raise ValueError("Preprocessing changed, or sample replaced during extraction")
    metadata = dict(
        sample_sha256=sample_id, source_step=sample.turn.source_step,
        prefix_tokens=prefix, history_frames=len(entries), dtype=str(clips.dtype),
        shape=list(clips.shape), bytes=clips.numel()*clips.element_size(),
        threads=torch.get_num_threads(), chunk=gui["vision"]["training_clip_chunk_size"],
        build_batch_including_tokenizer_ms=batch_ms, source_png_read_decode=_summary(rgb_decode),
        ram_rgb_resize=_summary(resize), ram_rgb_to_yuv420=_summary(to_yuv),
        ram_frame_resize_and_yuv420=_summary([x+y for x, y in zip(resize, to_yuv, strict=True)]),
        full_stack_ms=stack_ms, ram_all_resize_yuv_stack_ms=sum(resize) + sum(to_yuv) + stack_ms,
    )
    with clips_path.open("xb") as stream:
        torch.save(dict(history_clips=clips, frame_indices=indices, history_positions=positions,
                        metadata=metadata), stream)
    print(json.dumps({k: v if not isinstance(v, dict) else v["median_ms"] for k, v in metadata.items()}),
          flush=True)


def _load_checked(sample_path, clips_path):
    data = _read(sample_path)
    packed = _read(clips_path)
    meta = packed["metadata"]
    info = data["metadata"]
    checkpoint = Path(info["history_checkpoint"]).resolve(strict=True)
    gui = json.loads((checkpoint / "config.json").read_text(encoding="utf-8"))["guipilot_training"]["gui_config"]
    vision = gui["vision"]
    n = info["history_images"]
    clips = packed["history_clips"]
    positions = packed["history_positions"]
    indices = packed["frame_indices"]
    if (meta["sample_sha256"] != _sha256(sample_path)
            or meta["source_step"] != info["source_step"] or meta["prefix_tokens"] != data["prefix_len"]
            or meta["history_frames"] != n or meta["chunk"] != vision["training_clip_chunk_size"]
            or n < 1 or positions.shape != (n,) or not torch.equal(positions, data["history_positions"])
            or int(positions.min()) < 0 or int(positions.max()) >= data["prefix_len"]
            or not (data["input_ids"][0, positions] == info["history_token_id"]).all()
            or clips.dtype != torch.uint8 or indices.shape != (1, n)
            or clips.shape != (1, n, vision["input_channels"], vision["image_height"], vision["image_width"])
            or data["history_embeddings"].shape != (n, gui["bridge"]["qwen_hidden_dim"])
            or not torch.isfinite(data["history_embeddings"]).all()):
        raise ValueError("History pixels, model config or prompt no longer match")
    return data, packed, checkpoint, gui


def _measure(encoder, bridge, pixels, indices, reference, repeats):
    """CUDA events measure stream intervals, not sums of kernel runtimes."""
    device = encoder.stem.weight.device
    start, middle, end = (torch.cuda.Event(enable_timing=True) for _ in range(3))
    wall, encoding, projecting, stream = [], [], [], []
    for i in range(-2 if pixels.shape[1] == 1 else -1, repeats):
        torch.cuda.synchronize(device)
        if i == 0:
            torch.cuda.reset_peak_memory_stats(device)
        before = time.perf_counter()
        start.record()
        frame_ids = indices.to(device)
        features = encoder(pixels)  # production path copies each CPU chunk inside the encoder
        middle.record()
        result = bridge(features, frame_indices=frame_ids)
        end.record()
        torch.cuda.synchronize(device)
        if i >= 0:
            wall.append(_elapsed(before))
            encoding.append(start.elapsed_time(middle))
            projecting.append(middle.elapsed_time(end))
            stream.append(start.elapsed_time(end))
        del features, frame_ids
        if i != repeats - 1:
            del result
    peak = torch.cuda.max_memory_allocated(device)
    output = result[0].float().cpu()
    if output.shape != reference.shape or not torch.isfinite(output).all():
        raise ValueError("Invalid history embeddings")
    cosine = torch.nn.functional.cosine_similarity(output, reference, dim=-1)
    return dict(wall=_summary(wall), encoder_stream=_summary(encoding), bridge_stream=_summary(projecting),
                total_stream=_summary(stream), peak_allocated_mib=peak / 2**20,
                fp32_cpu_cosine_mean=cosine.mean().item(), fp32_cpu_cosine_min=cosine.min().item())


@torch.inference_mode()
def benchmark(data, packed, checkpoint, gui, single_repeats, full_repeats):
    if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
        raise RuntimeError("CUDA GPU with BF16 support required")
    device = torch.device("cuda", torch.cuda.current_device())
    encoder, bridge = _history_modules(checkpoint, gui)
    for module in (encoder, bridge):
        module.to(device=device, dtype=torch.bfloat16)
    meta = packed["metadata"]
    cpu = {k: {a: b for a, b in v.items() if a != "samples_ms"} if isinstance(v, dict) else v
           for k, v in meta.items()}
    report = dict(gpu=torch.cuda.get_device_name(device), pytorch=str(torch.__version__),
                  history_only=True, precision="bfloat16", history_checkpoint=str(checkpoint),
                  model_allocated_mib=torch.cuda.memory_allocated(device) / 2**20,
                  preprocessing=cpu, cases={})
    for name, count, repeats in (("single", 1, single_repeats), ("full", meta["history_frames"], full_repeats)):
        clips = packed["history_clips"][:, -count:]
        indices = packed["frame_indices"][:, -count:]
        reference = data["history_embeddings"][-count:]
        for source in ("cpu", "cuda"):
            key = f"{name}_{source}"
            # cuda is a control only. Actual inference keeps the full history in host RAM.
            pixels, ids = clips.to(source), indices.to(source)
            metrics = _measure(encoder, bridge, pixels, ids, reference, repeats)
            del pixels, ids
            report["cases"][key] = dict(frames=count, **metrics)
            print(f"{key} n={repeats} wall median={metrics['wall']['median_ms']:.3f} ms "
                  f"p95={metrics['wall']['p95_ms']:.3f} ms cosine={metrics['fp32_cpu_cosine_mean']:.6f}",
                  flush=True)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sample", type=Path, required=True)
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument("--prepare", action="store_true")
    modes.add_argument("--check-only", action="store_true")
    parser.add_argument("--single-repeats", type=int, default=20)
    parser.add_argument("--full-repeats", type=int, default=3)
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    torch.set_num_threads(8)
    sample = args.sample.resolve(strict=True)
    clips = sample.with_name("history_clips.pt")
    if args.out is not None and (args.prepare or args.check_only):
        parser.error("--out is only for GPU runs")
    if args.prepare:
        prepare_history(sample, clips)
        return
    if min(args.single_repeats, args.full_repeats) < 1:
        parser.error("Each timing needs at least one repeat")
    data, packed, checkpoint, gui = _load_checked(sample, clips)
    if args.check_only:
        print(f"Verified {packed['metadata']['history_frames']} history frames; no GPU requested")
        return
    if args.out is not None:
        out = args.out.resolve()
        if out.exists() or out.is_relative_to(checkpoint) or out.is_relative_to(Path(data["metadata"]["session_dir"])):
            parser.error("--out must be a new file outside data and checkpoint directories")
        out.parent.mkdir(parents=True, exist_ok=True)
    report = benchmark(data, packed, checkpoint, gui, args.single_repeats, args.full_repeats)
    payload = json.dumps(report, indent=2, ensure_ascii=False, allow_nan=False)
    if args.out is None:
        print(payload)
    else:
        with out.open("x", encoding="utf-8") as stream:
            stream.write(payload)
        print(out)


if __name__ == "__main__":
    main()
