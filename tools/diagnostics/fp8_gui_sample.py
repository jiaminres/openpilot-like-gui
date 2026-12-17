"""Build a CPU-only real Session prompt for a native Qwen3.8 FP8 speed test.

The official FP8 checkpoint has no GuiPilot history encoder. Load only this
project's history encoder and bridge from a separate joint checkpoint. Do NOT
mix its Qwen parameters or its teacher labels into the timed model's prompt.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
import time

import numpy as np
from PIL import Image
import torch
from safetensors import safe_open

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from guipilot.action_representation import NATIVE_HISTORY_PAD_ID, NATIVE_TEXT_V1
from guipilot.capture.preprocess import rgb_frame_to_qwen_native_image_features
from guipilot.models.gui_tokens import QWEN_IM_END_TOKEN_ID, QWEN_NATIVE_IMAGE_TOKEN_ID


def prepare_current_image(rgb: np.ndarray | Image.Image) -> dict[str, torch.Tensor]:
    """Perform exactly the same patch and grid conversion as the training batch."""
    if isinstance(rgb, Image.Image):
        rgb = np.asarray(rgb if rgb.mode == "RGB" else rgb.convert("RGB"))
    result = rgb_frame_to_qwen_native_image_features(rgb, image_token_id=QWEN_NATIVE_IMAGE_TOKEN_ID)
    return {
        "pixel_values": torch.from_numpy(result.pixel_values),
        "image_grid_thw": torch.from_numpy(result.image_grid_thw).long().view(1, 3),
    }


def _history_modules(checkpoint: Path, gui: dict):
    from guipilot.models.openpilot_like_vision import (
        OpenpilotLikeVisionConfig, OpenpilotLikeVisionEncoder,
        VisualMemoryBridge, VisualMemoryBridgeConfig,
    )

    with torch.device("meta"):
        encoder = OpenpilotLikeVisionEncoder(OpenpilotLikeVisionConfig(**gui["vision"]))
        bridge = VisualMemoryBridge(VisualMemoryBridgeConfig(**gui["bridge"]))
    mapping = json.loads((checkpoint / "model.safetensors.index.json").read_text(encoding="utf-8"))["weight_map"]
    modules = {"memory_encoder": encoder, "memory_bridge": bridge}
    tensors = {prefix: {} for prefix in modules}
    shards = {}
    for name, shard in mapping.items():
        prefix, _, local = name.partition(".")
        if prefix in modules:
            path = (checkpoint / shard).resolve(strict=True)
            if path.parent != checkpoint or path.suffix != ".safetensors":
                raise ValueError("Invalid history weight path")
            shards.setdefault(path, []).append((name, prefix, local))
    for path, entries in shards.items():
        with safe_open(str(path), framework="pt", device="cpu") as handle:
            for name, prefix, local in entries:
                tensors[prefix][local] = handle.get_tensor(name).float()
    for prefix, module in modules.items():
        module.load_state_dict(tensors[prefix], strict=True, assign=True)
        module.eval()
    return encoder, bridge


@torch.inference_mode()
def prepare_batch(session: Path, checkpoint: Path, *, index: int, max_prefix: int):
    """Build the real input tensors and slot map without running the history network."""
    from guipilot.data.session_training import (
        HISTORY_PREFIX_BUDGET, SessionTrainingBuildConfig,
        build_session_training_batch, build_session_training_samples, load_qwen_tokenizer_for_gui,
    )
    from guipilot.training.production_checkpoint import load_checkpoint_action_protocol

    checkpoint = Path(checkpoint).resolve(strict=True)
    session = Path(session).resolve(strict=True)
    training = json.loads((checkpoint / "config.json").read_text(encoding="utf-8"))["guipilot_training"]
    gui = training["gui_config"]
    if training["action_representation"] != NATIVE_TEXT_V1 or training["training_mode"] != "joint":
        raise ValueError("Expected a joint native-text checkpoint")
    if index < 0 or max_prefix < 1:
        raise ValueError("Invalid index or prefix size")
    protocol = load_checkpoint_action_protocol(checkpoint)
    tokenizer = load_qwen_tokenizer_for_gui(checkpoint, action_representation=NATIVE_TEXT_V1)
    cfg = SessionTrainingBuildConfig(
        max_history_prefix_tokens=max_prefix, action_protocol=protocol, training_mode="joint",
        action_representation=NATIVE_TEXT_V1, history_frame_height=2*gui["vision"]["image_height"],
        history_frame_width=2*gui["vision"]["image_width"],
    )
    samples = build_session_training_samples((session,), tokenizer=tokenizer, config=cfg, limit=index+1)
    sample = samples[index]
    prefix_len = sample.continuous_prefix_token_count
    print(f"sample={index} prefix={prefix_len} history_images={sample.history_frame_count}", flush=True)
    batch = build_session_training_batch((sample,), max_context_tokens=max_prefix,
        context_budget_kind=HISTORY_PREFIX_BUDGET, shared_prefix_token_count=0,
        shared_prefix_history_count=0, continuous_segment_id=sample.continuous_segment_id)
    n = int(batch.context_lengths[0])
    ids = batch.input_ids[:, :n].clone()
    types = batch.mm_token_type_ids[:, :n].clone()
    positions = batch.history_memory_mask[0, :n].nonzero().flatten()
    if not 0 < positions.numel() == sample.history_frame_count == batch.history_clips.shape[1]:
        raise ValueError("Missing historical image data")
    if int(positions.max()) >= prefix_len or not torch.all(ids[0, positions] == NATIVE_HISTORY_PAD_ID):
        raise ValueError("Invalid history slot indices")
    if not torch.equal(ids == QWEN_NATIVE_IMAGE_TOKEN_ID, types == 1) or types[:, :prefix_len].any():
        raise ValueError("Misplaced current image")
    if tuple(ids[0].tolist()) != tuple(sample.context_ids) or n != prefix_len + len(sample.current_suffix_ids):
        raise ValueError("Inference prompt should end immediately before the teacher labels")
    image_path = (session / sample.current_image_path).resolve(strict=True)
    with Image.open(image_path) as image:
        rgb = np.asarray(image.convert("RGB"))
    current = prepare_current_image(rgb)
    if not all(torch.equal(value, getattr(batch, key)) for key, value in current.items()):
        raise ValueError("In-memory conversion differs from the production batch")
    return sample, batch, positions, gui


@torch.inference_mode()
def build_sample(session: Path, checkpoint: Path, *, index: int = 334, max_prefix: int = 32768):
    checkpoint = Path(checkpoint).resolve(strict=True)
    session = Path(session).resolve(strict=True)
    sample, batch, positions, gui = prepare_batch(session, checkpoint, index=index, max_prefix=max_prefix)
    prefix_len = sample.continuous_prefix_token_count
    n = int(batch.context_lengths[0])
    ids = batch.input_ids[:, :n].clone()
    types = batch.mm_token_type_ids[:, :n].clone()
    target = tuple(sample.target_ids)
    image_path = (session / sample.current_image_path).resolve(strict=True)
    with Image.open(image_path) as image:
        width, height = image.size
    current = {"pixel_values": batch.pixel_values, "image_grid_thw": batch.image_grid_thw}
    encoder, bridge = _history_modules(checkpoint, gui)
    merged = []
    started = time.perf_counter()
    for first in range(0, positions.numel(), 4):
        clips = batch.history_clips[:, first:first+4]
        enc = encoder(clips)
        merged.append(bridge(enc, frame_indices=batch.frame_indices[:, first:first+4]))
        if first % 32 == 0:
            print(f"history {first+clips.shape[1]}/{positions.numel()} CPU {time.perf_counter()-started:.2f}s",
                  flush=True)
    history = torch.cat(merged, dim=1)[0].contiguous()
    if history.shape != (positions.numel(), gui["bridge"]["qwen_hidden_dim"]) or not torch.isfinite(history).all():
        raise ValueError("Invalid history embeddings")
    metadata = {
        "session_dir": str(session), "history_checkpoint": str(checkpoint), "sample_index": index,
        "source_step": sample.turn.source_step, "recording_segment": sample.turn.recording_segment_index,
        "current_frame_path": str(image_path), "source_width": width, "source_height": height,
        "image_grid_thw": current["image_grid_thw"][0].tolist(),
        "system_tokens": len(sample.base_context_ids), "history_tokens": prefix_len-len(sample.base_context_ids),
        "history_images": positions.numel(), "prefix_len": prefix_len, "prompt_tokens": n,
        "current_image_tokens": int((types == 1).sum()), "current_suffix_tokens": n-prefix_len,
        "target_tokens": len(target), "target_tokens_through_eos": target.index(QWEN_IM_END_TOKEN_ID)+1,
        "target_eos_id": QWEN_IM_END_TOKEN_ID,
        "image_token_id": QWEN_NATIVE_IMAGE_TOKEN_ID, "history_token_id": NATIVE_HISTORY_PAD_ID,
        "history_cpu_encode_s": time.perf_counter()-started,
    }
    return {"input_ids": ids, "mm_token_type_ids": types, "prefix_len": prefix_len,
            "history_positions": positions, "history_embeddings": history,
            "target_ids": torch.tensor([target], dtype=torch.long), "metadata": metadata, **current}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--session", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--index", type=int, default=334)
    parser.add_argument("--max-prefix", type=int, default=32768)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--threads", type=int, default=8)
    args = parser.parse_args()
    torch.set_num_threads(args.threads)
    out = args.out.resolve()
    if out.exists() or any(out.is_relative_to(folder.resolve()) for folder in (args.session, args.checkpoint)):
        parser.error("--out must be a new file outside data and checkpoint directories")
    out.parent.mkdir(parents=True, exist_ok=True)
    sample = build_sample(args.session, args.checkpoint, index=args.index, max_prefix=args.max_prefix)
    with out.open("xb") as stream:
        torch.save(sample, stream)
    print(json.dumps(sample["metadata"], ensure_ascii=False, indent=2), flush=True)


if __name__ == "__main__":
    main()
