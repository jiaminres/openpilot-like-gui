from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

import numpy as np
import torch

from guipilot.actions.parser import parse_gui_action_tokens
from guipilot.data.text_pair import (
  GuiTextPairBatch,
  GuiTextPairSample,
  SequencePackingConfig,
  TextPairBatchPlanItem,
  build_text_pair_batch,
)
from guipilot.inference.prompt import GuiPrompt, GuiVisualMemorySlot, build_gui_prompt
from guipilot.models.gui_tokens import GUI_BASE_TOKEN_ID, GUI_TOKEN_COUNT


@dataclass(frozen=True, slots=True)
class GuiActionSupervisedSample:
  prompt: GuiPrompt
  target_action_ids: tuple[int, ...]
  visual_memory_paths: tuple[str, ...] = ()
  native_current_image_path: str = ""
  native_image_token_id: int | None = None

  @classmethod
  def from_sequences(
    cls,
    *,
    task_token_ids: Sequence[int],
    target_action_ids: Sequence[int],
    visual_memory_slots: Sequence[GuiVisualMemorySlot] = (),
    visual_memory_paths: Sequence[str] = (),
    action_history_token_ids: Sequence[int] = (),
    current_image_token_ids: Sequence[int] = (),
    include_current_image_block: bool = False,
    native_current_image_path: str = "",
    native_image_token_id: int | None = None,
  ) -> "GuiActionSupervisedSample":
    target = _validate_gui_action_token_ids(target_action_ids, field_name="target_action_ids")
    parsed = parse_gui_action_tokens(target, strict=True)
    if not parsed.stopped_by_action_end:
      raise ValueError("target_action_ids must include <|gui_action_end|>")
    if len(visual_memory_paths) not in (0, len(visual_memory_slots)):
      raise ValueError("visual_memory_paths length must match visual_memory_slots when provided")
    native_path = str(native_current_image_path or "")
    if native_path and native_image_token_id is None:
      raise ValueError("native_image_token_id is required when native_current_image_path is provided")
    if not native_path and native_image_token_id is not None:
      raise ValueError("native_current_image_path is required when native_image_token_id is provided")
    if native_image_token_id is not None:
      if isinstance(native_image_token_id, bool) or not isinstance(native_image_token_id, int) or native_image_token_id < 0:
        raise ValueError("native_image_token_id must be a non-negative integer")

    prompt = build_gui_prompt(
      task_token_ids=task_token_ids,
      visual_memory_slots=visual_memory_slots,
      action_history_token_ids=action_history_token_ids,
      current_image_token_ids=current_image_token_ids,
      include_current_image_block=include_current_image_block,
    )
    return cls(
      prompt=prompt,
      target_action_ids=target,
      visual_memory_paths=tuple(str(path) for path in visual_memory_paths),
      native_current_image_path=native_path,
      native_image_token_id=None if native_image_token_id is None else int(native_image_token_id),
    )

  def to_text_pair_sample(self) -> GuiTextPairSample:
    return GuiTextPairSample.from_sequences(
      context_ids=self.prompt.token_ids,
      target_ids=self.target_action_ids,
    )


@dataclass(frozen=True, slots=True)
class GuiActionBatchCycler:
  samples: tuple[GuiActionSupervisedSample, ...]
  root: Path
  config: SequencePackingConfig
  plan: tuple[TextPairBatchPlanItem, ...]

  @classmethod
  def from_samples(
    cls,
    samples: Sequence[GuiActionSupervisedSample],
    *,
    root: str | Path,
    config: SequencePackingConfig = SequencePackingConfig(),
  ) -> "GuiActionBatchCycler":
    config.validate()
    if not samples:
      raise ValueError("samples cannot be empty")
    immutable_samples = tuple(samples)
    plan: list[TextPairBatchPlanItem] = []
    for sample_index, sample in enumerate(immutable_samples):
      for chunk_start in range(0, len(sample.target_action_ids), config.max_target_loss_tokens):
        plan.append(TextPairBatchPlanItem(sample_index=sample_index, target_chunk_start=chunk_start))
    if not plan:
      raise ValueError("samples produce no target chunks")
    return cls(samples=immutable_samples, root=Path(root), config=config, plan=tuple(plan))

  def batch_for_step(self, step: int) -> GuiTextPairBatch:
    if step < 0:
      raise ValueError("step cannot be negative")
    selected = [
      self.plan[(step * self.config.micro_batch_size + offset) % len(self.plan)]
      for offset in range(self.config.micro_batch_size)
    ]
    selected_samples = [self.samples[item.sample_index] for item in selected]
    batch = build_text_pair_batch(
      [sample.to_text_pair_sample() for sample in selected_samples],
      self.config,
      target_chunk_starts=[item.target_chunk_start for item in selected],
    )
    history_clips, frame_indices, dt_buckets = self._build_visual_memory_tensors(selected_samples)
    pixel_values, image_grid_thw, mm_token_type_ids = self._build_native_current_image_tensors(selected_samples, batch.input_ids)
    return GuiTextPairBatch(
      input_ids=batch.input_ids,
      labels=batch.labels,
      attention_mask=batch.attention_mask,
      context_lengths=batch.context_lengths,
      target_lengths=batch.target_lengths,
      target_chunk_starts=batch.target_chunk_starts,
      history_clips=history_clips,
      frame_indices=frame_indices,
      dt_buckets=dt_buckets,
      pixel_values=pixel_values,
      image_grid_thw=image_grid_thw,
      mm_token_type_ids=mm_token_type_ids,
    )

  def _build_visual_memory_tensors(
    self,
    selected_samples: Sequence[GuiActionSupervisedSample],
  ) -> tuple[torch.Tensor | None, torch.LongTensor | None, torch.LongTensor | None]:
    memory_counts = tuple(sample.prompt.visual_memory_count for sample in selected_samples)
    if not memory_counts or max(memory_counts) == 0:
      return None, None, None
    if len(set(memory_counts)) != 1:
      raise ValueError("selected GUI action samples must have the same visual memory slot count")

    clips_by_sample: list[np.ndarray] = []
    frame_indices: list[tuple[int, ...]] = []
    dt_buckets: list[tuple[int, ...]] = []
    for sample in selected_samples:
      if len(sample.visual_memory_paths) != sample.prompt.visual_memory_count:
        raise ValueError("sample visual_memory_paths length must match prompt visual memory count")
      clips = [_load_recorded_clip(self.root / path) for path in sample.visual_memory_paths]
      clips_by_sample.append(np.stack(clips, axis=0))
      frame_indices.append(sample.prompt.frame_indices)
      dt_buckets.append(sample.prompt.dt_bucket_indices)

    shapes = {tuple(clips.shape) for clips in clips_by_sample}
    if len(shapes) != 1:
      raise ValueError(f"selected GUI action samples must have matching visual clip shapes, got {sorted(shapes)}")
    return (
      torch.from_numpy(np.stack(clips_by_sample, axis=0)),
      torch.tensor(frame_indices, dtype=torch.long),
      torch.tensor(dt_buckets, dtype=torch.long),
    )

  def _build_native_current_image_tensors(
    self,
    selected_samples: Sequence[GuiActionSupervisedSample],
    input_ids: torch.LongTensor,
  ) -> tuple[torch.Tensor | None, torch.LongTensor | None, torch.IntTensor | None]:
    samples_with_native = [sample for sample in selected_samples if sample.native_current_image_path]
    if not samples_with_native:
      return None, None, None
    token_ids = {sample.native_image_token_id for sample in samples_with_native}
    if len(token_ids) != 1:
      raise ValueError("selected GUI action samples must use the same native image token id")
    image_token_id = next(iter(token_ids))
    if image_token_id is None:
      raise ValueError("native current image samples must define native_image_token_id")

    pixel_values_by_image: list[np.ndarray] = []
    image_grid_rows: list[np.ndarray] = []
    for sample in samples_with_native:
      payload = _load_native_current_image(
        self.root / sample.native_current_image_path,
        image_token_id=int(image_token_id),
      )
      if int(payload["image_token_id"]) != image_token_id:
        raise ValueError("native current image token id does not match sample metadata")
      pixel_values_by_image.append(payload["pixel_values"])
      image_grid_rows.append(payload["image_grid_thw"])

    mm_token_type_ids = torch.zeros_like(input_ids, dtype=torch.int32)
    mm_token_type_ids[input_ids == int(image_token_id)] = 1
    expected_image_tokens = sum(int(np.prod(row) // 4) for row in image_grid_rows)
    actual_image_tokens = int((mm_token_type_ids == 1).sum().item())
    if expected_image_tokens != actual_image_tokens:
      raise ValueError(
        "native current image token count does not match prompt image tokens: "
        f"expected {expected_image_tokens}, got {actual_image_tokens}"
      )

    return (
      torch.from_numpy(np.concatenate(pixel_values_by_image, axis=0)),
      torch.from_numpy(np.stack(image_grid_rows, axis=0)).to(dtype=torch.long),
      mm_token_type_ids,
    )


def _validate_gui_action_token_ids(token_ids: Sequence[int], *, field_name: str) -> tuple[int, ...]:
  if not token_ids:
    raise ValueError(f"{field_name} cannot be empty")
  output: list[int] = []
  for index, token_id in enumerate(token_ids):
    if isinstance(token_id, bool) or not isinstance(token_id, int):
      raise ValueError(f"{field_name}[{index}] must be an integer GUI token id")
    if not (GUI_BASE_TOKEN_ID <= token_id < GUI_BASE_TOKEN_ID + GUI_TOKEN_COUNT):
      raise ValueError(f"{field_name}[{index}] must be a GUI token id")
    output.append(int(token_id))
  return tuple(output)


def _load_recorded_clip(path: Path) -> np.ndarray:
  clip = np.load(path)
  if clip.ndim != 3:
    raise ValueError(f"{path}: expected clip shape C x H x W, got {clip.shape}")
  if clip.shape[0] != 12:
    raise ValueError(f"{path}: expected 12 channels, got {clip.shape[0]}")
  if clip.dtype != np.uint8:
    raise ValueError(f"{path}: expected uint8 clip, got {clip.dtype}")
  return clip


@lru_cache(maxsize=8)
def _load_native_current_image(path: Path, *, image_token_id: int) -> dict[str, np.ndarray | int]:
  if path.suffix.lower() in {".png", ".jpg", ".jpeg", ".bmp", ".webp"}:
    from PIL import Image
    from guipilot.capture.preprocess import rgb_frame_to_qwen_native_image_features

    with Image.open(path) as image:
      frame = np.asarray(image.convert("RGB"), dtype=np.uint8)
    features = rgb_frame_to_qwen_native_image_features(frame, image_token_id=image_token_id)
    return {
      "pixel_values": features.pixel_values,
      "image_grid_thw": features.image_grid_thw,
      "image_token_id": features.image_token_id,
    }
  with np.load(path) as payload:
    pixel_values = payload["pixel_values"]
    image_grid_thw = payload["image_grid_thw"]
    image_token_id = int(payload["image_token_id"])
  if pixel_values.ndim != 2:
    raise ValueError(f"{path}: expected native pixel_values shape N x D, got {pixel_values.shape}")
  if pixel_values.dtype != np.float32:
    raise ValueError(f"{path}: expected native pixel_values dtype float32, got {pixel_values.dtype}")
  if image_grid_thw.shape != (3,):
    raise ValueError(f"{path}: expected image_grid_thw shape (3,), got {image_grid_thw.shape}")
  if image_grid_thw.dtype.kind not in {"i", "u"}:
    raise ValueError(f"{path}: expected integer image_grid_thw, got {image_grid_thw.dtype}")
  return {
    "pixel_values": pixel_values,
    "image_grid_thw": image_grid_thw.astype(np.int64, copy=False),
    "image_token_id": image_token_id,
  }
