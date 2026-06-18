import numpy as np
import pytest
import torch

from guipilot.capture import (
  QWEN_NATIVE_IMAGE_TOKEN_ID,
  rgb_frame_to_qwen_native_image_features,
  rgb_frames_to_yuv420_history_clips,
)
from guipilot.data import GuiActionBatchCycler, GuiActionSupervisedSample, SequencePackingConfig
from guipilot.inference.prompt import GuiVisualMemorySlot
from guipilot.models.gui_tokens import gui_token_id


def test_gui_action_batch_cycler_loads_visual_memory_tensors(tmp_path):
  output_dir = tmp_path / "recording"
  frames = [
    np.zeros((4, 8, 3), dtype=np.uint8),
    np.full((4, 8, 3), 64, dtype=np.uint8),
  ]
  sample = _write_gui_action_sample(output_dir, frames=frames, dt_ms=[50, 100], frame_indices=[5, 6])
  cycler = GuiActionBatchCycler.from_samples(
    [sample],
    root=output_dir,
    config=SequencePackingConfig(max_context_tokens=64, max_target_loss_tokens=8),
  )

  batch = cycler.batch_for_step(0)

  assert batch.history_clips is not None
  assert batch.history_clips.shape == (1, 2, 12, 2, 4)
  assert batch.history_clips.dtype == torch.uint8
  assert batch.frame_indices.tolist() == [[5, 6]]
  assert batch.dt_buckets.tolist() == [[4, 6]]
  assert batch.pixel_values is not None
  assert batch.pixel_values.shape == (4, 1536)
  assert batch.pixel_values.dtype == torch.float32
  assert batch.image_grid_thw is not None
  assert batch.image_grid_thw.tolist() == [[1, 2, 2]]
  assert batch.mm_token_type_ids is not None
  assert batch.mm_token_type_ids.dtype == torch.int32
  assert int((batch.input_ids == QWEN_NATIVE_IMAGE_TOKEN_ID).sum().item()) == 1
  assert int((batch.mm_token_type_ids == 1).sum().item()) == 1
  assert batch.input_ids.shape[0] == 1
  assert batch.labels.shape == batch.input_ids.shape


def test_gui_action_batch_cycler_rejects_missing_clip(tmp_path):
  output_dir = tmp_path / "recording"
  frame = np.zeros((4, 8, 3), dtype=np.uint8)
  sample = _write_gui_action_sample(output_dir, frames=[frame])
  (output_dir / sample.visual_memory_paths[0]).unlink()
  cycler = GuiActionBatchCycler.from_samples([sample], root=output_dir)

  with pytest.raises(FileNotFoundError):
    cycler.batch_for_step(0)


def test_gui_action_batch_cycler_rejects_mixed_memory_counts(tmp_path):
  output_dir = tmp_path / "recording"
  frame = np.zeros((4, 8, 3), dtype=np.uint8)
  first = _write_gui_action_sample(output_dir / "one", frames=[frame])
  second = _write_gui_action_sample(output_dir / "two", frames=[frame, frame])
  cycler = GuiActionBatchCycler.from_samples(
    [first, second],
    root=output_dir,
    config=SequencePackingConfig(micro_batch_size=2),
  )

  with pytest.raises(ValueError, match="same visual memory slot count"):
    cycler.batch_for_step(0)


def _noop_action_ids():
  return [
    gui_token_id(11),
    gui_token_id(27),
    gui_token_id(4399),
    gui_token_id(19),
    gui_token_id(21),
    gui_token_id(28),
    gui_token_id(12),
  ]


def _write_gui_action_sample(
  output_dir,
  *,
  frames,
  dt_ms=None,
  frame_indices=None,
) -> GuiActionSupervisedSample:
  output_dir.mkdir(parents=True, exist_ok=True)
  clips_dir = output_dir / "clips"
  native_dir = output_dir / "native_current_images"
  clips_dir.mkdir(parents=True, exist_ok=True)
  native_dir.mkdir(parents=True, exist_ok=True)

  dt_values = list(dt_ms or [50] * len(frames))
  frame_values = list(frame_indices or range(len(frames)))
  clips = rgb_frames_to_yuv420_history_clips(frames)
  visual_paths = []
  for index, clip in enumerate(clips):
    relative_path = f"clips/sample_000000_slot_{index:04d}.npy"
    np.save(output_dir / relative_path, clip)
    visual_paths.append(relative_path)

  native_features = rgb_frame_to_qwen_native_image_features(frames[-1])
  native_relative_path = "native_current_images/sample_000000.npz"
  np.savez(
    output_dir / native_relative_path,
    pixel_values=native_features.pixel_values,
    image_grid_thw=native_features.image_grid_thw,
    image_token_id=native_features.image_token_id,
  )

  return GuiActionSupervisedSample.from_sequences(
    task_token_ids=[101],
    visual_memory_slots=[
      GuiVisualMemorySlot(dt_ms=dt_values[index], frame_index=frame_values[index])
      for index in range(len(frames))
    ],
    visual_memory_paths=visual_paths,
    current_image_token_ids=[QWEN_NATIVE_IMAGE_TOKEN_ID] * native_features.image_token_count,
    include_current_image_block=True,
    native_current_image_path=native_relative_path,
    native_image_token_id=QWEN_NATIVE_IMAGE_TOKEN_ID,
    target_action_ids=_noop_action_ids(),
  )
