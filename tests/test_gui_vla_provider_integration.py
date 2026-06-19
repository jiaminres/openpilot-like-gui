from types import SimpleNamespace

import numpy as np
import torch

from guipilot.capture import rgb_frames_to_yuv420_history_clips
from guipilot.inference import GuiVisualMemorySlot, QwenActionLogitsProvider, build_gui_prompt
from guipilot.models import FINAL_VOCAB_SIZE
from guipilot.models.gui_tokens import gui_token_id
from tests.tiny_vla import build_tiny_gui_vla_model


def test_qwen_provider_runs_tiny_gui_vla_with_visual_memory():
  torch.manual_seed(123)
  model = build_tiny_gui_vla_model()
  prompt = build_gui_prompt(
    task_token_ids=[101, 102],
    visual_memory_slots=[GuiVisualMemorySlot(dt_ms=50, frame_index=0)],
  )
  history_clips = torch.randint(0, 255, (1, 1, 12, 32, 64), dtype=torch.uint8)
  provider = QwenActionLogitsProvider.from_prompt(model, prompt, history_clips=history_clips, device="cpu")

  logits = provider(
    SimpleNamespace(
      prefix_token_ids=(gui_token_id(11), gui_token_id(27)),
      state="integration",
      allowed_token_ids=(gui_token_id(4399),),
    )
  )

  assert logits.shape == (FINAL_VOCAB_SIZE,)
  assert torch.isfinite(logits).all()


def test_qwen_provider_accepts_single_frame_visual_memory_shape():
  torch.manual_seed(123)
  model = build_tiny_gui_vla_model()
  prompt = build_gui_prompt(
    task_token_ids=[101],
    visual_memory_slots=[GuiVisualMemorySlot(dt_ms=67, frame_index=2)],
  )
  history_clips = torch.randint(0, 255, (1, 12, 32, 64), dtype=torch.uint8)
  provider = QwenActionLogitsProvider.from_prompt(model, prompt, history_clips=history_clips, device="cpu")

  logits = provider(
    SimpleNamespace(
      prefix_token_ids=(gui_token_id(11), gui_token_id(27)),
      state="integration",
      allowed_token_ids=(gui_token_id(4400),),
    )
  )

  assert logits.shape == (FINAL_VOCAB_SIZE,)


def test_qwen_provider_runs_tiny_gui_vla_with_preprocessed_rgb_history():
  torch.manual_seed(123)
  model = build_tiny_gui_vla_model()
  prompt = build_gui_prompt(
    task_token_ids=[101],
    visual_memory_slots=[
      GuiVisualMemorySlot(dt_ms=50, frame_index=0),
      GuiVisualMemorySlot(dt_ms=100, frame_index=1),
    ],
  )
  frames = [
    np.zeros((64, 128, 3), dtype=np.uint8),
    np.full((64, 128, 3), 64, dtype=np.uint8),
  ]
  history_clips = torch.from_numpy(rgb_frames_to_yuv420_history_clips(frames)).unsqueeze(0)
  provider = QwenActionLogitsProvider.from_prompt(model, prompt, history_clips=history_clips, device="cpu")

  logits = provider(
    SimpleNamespace(
      prefix_token_ids=(gui_token_id(11), gui_token_id(27)),
      state="integration",
      allowed_token_ids=(gui_token_id(4399),),
    )
  )

  assert history_clips.shape == (1, 2, 12, 32, 64)
  assert logits.shape == (FINAL_VOCAB_SIZE,)
