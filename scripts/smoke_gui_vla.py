from __future__ import annotations

import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "guipilot"))

import torch

from guipilot.models import (
  FINAL_VOCAB_SIZE,
  GUI_FRAME_MEMORY_PAD_ID,
  build_tiny_gui_vla_model,
)
from guipilot.models.gui_tokens import build_gui_added_tokens, extend_tokenizer_for_gui


def run_forward_smoke() -> None:
  torch.manual_seed(7)
  model = build_tiny_gui_vla_model()
  model.train()

  batch, memory, seq_len = 2, 3, 12
  input_ids = torch.full((batch, seq_len), 248_044, dtype=torch.long)
  input_ids[:, 2] = GUI_FRAME_MEMORY_PAD_ID
  input_ids[:, 5] = GUI_FRAME_MEMORY_PAD_ID
  input_ids[:, 8] = GUI_FRAME_MEMORY_PAD_ID
  input_ids[:, -1] = FINAL_VOCAB_SIZE - 1
  attention_mask = torch.ones_like(input_ids)
  history = torch.randint(0, 256, (batch, memory, 12, 32, 64), dtype=torch.uint8)
  dt_buckets = torch.tensor([[0, 4, 6], [1, 5, 7]], dtype=torch.long)
  frame_indices = torch.tensor([[0, 1, 2], [0, 1, 2]], dtype=torch.long)

  labels = torch.full_like(input_ids, -100)
  labels[:, -2:] = input_ids[:, -2:]

  outputs = model(
    input_ids=input_ids,
    attention_mask=attention_mask,
    history_clips=history,
    dt_buckets=dt_buckets,
    frame_indices=frame_indices,
    labels=labels,
  )
  assert outputs.logits.shape == (batch, seq_len, FINAL_VOCAB_SIZE), outputs.logits.shape
  assert outputs.loss is not None
  outputs.loss.backward()
  assert model.memory_encoder.stem.weight.grad is not None
  print("forward smoke: ok")


def run_tokenizer_smoke() -> None:
  try:
    from transformers import AutoTokenizer
  except ImportError:
    print("tokenizer smoke: skipped, transformers not installed")
    return

  model_path = Path.home() / ".cache" / "huggingface" / "manual_models" / "Qwen3.6-35B-A3B"
  if not model_path.exists():
    print("tokenizer smoke: skipped, local Qwen3.6 tokenizer not found")
    return

  tokenizer = AutoTokenizer.from_pretrained(str(model_path), local_files_only=True)
  extend_tokenizer_for_gui(tokenizer)
  gui_tokens = build_gui_added_tokens()
  assert tokenizer.convert_tokens_to_ids(gui_tokens[0]) == 248_320
  assert tokenizer.convert_tokens_to_ids("<|gui_frame_memory_pad|>") == GUI_FRAME_MEMORY_PAD_ID
  assert len(tokenizer) == FINAL_VOCAB_SIZE
  print("tokenizer smoke: ok")


def main() -> None:
  run_forward_smoke()
  run_tokenizer_smoke()


if __name__ == "__main__":
  main()
