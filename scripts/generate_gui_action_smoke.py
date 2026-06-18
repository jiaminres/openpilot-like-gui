from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from types import SimpleNamespace

import torch


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "guipilot"))

from guipilot.controls.safety import SafetyLimits
from guipilot.executor import build_keyboard_mouse_executor
from guipilot.inference import GuiVisualMemorySlot, build_gui_prompt, generate_gui_action_from_prompt
from guipilot.models.gui_tokens import FINAL_VOCAB_SIZE, gui_token_id
from guipilot.actions import GuiActionTokenController


def build_arg_parser() -> argparse.ArgumentParser:
  parser = argparse.ArgumentParser(description="Smoke-test provider-based GUI action generation from model logits")
  parser.add_argument("--json", action="store_true", dest="json_output")
  parser.add_argument("--max-mouse-delta", type=int, default=20)
  parser.add_argument("--executor", choices=("dry-run", "native"), default="dry-run")
  parser.add_argument("--allow-real-input", action="store_true")
  parser.add_argument("--real-input-arming-phrase", default="")
  return parser


def main(argv: list[str] | None = None) -> int:
  args = build_arg_parser().parse_args(argv)
  model = ScriptedLogitModel([4399, 34, 15, 18, 2217 + 520, 3241 + 512, 21])
  controller = GuiActionTokenController(limits=SafetyLimits(max_mouse_delta=args.max_mouse_delta))
  prompt = build_gui_prompt(
    task_token_ids=[101, 102, 103],
    visual_memory_slots=[GuiVisualMemorySlot(dt_ms=50, frame_index=0)],
    include_current_image_block=True,
  )
  result = generate_gui_action_from_prompt(model, prompt, controller=controller, device="cpu")
  executor = build_keyboard_mouse_executor(
    args.executor,
    allow_real_input=args.allow_real_input,
    arming_phrase=args.real_input_arming_phrase,
    safety_limits=controller.limits,
  )
  for control in result.control_plan.controls:
    executor.execute(control)
  events = executor.drain()
  payload = {
    "ok": True,
    "token_offsets": list(result.token_offsets),
    "events": events,
    "executor": args.executor,
    "prompt_token_count": len(prompt.token_ids),
    "visual_memory_pad_positions": list(prompt.visual_memory_pad_positions),
    "frame_indices": list(prompt.frame_indices),
    "dt_bucket_indices": list(prompt.dt_bucket_indices),
    "model_call_count": len(model.input_id_history),
    "first_input_ids": model.input_id_history[0],
    "last_input_ids": model.input_id_history[-1],
  }
  if args.json_output:
    print(json.dumps(payload, indent=2, ensure_ascii=False))
  else:
    print("GUI action provider smoke")
    print(f"executor={payload['executor']}")
    print(f"token_offsets={payload['token_offsets']}")
    print(f"prompt_token_count={payload['prompt_token_count']}")
    print(f"visual_memory_pad_positions={payload['visual_memory_pad_positions']}")
    print(f"model_call_count={payload['model_call_count']}")
    for event in events:
      print(f"event={event}")
    print("gui_action_provider_smoke=ok")
  return 0


class ScriptedLogitModel:
  def __init__(self, best_offsets: list[int]):
    self.best_offsets = best_offsets
    self.input_id_history: list[list[int]] = []
    self.call_index = 0

  def __call__(self, *, input_ids, attention_mask, logits_to_keep):
    if logits_to_keep != 1:
      raise ValueError("ScriptedLogitModel expects logits_to_keep=1")
    if attention_mask.shape != input_ids.shape:
      raise ValueError("attention_mask must match input_ids shape")
    self.input_id_history.append(input_ids[0].detach().cpu().tolist())
    logits = torch.full((1, 1, FINAL_VOCAB_SIZE), -1000.0, dtype=torch.float32)
    logits[0, 0, gui_token_id(self.best_offsets[self.call_index])] = 10.0
    self.call_index += 1
    return SimpleNamespace(logits=logits)


if __name__ == "__main__":
  raise SystemExit(main())
