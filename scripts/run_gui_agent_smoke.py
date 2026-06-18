from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "guipilot"))

from guipilot.actions import GuiActionTokenController
from guipilot.capture import SyntheticRgbScreenSource
from guipilot.controls.safety import SafetyLimits
from guipilot.executor import build_keyboard_mouse_executor
from guipilot.models.qwen_gui_vla import DEFAULT_QWEN36_LOCAL_PATH
from guipilot.inference import GuiAgentRuntime, GuiAgentRuntimeConfig, RuntimeModelHandle, build_runtime_model


def build_arg_parser() -> argparse.ArgumentParser:
  parser = argparse.ArgumentParser(description="Smoke-test the online GUI agent runtime loop")
  parser.add_argument("--steps", type=int, default=2)
  parser.add_argument("--width", type=int, default=128)
  parser.add_argument("--height", type=int, default=64)
  parser.add_argument("--memory-slots", type=int, default=2)
  parser.add_argument("--max-mouse-delta", type=int, default=4)
  parser.add_argument("--model", choices=("scripted", "tiny-vla", "qwen-layerwise"), default="scripted")
  parser.add_argument("--model-path", type=Path, default=DEFAULT_QWEN36_LOCAL_PATH)
  parser.add_argument("--qwen-window-size", type=int, default=6)
  parser.add_argument("--cuda-safety-margin-gb", type=float, default=5.0)
  parser.add_argument("--checkpoint", type=Path)
  parser.add_argument("--device", default="cpu")
  parser.add_argument("--seed", type=int, default=123)
  parser.add_argument("--json", action="store_true", dest="json_output")
  parser.add_argument("--executor", choices=("dry-run", "native"), default="dry-run")
  parser.add_argument("--allow-real-input", action="store_true")
  parser.add_argument("--real-input-arming-phrase", default="")
  return parser


def main(argv: list[str] | None = None) -> int:
  args = build_arg_parser().parse_args(argv)
  if args.steps <= 0:
    raise ValueError("steps must be positive")
  if args.width <= 0 or args.height <= 0 or args.width % 2 or args.height % 2:
    raise ValueError("width and height must be positive even integers")

  handle = build_runtime_model(
    args.model,
    steps=args.steps,
    device=args.device,
    seed=args.seed,
    checkpoint_path=args.checkpoint,
    model_path=args.model_path,
    qwen_window_size=args.qwen_window_size,
    cuda_safety_margin_gb=args.cuda_safety_margin_gb,
  )
  _validate_runtime_dimensions(args, handle)
  controller = GuiActionTokenController(limits=SafetyLimits(max_mouse_delta=args.max_mouse_delta))
  executor = build_keyboard_mouse_executor(
    args.executor,
    allow_real_input=args.allow_real_input,
    arming_phrase=args.real_input_arming_phrase,
    safety_limits=controller.limits,
  )
  source = SyntheticRgbScreenSource(width=args.width, height=args.height)
  runtime = GuiAgentRuntime(
    model=handle.model,
    executor=executor,
    controller=controller,
    config=GuiAgentRuntimeConfig.from_sequences(
      task_token_ids=[101, 102, 103],
      visual_memory_slots=args.memory_slots,
      dt_ms=50,
      device=handle.device,
    ),
  )

  step_payloads = []
  try:
    for step_index in range(args.steps):
      result = runtime.step(source.frame(step_index))
      step_payloads.append(
        {
          "step_index": result.step_index,
          "token_offsets": list(result.action_result.token_offsets),
          "events": list(result.events),
          "history_clips_shape": list(result.history_clips_shape),
          "action_history_before": result.action_history_token_count_before,
          "action_history_after": result.action_history_token_count_after,
          "prompt_token_count": len(result.prompt.token_ids),
          "visual_memory_count": result.prompt.visual_memory_count,
        }
      )
  finally:
    handle.close()

  payload = {
    "ok": True,
    "executor": args.executor,
    "model": handle.name,
    "steps": step_payloads,
    "model_call_count": handle.call_count,
    "last_history_shape": handle.last_history_shape,
    "last_frame_indices": handle.last_frame_indices,
    "last_dt_buckets": handle.last_dt_buckets,
  }
  if args.json_output:
    print(json.dumps(payload, indent=2, ensure_ascii=False))
  else:
    print("GUI agent runtime smoke")
    print(f"executor={payload['executor']}")
    print(f"model={payload['model']}")
    print(f"model_call_count={payload['model_call_count']}")
    for step in step_payloads:
      print(
        "step="
        f"{step['step_index']},history_shape={tuple(step['history_clips_shape'])},"
        f"action_history={step['action_history_before']}->{step['action_history_after']},"
        f"events={step['events']}"
      )
    print("gui_agent_runtime_smoke=ok")
  return 0


def _validate_runtime_dimensions(args, handle: RuntimeModelHandle) -> None:
  if handle.expected_rgb_width is None or handle.expected_rgb_height is None:
    return
  if args.width != handle.expected_rgb_width or args.height != handle.expected_rgb_height:
    raise ValueError(
      f"{handle.name} expects RGB size {handle.expected_rgb_width}x{handle.expected_rgb_height}; "
      f"got {args.width}x{args.height}"
    )


if __name__ == "__main__":
  raise SystemExit(main())
