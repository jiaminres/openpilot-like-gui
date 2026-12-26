"""Bounded, offline evaluation through the production Qwen session protocol.

Uses native current images and compressed recorded history, never a keyboard
or mouse executor. Agreement with recorded actions is not task success.
"""
from __future__ import annotations

import argparse
from contextlib import ExitStack
from dataclasses import asdict
import json
import os
from pathlib import Path

from guipilot.actions import GuiActionDecodeConfig
from guipilot.capture import recording_output_lock
from guipilot.data.session_training import (
  SessionTrainingBuildConfig, build_session_training_samples, load_qwen_tokenizer_for_gui,
)
from guipilot.deployment import build_eval_report_payload, write_eval_report
from guipilot.eval import evaluate_gui_session_samples
from guipilot.inference.runtime_models import build_runtime_model
from guipilot.models.qwen_gui_vla import GuiVLAModelConfig
from guipilot.config_defaults import runtime_cache_environment
from guipilot.training.production_checkpoint import load_checkpoint_action_protocol
from guipilot.action_representation import GUI_TOKENS_V1, NATIVE_TEXT_V1
from guipilot.sample_contract import current_sample_contract, saved_prediction_window_ms


def main(argv=None) -> int:
  os.environ.update(runtime_cache_environment())
  parser = argparse.ArgumentParser(description=__doc__)
  parser.add_argument("--model-path", type=Path, required=True)
  parser.add_argument("--session-dir", type=Path, action="append", required=True)
  parser.add_argument("--output", type=Path, required=True)
  parser.add_argument("--model", choices=("gui-vla", "scripted"), default="gui-vla")
  parser.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
  parser.add_argument("--limit", type=int, default=8)
  parser.add_argument("--max-history-prefix-tokens", type=int, default=32768)
  parser.add_argument("--action-steps", type=int, default=64)
  parser.add_argument("--intention-mode", choices=("optional", "disabled", "required"), default="disabled")
  args = parser.parse_args(argv)
  if not 1 <= args.limit <= 512:
    parser.error("limit must be in [1,512]")
  if not 512 <= args.max_history_prefix_tokens <= 32768:
    parser.error("max-history-prefix-tokens must be in [512,32768]")
  if not 1 <= args.action_steps <= 512:
    parser.error("action-steps must be in [1,512]")
  model_path = args.model_path.expanduser().resolve(strict=True)
  session_dirs = tuple(path.expanduser().resolve(strict=True) for path in args.session_dir)
  if not model_path.is_dir() or any(not path.is_dir() for path in session_dirs):
    parser.error("Model and recording paths must be directories")
  output = args.output.expanduser().resolve()
  if output == model_path or any(output.is_relative_to(path) for path in (model_path, *session_dirs)):
    parser.error("Write the evaluation report outside model and recording directories")
  receipt = model_path / "guipilot_download_receipt.json"
  if receipt.exists() and json.loads(receipt.read_text(encoding="utf-8")).get("status") != "complete":
    parser.error("Model download is incomplete")
  saved_config = json.loads((model_path / "config.json").read_text(encoding="utf-8"))
  declared_protocol = saved_config.get("guipilot_training", {}).get("action_protocol")
  action_protocol = (load_checkpoint_action_protocol(model_path)
    if args.model == "gui-vla" and ((model_path / "guipilot_production_manifest.json").is_file()
                                   or declared_protocol is not None) else None)
  # Build/validate the actual dataset before expensive model weight loading.
  config = GuiVLAModelConfig.from_model_path(model_path)
  representation = getattr(config, "action_representation", GUI_TOKENS_V1)
  manifest_path = model_path / "guipilot_production_manifest.json"
  manifest = json.loads(manifest_path.read_text(encoding="utf-8")) if manifest_path.is_file() else {}
  window_ms = saved_prediction_window_ms(saved_config, manifest, training_mode=config.training_mode)
  saved_contract = (manifest.get("training_state", {}).get("sample_contract")
                    or saved_config.get("guipilot_training", {}).get("sample_contract"))
  if window_ms is not None:
    if args.model != "gui-vla" or representation != NATIVE_TEXT_V1:
      parser.error("Prediction windows require a native-text GUI VLA checkpoint")
    if args.intention_mode == "required":
      parser.error("Prediction windows are generated freely, without an intention prefix")
  tokenizer = load_qwen_tokenizer_for_gui(model_path,
    **({"action_representation": representation} if representation == NATIVE_TEXT_V1 else {}))
  decode_config = GuiActionDecodeConfig(max_steps=args.action_steps, stop_at_message_end=True)
  with ExitStack() as source_locks:
    for source in sorted(set(session_dirs)):
      source_locks.enter_context(recording_output_lock(source, kind="guipilot-offline-evaluation"))
    samples = build_session_training_samples(
      session_dirs, tokenizer=tokenizer, limit=args.limit, for_inference=True,
      **({"saved_window_version": saved_contract["version"]} if window_ms else {}),
      config=SessionTrainingBuildConfig(max_history_prefix_tokens=args.max_history_prefix_tokens,
        history_frame_height=config.vision.image_height*2, history_frame_width=config.vision.image_width*2,
        action_protocol=action_protocol, training_mode=config.training_mode, action_representation=representation,
        prediction_window_ms=window_ms),
    )
    if not any(sample.turn.loss_enabled for sample in samples):
      raise ValueError("Selected evaluation samples contain no included supervision")
    handle = build_runtime_model(args.model, steps=args.limit,
                                 device=args.device, model_path=model_path,
                                 scripted_action_steps=1)
    try:
      report = evaluate_gui_session_samples(
        handle.model, samples, tokenizer=tokenizer, device=handle.device,
        max_context_tokens=args.max_history_prefix_tokens, decode_config=decode_config,
        intention_mode=args.intention_mode,
      )
      payload = build_eval_report_payload(
        model=args.model, checkpoint=model_path if args.model == "gui-vla" else None,
        gui_action_jsonl="", model_call_count=getattr(handle.model, "call_count", None), report=report,
      )
    finally:
      handle.close()
  payload.pop("gui_action_jsonl", None)
  payload.update(input_protocol="qwen_session", evaluation_mode="offline_teacher_forced",
                 environment_feedback=False, session_dirs=[str(path) for path in session_dirs],
                 max_history_prefix_tokens=args.max_history_prefix_tokens,
                 intention_mode=args.intention_mode, sample_contract=saved_contract or current_sample_contract(config.training_mode, window_ms),
                 action_protocol=None if action_protocol is None else action_protocol.to_dict(),
                 action_representation=representation,
                 semantic_action_schema=(saved_config.get("guipilot_training", {}).get("semantic_action_schema")
                                         if representation == NATIVE_TEXT_V1 else None),
                 token_exact_namespace="semantic_action_tokens_not_model_bpe",
                 decode_config=asdict(decode_config))
  if window_ms is not None:
    payload.update(input_protocol="qwen_window_session", evaluation_mode="offline_window_free_generation",
                   history_teacher_forced=True, history_content="executed_intervals_and_assistant_prefix",
                   intention_mode="none", token_exact_namespace="qwen_pair_edges_native_bpe",
                   control_exact_namespace="scheduled_edges_motion_and_total_duration",
                   prediction_window_ms=window_ms, executes_actions=False,
                   decode_config=dict(forced_token_count=0, max_new_tokens=2048, stop_at_message_end=True))
  write_eval_report(output, payload)
  print(json.dumps({"ok": True, "output": str(output), "input_protocol": payload["input_protocol"],
                    "sample_count": report.sample_count,
                    "control_exact_accuracy": report.control_exact_accuracy}, ensure_ascii=False))
  return 0


if __name__ == "__main__":
  raise SystemExit(main())
