from __future__ import annotations

import argparse
from dataclasses import replace
from pathlib import Path

from guipilot.models.qwen_gui_vla import GuiVLAModel
from guipilot.models.qwen_lora import configure_gui_training_modules
from guipilot.models.backbone import ModelSpec
from guipilot.quant import summarize_qat_parameters
from guipilot.training import (
  TrainingScheduleConfig,
  build_safetensors_manifest,
  set_trainability_for_lora_resident_training,
)


def build_arg_parser() -> argparse.ArgumentParser:
  parser = argparse.ArgumentParser(description="Inspect GUI VLA model structure without loading full weights")
  parser.add_argument("--model-path", type=Path, default=None)
  parser.add_argument("--window-index", type=int, default=0)
  return parser


def main(argv: list[str] | None = None) -> int:
  args = build_arg_parser().parse_args(argv)
  model = GuiVLAModel.from_config_on_meta(model_path=args.model_path) if args.model_path else GuiVLAModel.from_config_on_meta()
  model_path = args.model_path or model.config.qwen_model_path
  manifest = build_safetensors_manifest(model_path)
  manifest_summary = manifest.summary()
  spec = ModelSpec.from_model_path(model_path)
  schedule = replace(TrainingScheduleConfig(), num_layers=spec.num_layers, layer_types=spec.layer_types)
  windows = schedule.windows()
  if args.window_index < 0 or args.window_index >= len(windows):
    raise SystemExit(f"window-index must be in [0, {len(windows) - 1}]")

  qat_summary = summarize_qat_parameters(model)
  configure_gui_training_modules(model)
  train_summary = set_trainability_for_lora_resident_training(model)

  qwen_params = sum(parameter.numel() for parameter in model.qwen.parameters())
  vision_params = sum(parameter.numel() for parameter in model.memory_encoder.parameters())
  bridge_params = sum(parameter.numel() for parameter in model.memory_bridge.parameters())

  print("GUI VLA meta inspection")
  print(f"qwen_class={type(model.qwen).__name__}")
  print(f"embedding_rows={model.qwen.get_input_embeddings().num_embeddings}")
  print(f"qwen_params={qwen_params}")
  print(f"openpilot_like_vision_params={vision_params}")
  print(f"visual_memory_bridge_params={bridge_params}")
  print(f"openpilot_like_total_params={vision_params + bridge_params}")
  print(f"safetensors_tensor_count={manifest_summary.tensor_count}")
  print(f"safetensors_shard_count={manifest_summary.shard_count}")
  print(f"safetensors_total_params={manifest_summary.total_params}")
  print(f"safetensors_total_bytes={manifest_summary.total_bytes}")
  print(f"qat_target_tensors={qat_summary.target_tensors}")
  print(f"qat_target_params={qat_summary.target_params}")
  print(f"window={windows[args.window_index].start}-{windows[args.window_index].end_exclusive - 1}")
  print(f"trainable_params_lora_resident={train_summary.trainable_params}")
  print(f"trainable_lora_params={train_summary.trainable_lora_params}")
  print(f"trainable_backbone_lora_params={train_summary.trainable_backbone_params}")
  print(f"trainable_non_backbone_params={train_summary.trainable_non_backbone_params}")
  plan = manifest.load_plan_for_layers(windows[args.window_index].layer_indices)
  print(f"window_safetensors_tensor_count={plan.tensor_count}")
  print(f"window_safetensors_shard_count={len(plan.shard_files)}")
  print(f"window_safetensors_total_params={plan.total_params}")
  print(f"window_safetensors_total_bytes={plan.total_bytes}")
  print(f"window_safetensors_qat_target_tensors={plan.qat_target_tensors}")
  print(f"window_safetensors_qat_target_params={plan.qat_target_params}")
  if qat_summary.sample_target_names:
    print("sample_qat_targets=" + ",".join(qat_summary.sample_target_names))
  return 0


if __name__ == "__main__":
  raise SystemExit(main())
