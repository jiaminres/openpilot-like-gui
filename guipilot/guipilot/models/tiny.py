from __future__ import annotations

from guipilot.models.gui_tokens import FINAL_VOCAB_SIZE
from guipilot.models.openpilot_like_vision import OpenpilotLikeVisionConfig, VisualMemoryBridgeConfig
from guipilot.models.qwen_gui_vla import GuiVLAModel, GuiVLAModelConfig, TinyQwenForSmokeTest


def build_tiny_gui_vla_model() -> GuiVLAModel:
  hidden = 32
  vision_cfg = OpenpilotLikeVisionConfig(
    input_channels=12,
    image_height=32,
    image_width=64,
    stem_channels=16,
    stage0_blocks=1,
    stage1_channels=24,
    stage1_blocks=1,
    stage2_channels=32,
    stage2_blocks=1,
    stage2_heads=4,
    stage3_channels=32,
    stage3_blocks=1,
    stage3_heads=4,
    output_hidden_dim=64,
    encoder_mlp_dim=96,
  )
  bridge_cfg = VisualMemoryBridgeConfig(
    memory_hidden_dim=64,
    qwen_hidden_dim=hidden,
    bridge_hidden_dim=64,
    max_memory_slots=16,
    dt_bucket_count=11,
  )
  config = GuiVLAModelConfig(
    final_vocab_size=FINAL_VOCAB_SIZE,
    vision=vision_cfg,
    bridge=bridge_cfg,
  )
  qwen = TinyQwenForSmokeTest(vocab_size=248_320, hidden_size=hidden)
  return GuiVLAModel(qwen=qwen, config=config)
