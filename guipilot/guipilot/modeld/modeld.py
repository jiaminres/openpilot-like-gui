from __future__ import annotations

import pickle
from pathlib import Path

import numpy as np
from tinygrad.tensor import Tensor

from guipilot.common.datatypes import GuiIntent, GuiModelOutput, GuiState, KEY_NAMES
from guipilot.modeld.schema import ACTION_FIELDS, ACTION_DIM


class GuiModel:
  def __init__(self, model_path: str | Path):
    # model_path 是 compile_model.py 生成的 pickle artifact。
    with Path(model_path).open("rb") as f:
      model = pickle.load(f)

    # metadata 记录旧 demo 模型输入输出协议。
    self.metadata = model["metadata"]

    # run_vision/run_policy 是 tinygrad JIT 函数。
    self.run_vision = model["run_vision"]
    self.run_policy = model["run_policy"]

    # last_action 保存上一轮 action 向量，作为下一轮输入的一部分。
    self.last_action = np.zeros((1, ACTION_DIM), dtype=np.float32)

  def run(self, screen: np.ndarray, state: GuiState, intent: GuiIntent) -> GuiModelOutput:
    # screen/state/intent/last_action 都转成 tinygrad Tensor。
    screen_t = Tensor(screen.astype(np.float32)).realize()
    state_t = Tensor(np.array([state.vector()], dtype=np.float32)).realize()
    intent_t = Tensor(np.array([intent.one_hot()], dtype=np.float32)).realize()
    last_action_t = Tensor(self.last_action).realize()

    # 先跑 vision，再跑 policy。
    features = self.run_vision(screen_t)
    raw = self.run_policy(features, state_t, intent_t, last_action_t).numpy().reshape(-1).astype(np.float32)

    # 当前 raw action 保存为下一轮 last_action。
    self.last_action[0, :] = raw
    return parse_output(raw.tolist())


def parse_output(raw: list[float]) -> GuiModelOutput:
  # fields 是 action 向量切片协议。
  fields = ACTION_FIELDS

  # key_values/mode_values 是两个分类切片。
  key_values = raw[fields["key_scores"]]
  mode_values = raw[fields["mode_scores"]]

  # 把 raw action 向量拆成 GuiModelOutput 结构。
  return GuiModelOutput(
    raw=raw,
    mouse_dx=raw[fields["mouse_dx"]],
    mouse_dy=raw[fields["mouse_dy"]],
    scroll_y=raw[fields["scroll_y"]],
    duration_ms=raw[fields["duration_ms"]],
    left_click_score=raw[fields["left_click_score"]],
    right_click_score=raw[fields["right_click_score"]],
    middle_click_score=raw[fields["middle_click_score"]],
    move_confidence=raw[fields["move_confidence"]],
    key_scores={name: float(score) for name, score in zip(KEY_NAMES, key_values, strict=True)},
    mode_scores={name: float(score) for name, score in zip(("NOOP", "POINT", "CLICK", "HOTKEY"), mode_values, strict=True)},
    safety_stop_score=raw[fields["safety_stop_score"]],
    recovery_score=raw[fields["recovery_score"]],
    target_x_norm=raw[fields["target_x_norm"]],
    target_y_norm=raw[fields["target_y_norm"]],
    drag_score=raw[fields["drag_score"]],
    release_score=raw[fields["release_score"]],
    policy_confidence=raw[fields["policy_confidence"]],
  )
