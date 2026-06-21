from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field, replace
from typing import Any

import torch

# actions 模块提供受限 action 解码器和执行计划控制器。
from guipilot.actions import (
  GuiActionDecodeConfig,
  GuiActionDecodeResult,
  GuiActionLogitsRequest,
  GuiActionTokenController,
  decode_gui_action_from_provider,
)

# GuiPrompt 保存已经构造好的任务/历史/当前图像 token 上下文。
from guipilot.inference.prompt import GuiPrompt

# 空 intention token 用于保持推理输出格式与训练监督格式一致。
from guipilot.models.gui_tokens import empty_intention_token_ids


@dataclass(frozen=True, slots=True)
class QwenActionLogitsProvider:
  # model 是可调用 Qwen/GuiVLAModel；这里只要求它返回 logits 或带 logits 字段的对象。
  model: Any

  # prompt_token_ids 是固定上下文 token，不包含本轮正在生成的 action 前缀。
  prompt_token_ids: tuple[int, ...]

  # device 是本次推理张量所在设备。
  device: torch.device

  # attention_mask_token 默认全 1，表示 prompt 和已生成前缀都是有效 token。
  attention_mask_token: int = 1

  # prompt 保存结构化 prompt 元信息；有 history_clips 时需要读取 frame_indices/dt_buckets。
  prompt: GuiPrompt | None = None

  # history_clips 是 openpilot_like 历史视觉输入，可为 [1, M, C, H, W] 或 [1, C, H, W]。
  history_clips: torch.Tensor | None = None

  # static_model_kwargs 保存调用模型时需要稳定传入的额外参数，例如 native image tensors。
  static_model_kwargs: dict[str, Any] = field(default_factory=dict)

  @classmethod
  def from_sequences(
    cls,
    model: Any,
    prompt_token_ids: Sequence[int],
    *,
    device: str | torch.device = "cpu",
  ) -> "QwenActionLogitsProvider":
    # prompt_token_ids 规范化成 tuple[int]，避免外部序列后续被修改。
    prompt = tuple(int(token_id) for token_id in prompt_token_ids)

    # prompt 不能为空，否则模型没有上下文。
    if not prompt:
      raise ValueError("prompt_token_ids cannot be empty")

    # device 统一转 torch.device。
    return cls(model=model, prompt_token_ids=prompt, device=torch.device(device))

  @classmethod
  def from_prompt(
    cls,
    model: Any,
    prompt: GuiPrompt,
    *,
    history_clips: torch.Tensor | None = None,
    model_kwargs: dict[str, Any] | None = None,
    device: str | torch.device = "cpu",
  ) -> "QwenActionLogitsProvider":
    # 先复用 from_sequences 做 token 和 device 校验。
    provider = cls.from_sequences(model, prompt.token_ids, device=device)

    # 返回携带结构化 prompt、history clips 和静态模型参数的 provider。
    return cls(
      model=provider.model,
      prompt_token_ids=provider.prompt_token_ids,
      device=provider.device,
      attention_mask_token=provider.attention_mask_token,
      prompt=prompt,
      history_clips=history_clips,
      static_model_kwargs=dict(model_kwargs or {}),
    )

  def __call__(self, request: GuiActionLogitsRequest) -> torch.Tensor:
    # 每次请求都把固定 prompt 与当前已生成 prefix 拼接成 [1, T]。
    input_ids = torch.tensor(
      [self.prompt_token_ids + request.prefix_token_ids],
      dtype=torch.long,
      device=self.device,
    )

    # attention_mask 全 1，当前 provider 不处理 padding batch。
    attention_mask = torch.full_like(input_ids, self.attention_mask_token)

    # 构造由 provider 管理的 history/native 视觉参数。
    model_kwargs = self._build_model_kwargs()

    # 推理时不记录梯度，只需要最后一个位置的 logits。
    with torch.inference_mode():
      outputs = self.model(input_ids=input_ids, attention_mask=attention_mask, logits_to_keep=1, **model_kwargs)

    # 兼容直接返回 logits tensor 或返回带 logits 字段的对象。
    logits = getattr(outputs, "logits", outputs)

    # 期望 logits=[B, T_keep, vocab]。
    if logits.ndim != 3:
      raise ValueError("model logits must have shape [batch, seq, vocab]")

    # 当前 action provider 只支持单样本推理。
    if logits.shape[0] != 1:
      raise ValueError("QwenActionLogitsProvider currently supports batch size 1")

    # 返回最后一个 token 位置的 vocab logits。
    return logits[0, -1, :]

  def _build_model_kwargs(self) -> dict[str, Any]:
    # reserved 是 provider 自己管理的模型参数，外部 static_model_kwargs 不能覆盖。
    reserved = {"input_ids", "attention_mask", "logits_to_keep", "history_clips", "frame_indices", "dt_buckets"}

    # 检查外部 kwargs 是否试图覆盖 provider 管理参数。
    overlap = reserved.intersection(self.static_model_kwargs)
    if overlap:
      names = ", ".join(sorted(overlap))
      raise ValueError(f"static model_kwargs cannot override provider-managed arguments: {names}")

    # 其它静态参数递归移动到目标 device；这里主要处理 tensor。
    model_kwargs = {key: _to_device(value, self.device) for key, value in self.static_model_kwargs.items()}

    # 没有历史视觉时直接返回已有 kwargs。
    if self.history_clips is None:
      return model_kwargs

    # history_clips 需要结构化 prompt 提供 visual memory slot 元信息。
    if self.prompt is None:
      raise ValueError("history_clips require a GuiPrompt")

    # 校验 history_clips 形状和 prompt 中的 memory slot 数一致。
    _validate_history_clips(self.history_clips, self.prompt.visual_memory_count)

    # history_clips 写入模型 kwargs。
    model_kwargs["history_clips"] = self.history_clips.to(self.device)

    # frame_indices/dt_buckets 来自 prompt slot metadata，形状 [1, M]。
    model_kwargs["frame_indices"] = torch.tensor([self.prompt.frame_indices], dtype=torch.long, device=self.device)
    model_kwargs["dt_buckets"] = torch.tensor([self.prompt.dt_bucket_indices], dtype=torch.long, device=self.device)
    return model_kwargs


def generate_gui_action_from_model(
  model: Any,
  prompt_token_ids: Sequence[int],
  *,
  decode_config: GuiActionDecodeConfig | None = None,
  controller: GuiActionTokenController | None = None,
  device: str | torch.device = "cpu",
  include_empty_intention: bool = True,
) -> GuiActionDecodeResult:
  # 纯 token prompt 入口，适合测试或已经手工构造好 prompt token 的调用方。
  provider = QwenActionLogitsProvider.from_sequences(model, prompt_token_ids, device=device)

  # 受限解码器会逐 token 调用 provider 并生成合法 GUI action。
  return decode_gui_action_from_provider(
    provider,
    config=_decode_config_with_default_intention(decode_config, include_empty_intention),
    controller=controller,
  )


def generate_gui_action_from_prompt(
  model: Any,
  prompt: GuiPrompt,
  *,
  history_clips: torch.Tensor | None = None,
  model_kwargs: dict[str, Any] | None = None,
  decode_config: GuiActionDecodeConfig | None = None,
  controller: GuiActionTokenController | None = None,
  device: str | torch.device = "cpu",
  include_empty_intention: bool = True,
) -> GuiActionDecodeResult:
  # 结构化 prompt 入口，可以同时传入历史视觉 clips 和 native image kwargs。
  provider = QwenActionLogitsProvider.from_prompt(
    model,
    prompt,
    history_clips=history_clips,
    model_kwargs=model_kwargs,
    device=device,
  )

  # provider 模式让模型根据当前 prefix 逐步输出受限 action token。
  return decode_gui_action_from_provider(
    provider,
    config=_decode_config_with_default_intention(decode_config, include_empty_intention),
    controller=controller,
  )


def _decode_config_with_default_intention(
  decode_config: GuiActionDecodeConfig | None,
  include_empty_intention: bool,
) -> GuiActionDecodeConfig | None:
  # 不需要空 intention 时，保留调用方配置。
  if not include_empty_intention:
    return decode_config

  # 默认推理输出在 action 前补 <intention></intention>，与训练格式保持一致。
  prefix = empty_intention_token_ids()

  # 没有配置时创建只包含 pre_action_token_ids 的配置。
  if decode_config is None:
    return GuiActionDecodeConfig(pre_action_token_ids=prefix)

  # 调用方已经设置 pre_action_token_ids 时不覆盖。
  if decode_config.pre_action_token_ids:
    return decode_config

  # dataclass frozen，使用 replace 写入默认空 intention 前缀。
  return replace(decode_config, pre_action_token_ids=prefix)


def _validate_history_clips(history_clips: torch.Tensor, visual_memory_count: int) -> None:
  # prompt 必须至少有一个 visual memory slot，history_clips 才有可注入位置。
  if visual_memory_count <= 0:
    raise ValueError("history_clips require at least one visual memory slot in the prompt")

  # [B, M, C, H, W] 表示多个 memory slot。
  if history_clips.ndim == 5:
    memory = history_clips.shape[1]
  # [B, C, H, W] 简写表示单个 memory slot。
  elif history_clips.ndim == 4:
    memory = 1
  else:
    raise ValueError("history_clips must have shape B x M x C x H x W or B x C x H x W")

  # 当前 provider 只支持 batch=1。
  if history_clips.shape[0] != 1:
    raise ValueError("QwenActionLogitsProvider currently supports history_clips batch size 1")

  # 张量 memory slot 数必须和 prompt 中 <gui_frame_memory_pad> 数一致。
  if memory != visual_memory_count:
    raise ValueError(f"history_clips memory slots {memory} != prompt visual memory slots {visual_memory_count}")


def _to_device(value: Any, device: torch.device) -> Any:
  # tensor 参数移动到推理设备。
  if isinstance(value, torch.Tensor):
    return value.to(device)

  # 非 tensor 参数原样返回。
  return value
