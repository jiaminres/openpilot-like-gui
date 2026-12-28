from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field, replace
import inspect
from typing import Any
from guipilot.action_representation import NATIVE_HISTORY_PAD_ID, NATIVE_TEXT_V1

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

from guipilot.models.gui_tokens import GUI_ACTION_STEP_BEGIN

INTENTION_MODES = frozenset({"optional", "disabled", "required"})

@dataclass(slots=True)
class QwenActionLogitsProvider:
  # model 是可调用 Qwen/GuiVLAModel；这里只要求它返回 logits 或带 logits 字段的对象。
  model: Any

  # prompt_token_ids 是固定上下文 token，不包含本轮正在生成的 action 前缀。
  prompt_token_ids: tuple[int, ...]

  # device 是本次推理张量所在设备。
  device: torch.device

  # attention_mask_token 默认全 1，表示 prompt 和已生成前缀都是有效 token。
  attention_mask_token: int = 1

  # frame_indices 与历史视觉 Slot 一一对应；空 tuple 表示没有历史视觉输入。
  frame_indices: tuple[int, ...] = ()

  # history_clips 是 openpilot_like 历史视觉输入，可为 [1, M, C, H, W] 或 [1, C, H, W]。
  history_clips: torch.Tensor | None = None

  # static_model_kwargs 保存调用模型时需要稳定传入的额外参数，例如 native image tensors。
  static_model_kwargs: dict[str, Any] = field(default_factory=dict)

  # base_mm_token_type_ids marks native image placeholders in the fixed prompt.
  base_mm_token_type_ids: torch.Tensor | None = None

  # use_incremental_cache enables per-action-token cache reuse within one assistant turn.
  use_incremental_cache: bool = False
  history_memory_positions: tuple[int, ...] = ()

  # Cache state is request-local; a new provider is built for every runtime observation.
  _past_key_values: Any = field(default=None, init=False, repr=False)
  _cached_input_ids: tuple[int, ...] = field(default=(), init=False, repr=False)
  _cache_supported: bool = field(default=False, init=False, repr=False)

  def __post_init__(self) -> None:
    self._cache_supported = bool(self.use_incremental_cache and _accepts_incremental_cache(self.model))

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
    mm_token_type_ids: torch.Tensor | None = None,
    device: str | torch.device = "cpu",
    use_incremental_cache: bool = False,
  ) -> "QwenActionLogitsProvider":
    # Prompt Token 与视觉帧序号在构造时拆成 Provider 真正需要的两个不可变字段。
    prompt_token_ids = tuple(int(token_id) for token_id in prompt.token_ids)
    if not prompt_token_ids:
      raise ValueError("prompt token_ids cannot be empty")
    if prompt.action_representation == NATIVE_TEXT_V1:
      positions = prompt.visual_memory_pad_positions
      if (len(positions) != len(prompt.frame_indices) or len(set(positions)) != len(positions)
          or any(type(index) is not int or not 0 <= index < len(prompt_token_ids)
                 or prompt_token_ids[index] != NATIVE_HISTORY_PAD_ID for index in positions)):
        raise ValueError("native history requires exact, distinct vision-pad slot positions")

    return cls(
      model=model,
      prompt_token_ids=prompt_token_ids,
      device=torch.device(device),
      frame_indices=tuple(int(frame_index) for frame_index in prompt.frame_indices),
      history_clips=history_clips,
      static_model_kwargs=dict(model_kwargs or {}),
      base_mm_token_type_ids=mm_token_type_ids,
      use_incremental_cache=use_incremental_cache,
      history_memory_positions=(prompt.visual_memory_pad_positions
        if prompt.action_representation == NATIVE_TEXT_V1 else ()),
    )

  def __call__(self, request: GuiActionLogitsRequest) -> torch.Tensor:
    # complete_ids 是无 cache 参考路径始终使用的完整 prompt + generated prefix。
    complete_ids = self.prompt_token_ids + request.prefix_token_ids

    # 增量 cache 只能复用当前完整序列的严格前缀，任何偏离都退回无 cache 参考路径。
    use_cached_prefix = bool(
      self._cache_supported
      and self._past_key_values is not None
      and self._cached_input_ids
      and complete_ids[: len(self._cached_input_ids)] == self._cached_input_ids
      and len(complete_ids) > len(self._cached_input_ids)
    )
    model_token_ids = complete_ids[len(self._cached_input_ids) :] if use_cached_prefix else complete_ids
    if not use_cached_prefix:
      self._past_key_values = None
      self._cached_input_ids = ()

    input_ids = torch.tensor(
      [model_token_ids],
      dtype=torch.long,
      device=self.device,
    )

    # Cache path仍传完整可见长度 mask；无 cache 时它与 input_ids 等长。
    attention_mask = torch.full(
      (1, len(complete_ids)),
      self.attention_mask_token,
      dtype=torch.long,
      device=self.device,
    )

    # 视觉张量只在完整 prompt forward 中发送；增量 token 只读取已提交 cache。
    model_kwargs = self._build_model_kwargs(
      generated_prefix_length=len(request.prefix_token_ids),
      incremental=use_cached_prefix,
      incremental_token_count=len(model_token_ids),
    )
    if self._cache_supported:
      model_kwargs["use_cache"] = True
      model_kwargs["past_key_values"] = self._past_key_values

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

    if self._cache_supported:
      returned_cache = getattr(outputs, "past_key_values", None)
      if returned_cache is None:
        # This call is still a correct full-prefix result; later requests use the reference path.
        self._cache_supported = False
        self._past_key_values = None
        self._cached_input_ids = ()
      else:
        self._past_key_values = returned_cache
        self._cached_input_ids = complete_ids

    # 返回最后一个 token 位置的 vocab logits。
    return logits[0, -1, :]

  def _build_model_kwargs(
    self,
    *,
    generated_prefix_length: int,
    incremental: bool,
    incremental_token_count: int,
  ) -> dict[str, Any]:
    # reserved 是 provider 自己管理的模型参数，外部 static_model_kwargs 不能覆盖。
    reserved = {
      "input_ids",
      "attention_mask",
      "logits_to_keep",
      "history_clips",
      "frame_indices",
      "mm_token_type_ids",
      "past_key_values",
      "use_cache",
      "position_ids",
      "history_memory_mask",
    }

    # 检查外部 kwargs 是否试图覆盖 provider 管理参数。
    overlap = reserved.intersection(self.static_model_kwargs)
    if overlap:
      names = ", ".join(sorted(overlap))
      raise ValueError(f"static model_kwargs cannot override provider-managed arguments: {names}")

    # Filter BEFORE transfers: removing an image after .to(cuda) would still
    # upload the entire original image on every generated token, unseen by the
    # model-argument trace. Native inputs belong only to the full prefill.
    omitted = {"pixel_values", "pixel_values_videos", "image_grid_thw", "video_grid_thw"} if incremental else set()
    model_kwargs = {key: _to_device(value, self.device)
                    for key, value in self.static_model_kwargs.items() if key not in omitted}

    if self.base_mm_token_type_ids is not None:
      base_mm = self.base_mm_token_type_ids
      if base_mm.ndim != 2 or base_mm.shape[0] != 1 or base_mm.shape[1] != len(self.prompt_token_ids):
        raise ValueError("mm_token_type_ids must have shape [1, prompt_token_count]")
      if incremental:
        model_kwargs["mm_token_type_ids"] = torch.zeros(
          (1, incremental_token_count), dtype=torch.int32, device=self.device
        )
      else:
        base_mm = base_mm.to(device=self.device, dtype=torch.int32)
        suffix = torch.zeros(
          (1, generated_prefix_length), dtype=torch.int32, device=self.device
        )
        model_kwargs["mm_token_type_ids"] = torch.cat((base_mm, suffix), dim=1)

    if incremental and self._past_key_values is not None:
      rope_deltas = getattr(self._past_key_values, "guipilot_mrope_deltas", None)
      if rope_deltas is not None:
        positions = torch.arange(
          len(self._cached_input_ids),
          len(self._cached_input_ids) + incremental_token_count,
          dtype=torch.long,
          device=self.device,
        ).view(1, 1, -1).expand(3, 1, -1)
        if rope_deltas.ndim != 2 or rope_deltas.shape[0] != 1:
          raise ValueError("cached MRoPE delta must have shape [1, 1]")
        model_kwargs["position_ids"] = positions + rope_deltas.to(self.device).view(1, 1, 1)

    # 没有历史视觉时，prompt 也不能声明待替换的历史 memory slot。
    if self.history_clips is None:
      if self.frame_indices:
        raise ValueError("visual memory slots require history_clips")
      return model_kwargs

    if incremental:
      return model_kwargs

    if self.history_memory_positions:
      if len(self.history_memory_positions) != len(self.frame_indices):
        raise ValueError("explicit history memory positions do not match frame indices")
      memory_mask = torch.zeros((1, len(self.prompt_token_ids) + generated_prefix_length),
                                dtype=torch.bool, device=self.device)
      for position in self.history_memory_positions:
        if type(position) is not int or not 0 <= position < len(self.prompt_token_ids):
          raise ValueError("history memory position is outside the fixed prompt")
        memory_mask[0, position] = True
      model_kwargs["history_memory_mask"] = memory_mask

    # 校验 history_clips 形状和 Prompt 提供的帧序号数量一致。
    _validate_history_clips(self.history_clips, len(self.frame_indices))

    # Only an explicit capability permits CPU history. The production runtime
    # streams it through its bounded encoder chunks; generic external models
    # retain the original provider-managed transfer contract.
    accepts_cpu_history = getattr(self.model, "supports_cpu_history_clips", False) is True
    model_kwargs["history_clips"] = (
      self.history_clips if accepts_cpu_history and self.history_clips.device.type == "cpu"
      else self.history_clips.to(self.device)
    )

    # frame_indices 形状 [1, M]，与 history_clips 的 Slot 维一一对应。
    model_kwargs["frame_indices"] = torch.tensor(
      [self.frame_indices],
      dtype=torch.long,
      device=self.device,
    )
    return model_kwargs


def generate_gui_action_from_model(
  model: Any,
  prompt_token_ids: Sequence[int],
  *,
  decode_config: GuiActionDecodeConfig | None = None,
  controller: GuiActionTokenController | None = None,
  device: str | torch.device = "cpu",
  include_empty_intention: bool | None = None,
  intention_mode: str = "optional",
  max_intention_tokens: int = 64,
  intention_separator_token_ids: Sequence[int] = (),
) -> GuiActionDecodeResult:
  # 纯 token prompt 入口，适合测试或已经手工构造好 prompt token 的调用方。
  provider = QwenActionLogitsProvider.from_sequences(model, prompt_token_ids, device=device)

  return _generate_action_with_intention(
    provider,
    decode_config=decode_config,
    controller=controller,
    include_empty_intention=include_empty_intention,
    intention_mode=intention_mode,
    max_intention_tokens=max_intention_tokens,
    intention_separator_token_ids=intention_separator_token_ids,
  )


def generate_gui_action_from_prompt(
  model: Any,
  prompt: GuiPrompt,
  *,
  history_clips: torch.Tensor | None = None,
  model_kwargs: dict[str, Any] | None = None,
  mm_token_type_ids: torch.Tensor | None = None,
  decode_config: GuiActionDecodeConfig | None = None,
  controller: GuiActionTokenController | None = None,
  device: str | torch.device = "cpu",
  include_empty_intention: bool | None = None,
  use_incremental_cache: bool = False,
  intention_mode: str = "optional",
  max_intention_tokens: int = 64,
  intention_separator_token_ids: Sequence[int] = (),
) -> GuiActionDecodeResult:
  # 结构化 prompt 入口，可以同时传入历史视觉 clips 和 native image kwargs。
  provider = QwenActionLogitsProvider.from_prompt(
    model,
    prompt,
    history_clips=history_clips,
    model_kwargs=model_kwargs,
    mm_token_type_ids=mm_token_type_ids,
    device=device,
    use_incremental_cache=use_incremental_cache,
  )

  return _generate_action_with_intention(
    provider,
    decode_config=decode_config,
    controller=controller,
    include_empty_intention=include_empty_intention,
    intention_mode=intention_mode,
    max_intention_tokens=max_intention_tokens,
    intention_separator_token_ids=intention_separator_token_ids,
  )


def _generate_action_with_intention(
  provider: QwenActionLogitsProvider,
  *,
  decode_config: GuiActionDecodeConfig | None,
  controller: GuiActionTokenController | None,
  include_empty_intention: bool | None,
  intention_mode: str,
  max_intention_tokens: int,
  intention_separator_token_ids: Sequence[int],
) -> GuiActionDecodeResult:
  """Legacy expanded vocabulary: an ordinary text prefix ends at the first GUI step.

  An extended control row cannot appear inside ordinary text. No extra
  intention rows, placeholders or classifier are needed.
  """
  cfg = decode_config or GuiActionDecodeConfig()
  if intention_mode not in INTENTION_MODES or type(max_intention_tokens) is not int or max_intention_tokens < 0:
    raise ValueError("Invalid intention mode or max_intention_tokens")
  if include_empty_intention is not None or cfg.pre_action_token_ids or intention_mode == "disabled":
    return decode_gui_action_from_provider(provider, config=cfg, controller=controller)
  if intention_mode == "optional" and getattr(provider.model, "train_start_tokens", True) is False:
    raise ValueError("Start-token loss was masked: select disabled or required intention mode")

  prefix = []
  for _ in range(max_intention_tokens + len(intention_separator_token_ids) + 1):
    logits = provider(GuiActionLogitsRequest("text_or_action", tuple(prefix), ()))
    if not torch.isfinite(logits).all().item():
      raise ValueError("Non-finite action logits")
    # Without a tokenizer-provided text/action boundary there is only one
    # valid start in the extended-vocabulary compatibility decoder.
    direct_only = not intention_separator_token_ids and intention_mode == "optional"
    selected = GUI_ACTION_STEP_BEGIN if direct_only else int(logits.argmax().item())
    if selected == GUI_ACTION_STEP_BEGIN:
      if not prefix and intention_mode == "required":
        raise ValueError("Expected an intent before the first step")
      if prefix and intention_separator_token_ids:
        sep = tuple(intention_separator_token_ids)
        if tuple(prefix[-len(sep):]) != sep:
          raise ValueError("Missing newline after intent")
      return decode_gui_action_from_provider(
        provider, config=replace(cfg, pre_action_token_ids=tuple(prefix)), controller=controller)
    if not 0 <= selected < 248044:
      raise ValueError("Unexpected control before GUI step")
    prefix.append(selected)
  raise ValueError("intention exceeded max_intention_tokens")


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


def _accepts_incremental_cache(model: Any) -> bool:
  """Return True only when the callable advertises cache keywords or **kwargs."""

  try:
    # Cancellation wrappers preserve __wrapped__; inspect the actual model's
    # contract, not function.__call__(*args, **kwargs), which accepts anything.
    underlying = inspect.unwrap(model)
    target = getattr(underlying, "forward", None) or underlying
    if not callable(target):
      return False
    parameters = inspect.signature(target).parameters.values()
  except (TypeError, ValueError):
    return False
  names = {parameter.name for parameter in parameters}
  return (
    "past_key_values" in names
    and "use_cache" in names
  ) or any(parameter.kind is inspect.Parameter.VAR_KEYWORD for parameter in parameters)
