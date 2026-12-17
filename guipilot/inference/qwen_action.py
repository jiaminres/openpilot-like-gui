from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field, replace
import inspect
from math import isfinite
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

# 空 intention token 用于保持推理输出格式与训练监督格式一致。
from guipilot.models.gui_tokens import (
  GUI_ACTION_STEP_BEGIN,
  INTENTION_BEGIN_TOKEN_ID,
  INTENTION_END_TOKEN_ID,
  empty_intention_token_ids,
)


# Qwen base BPE rows end before the added-token range beginning at 248044.
QWEN_BASE_TEXT_TOKEN_COUNT = 248_044
INTENTION_MODES = frozenset({"optional", "disabled", "required"})
INTENTION_TEXT_ALLOWED_TOKEN_IDS = tuple(range(QWEN_BASE_TEXT_TOKEN_COUNT)) + (INTENTION_END_TOKEN_ID,)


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
  if include_empty_intention is not None:
    # Compatibility is explicit; the default no longer inserts an untrained empty block.
    if include_empty_intention:
      resolved_config = _decode_config_with_default_intention(decode_config, True)
      return decode_gui_action_from_provider(provider, config=resolved_config, controller=controller)
    intention_mode = "disabled"
  if intention_mode not in INTENTION_MODES:
    raise ValueError(f"intention_mode must be one of {tuple(sorted(INTENTION_MODES))}")
  if intention_mode == "optional" and getattr(provider.model, "train_start_tokens", True) is False:
    raise ValueError("Start-token loss was masked: select disabled or required intention mode")
  if isinstance(max_intention_tokens, bool) or not isinstance(max_intention_tokens, int) or max_intention_tokens < 0:
    raise ValueError("max_intention_tokens must be a non-negative integer")
  if decode_config is not None and decode_config.pre_action_token_ids:
    return decode_gui_action_from_provider(provider, config=decode_config, controller=controller)

  prefix: list[int] = []
  if intention_mode == "required":
    prefix.append(INTENTION_BEGIN_TOKEN_ID)
  elif intention_mode == "optional":
    logits = provider(
      GuiActionLogitsRequest(
        state="intention_or_action",
        prefix_token_ids=(),
        allowed_token_ids=(GUI_ACTION_STEP_BEGIN, INTENTION_BEGIN_TOKEN_ID),
      )
    )
    selected = _select_finite_token(
      logits,
      (GUI_ACTION_STEP_BEGIN, INTENTION_BEGIN_TOKEN_ID),
      state="intention_or_action",
    )
    if selected == INTENTION_BEGIN_TOKEN_ID:
      prefix.append(selected)

  if prefix:
    text_allowed = INTENTION_TEXT_ALLOWED_TOKEN_IDS
    text_count = 0
    while True:
      logits = provider(
        GuiActionLogitsRequest(
          state=f"intention.token_{text_count}",
          prefix_token_ids=tuple(prefix),
          allowed_token_ids=text_allowed,
        )
      )
      selected = _select_finite_token(logits, text_allowed, state="intention")
      if selected == INTENTION_END_TOKEN_ID:
        prefix.append(selected)
        prefix.extend(_validated_prefix_ids(intention_separator_token_ids))
        break
      if text_count >= max_intention_tokens:
        raise ValueError("intention exceeded max_intention_tokens without an end token")
      prefix.append(selected)
      text_count += 1

  resolved_config = decode_config or GuiActionDecodeConfig()
  if prefix:
    resolved_config = replace(resolved_config, pre_action_token_ids=tuple(prefix))
  return decode_gui_action_from_provider(provider, config=resolved_config, controller=controller)


def _validated_prefix_ids(token_ids: Sequence[int]) -> tuple[int, ...]:
  output = []
  for index, token_id in enumerate(token_ids):
    if isinstance(token_id, bool) or not isinstance(token_id, int) or token_id < 0:
      raise ValueError(f"intention_separator_token_ids[{index}] must be a non-negative integer")
    output.append(int(token_id))
  return tuple(output)


def _select_finite_token(logits, allowed_token_ids: Sequence[int], *, state: str) -> int:
  if isinstance(logits, torch.Tensor):
    if logits.ndim != 1:
      raise ValueError(f"{state}: logits must be a one-dimensional vocabulary tensor")
    if allowed_token_ids is INTENTION_TEXT_ALLOWED_TOKEN_IDS:
      text_scores = logits[:QWEN_BASE_TEXT_TOKEN_COUNT]
      end_score = logits[INTENTION_END_TOKEN_ID].reshape(1)
      values = torch.cat((text_scores, end_score), dim=0)
      finite_mask = torch.isfinite(values)
      if not bool(finite_mask.any().item()):
        raise ValueError(f"{state}: logits contain no finite allowed token score")
      selected_index = int(values.masked_fill(~finite_mask, -torch.inf).argmax().item())
      return (
        INTENTION_END_TOKEN_ID
        if selected_index == QWEN_BASE_TEXT_TOKEN_COUNT
        else selected_index
      )
    allowed_tensor = torch.tensor(tuple(allowed_token_ids), dtype=torch.long, device=logits.device)
    values = logits.index_select(0, allowed_tensor)
    finite_mask = torch.isfinite(values)
    if not bool(finite_mask.any().item()):
      raise ValueError(f"{state}: logits contain no finite allowed token score")
    selected_index = int(values.masked_fill(~finite_mask, -torch.inf).argmax().item())
    return int(allowed_tensor[selected_index].item())

  scored: list[tuple[int, float]] = []
  for token_id in allowed_token_ids:
    if isinstance(logits, Mapping):
      value = logits.get(token_id, logits.get(str(token_id), float("-inf")))
    else:
      value = logits[token_id]
    if hasattr(value, "item"):
      value = value.item()
    score = float(value)
    if isfinite(score):
      scored.append((int(token_id), score))
  if not scored:
    raise ValueError(f"{state}: logits contain no finite allowed token score")
  return max(scored, key=lambda item: item[1])[0]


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
