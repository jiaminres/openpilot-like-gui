from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field, replace
from typing import Any

import torch

from guipilot.actions import (
  GuiActionDecodeConfig,
  GuiActionDecodeResult,
  GuiActionLogitsRequest,
  GuiActionTokenController,
  decode_gui_action_from_provider,
)
from guipilot.inference.prompt import GuiPrompt
from guipilot.models.gui_tokens import empty_intention_token_ids


@dataclass(frozen=True, slots=True)
class QwenActionLogitsProvider:
  model: Any
  prompt_token_ids: tuple[int, ...]
  device: torch.device
  attention_mask_token: int = 1
  prompt: GuiPrompt | None = None
  history_clips: torch.Tensor | None = None
  static_model_kwargs: dict[str, Any] = field(default_factory=dict)

  @classmethod
  def from_sequences(
    cls,
    model: Any,
    prompt_token_ids: Sequence[int],
    *,
    device: str | torch.device = "cpu",
  ) -> "QwenActionLogitsProvider":
    prompt = tuple(int(token_id) for token_id in prompt_token_ids)
    if not prompt:
      raise ValueError("prompt_token_ids cannot be empty")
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
    provider = cls.from_sequences(model, prompt.token_ids, device=device)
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
    input_ids = torch.tensor(
      [self.prompt_token_ids + request.prefix_token_ids],
      dtype=torch.long,
      device=self.device,
    )
    attention_mask = torch.full_like(input_ids, self.attention_mask_token)
    model_kwargs = self._build_model_kwargs()
    with torch.inference_mode():
      outputs = self.model(input_ids=input_ids, attention_mask=attention_mask, logits_to_keep=1, **model_kwargs)
    logits = getattr(outputs, "logits", outputs)
    if logits.ndim != 3:
      raise ValueError("model logits must have shape [batch, seq, vocab]")
    if logits.shape[0] != 1:
      raise ValueError("QwenActionLogitsProvider currently supports batch size 1")
    return logits[0, -1, :]

  def _build_model_kwargs(self) -> dict[str, Any]:
    reserved = {"input_ids", "attention_mask", "logits_to_keep", "history_clips", "frame_indices", "dt_buckets"}
    overlap = reserved.intersection(self.static_model_kwargs)
    if overlap:
      names = ", ".join(sorted(overlap))
      raise ValueError(f"static model_kwargs cannot override provider-managed arguments: {names}")

    model_kwargs = {key: _to_device(value, self.device) for key, value in self.static_model_kwargs.items()}
    if self.history_clips is None:
      return model_kwargs
    if self.prompt is None:
      raise ValueError("history_clips require a GuiPrompt")
    _validate_history_clips(self.history_clips, self.prompt.visual_memory_count)
    model_kwargs["history_clips"] = self.history_clips.to(self.device)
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
  provider = QwenActionLogitsProvider.from_sequences(model, prompt_token_ids, device=device)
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
  provider = QwenActionLogitsProvider.from_prompt(
    model,
    prompt,
    history_clips=history_clips,
    model_kwargs=model_kwargs,
    device=device,
  )
  return decode_gui_action_from_provider(
    provider,
    config=_decode_config_with_default_intention(decode_config, include_empty_intention),
    controller=controller,
  )


def _decode_config_with_default_intention(
  decode_config: GuiActionDecodeConfig | None,
  include_empty_intention: bool,
) -> GuiActionDecodeConfig | None:
  if not include_empty_intention:
    return decode_config
  prefix = empty_intention_token_ids()
  if decode_config is None:
    return GuiActionDecodeConfig(pre_action_token_ids=prefix)
  if decode_config.pre_action_token_ids:
    return decode_config
  return replace(decode_config, pre_action_token_ids=prefix)


def _validate_history_clips(history_clips: torch.Tensor, visual_memory_count: int) -> None:
  if visual_memory_count <= 0:
    raise ValueError("history_clips require at least one visual memory slot in the prompt")
  if history_clips.ndim == 5:
    memory = history_clips.shape[1]
  elif history_clips.ndim == 4:
    memory = 1
  else:
    raise ValueError("history_clips must have shape B x M x C x H x W or B x C x H x W")
  if history_clips.shape[0] != 1:
    raise ValueError("QwenActionLogitsProvider currently supports history_clips batch size 1")
  if memory != visual_memory_count:
    raise ValueError(f"history_clips memory slots {memory} != prompt visual memory slots {visual_memory_count}")


def _to_device(value: Any, device: torch.device) -> Any:
  if isinstance(value, torch.Tensor):
    return value.to(device)
  return value
