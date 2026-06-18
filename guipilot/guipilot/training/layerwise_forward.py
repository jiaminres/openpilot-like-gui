from __future__ import annotations

from types import SimpleNamespace
from typing import Any, Protocol

import torch

from guipilot.models.qwen_gui_vla import GuiVLAModel


class LayerResidentController(Protocol):
  def ensure_layer_resident(self, layer_index: int) -> Any:
    ...


def gui_vla_layerwise_forward(
  model: GuiVLAModel,
  *,
  input_ids: torch.LongTensor,
  attention_mask: torch.Tensor | None = None,
  labels: torch.LongTensor | None = None,
  history_clips: torch.Tensor | None = None,
  frame_indices: torch.LongTensor | None = None,
  dt_buckets: torch.LongTensor | None = None,
  position_ids: torch.LongTensor | None = None,
  past_key_values: Any = None,
  use_cache: bool | None = None,
  logits_to_keep: int | torch.Tensor = 0,
  resident_controller: LayerResidentController | None = None,
  allow_grad_with_residency: bool = False,
  pixel_values: torch.Tensor | None = None,
  pixel_values_videos: torch.Tensor | None = None,
  image_grid_thw: torch.LongTensor | None = None,
  video_grid_thw: torch.LongTensor | None = None,
  mm_token_type_ids: torch.IntTensor | None = None,
  **kwargs: Any,
) -> SimpleNamespace:
  """Run the GUI VLA model by stepping through language layers explicitly."""

  if resident_controller is not None and torch.is_grad_enabled() and not allow_grad_with_residency:
    raise RuntimeError(
      "resident layerwise forward with autograd is not safe yet; "
      "use torch.inference_mode() or implement checkpointed recompute training"
    )

  qwen = model.qwen
  inputs_embeds, position_ids = prepare_qwen_layerwise_inputs_embeds(
    model,
    input_ids=input_ids,
    attention_mask=attention_mask,
    position_ids=position_ids,
    past_key_values=past_key_values,
    history_clips=history_clips,
    frame_indices=frame_indices,
    dt_buckets=dt_buckets,
    pixel_values=pixel_values,
    pixel_values_videos=pixel_values_videos,
    image_grid_thw=image_grid_thw,
    video_grid_thw=video_grid_thw,
    mm_token_type_ids=mm_token_type_ids,
    **kwargs,
  )
  text_model = getattr(getattr(qwen, "model", None), "language_model", None)
  if text_model is None:
    raise TypeError("model.qwen must expose model.language_model")

  if hasattr(text_model, "rotary_emb") and hasattr(text_model, "_update_linear_attn_mask"):
    return _qwen_moe_layerwise_forward(
      qwen,
      text_model=text_model,
      inputs_embeds=inputs_embeds,
      attention_mask=attention_mask,
      labels=labels,
      position_ids=position_ids,
      past_key_values=past_key_values,
      use_cache=use_cache,
      logits_to_keep=logits_to_keep,
      resident_controller=resident_controller,
      **kwargs,
    )

  return _tiny_layerwise_forward(
    qwen,
    text_model=text_model,
    inputs_embeds=inputs_embeds,
    labels=labels,
    logits_to_keep=logits_to_keep,
    resident_controller=resident_controller,
  )


def _qwen_moe_layerwise_forward(
  qwen: torch.nn.Module,
  *,
  text_model: torch.nn.Module,
  inputs_embeds: torch.Tensor,
  attention_mask: torch.Tensor | None,
  labels: torch.LongTensor | None,
  position_ids: torch.LongTensor | None,
  past_key_values: Any,
  use_cache: bool | None,
  logits_to_keep: int | torch.Tensor,
  resident_controller: LayerResidentController | None,
  **kwargs: Any,
) -> SimpleNamespace:
  try:
    from transformers.models.qwen3_5_moe import modeling_qwen3_5_moe as qwen_moe
  except ImportError as exc:
    raise RuntimeError("transformers qwen3_5_moe internals are required for layerwise forward") from exc

  config = text_model.config
  if use_cache and past_key_values is None:
    past_key_values = qwen_moe.DynamicCache(config=config)

  if position_ids is None:
    past_seen_tokens = past_key_values.get_seq_length() if past_key_values is not None else 0
    position_ids = torch.arange(inputs_embeds.shape[1], device=inputs_embeds.device) + past_seen_tokens
    position_ids = position_ids.view(1, 1, -1).expand(4, inputs_embeds.shape[0], -1)
  elif position_ids.ndim == 2:
    position_ids = position_ids[None, ...].expand(4, position_ids.shape[0], -1)

  if position_ids.ndim == 3 and position_ids.shape[0] == 4:
    text_position_ids = position_ids[0]
    rope_position_ids = position_ids[1:]
  else:
    text_position_ids = None
    rope_position_ids = position_ids

  causal_mask = qwen_moe.create_causal_mask(
    config=config,
    inputs_embeds=inputs_embeds,
    attention_mask=attention_mask,
    past_key_values=past_key_values,
    position_ids=text_position_ids,
  )
  linear_attn_mask = text_model._update_linear_attn_mask(attention_mask, past_key_values)

  hidden_states = inputs_embeds
  position_embeddings = text_model.rotary_emb(hidden_states, rope_position_ids)
  layer_types = tuple(getattr(config, "layer_types", ()))
  num_layers = int(getattr(config, "num_hidden_layers"))
  for layer_index, decoder_layer in enumerate(text_model.layers[:num_layers]):
    if resident_controller is not None:
      resident_controller.ensure_layer_resident(layer_index)
    layer_type = layer_types[layer_index] if layer_types else getattr(decoder_layer, "layer_type", "full_attention")
    layer_mask = linear_attn_mask if layer_type == "linear_attention" else causal_mask
    hidden_states = decoder_layer(
      hidden_states,
      position_embeddings=position_embeddings,
      attention_mask=layer_mask,
      position_ids=text_position_ids,
      past_key_values=past_key_values,
      use_cache=use_cache,
      **kwargs,
    )

  hidden_states = text_model.norm(hidden_states)
  slice_indices = slice(-logits_to_keep, None) if isinstance(logits_to_keep, int) else logits_to_keep
  logits = qwen.lm_head(hidden_states[:, slice_indices, :])
  loss = None
  if labels is not None:
    loss = qwen.loss_function(logits=logits, labels=labels, vocab_size=qwen.config.text_config.vocab_size)

  return SimpleNamespace(
    loss=loss,
    logits=logits,
    past_key_values=past_key_values,
    hidden_states=hidden_states,
    attentions=None,
    router_logits=None,
  )


def prepare_qwen_layerwise_inputs_embeds(
  model: GuiVLAModel,
  *,
  input_ids: torch.LongTensor,
  attention_mask: torch.Tensor | None = None,
  position_ids: torch.LongTensor | None = None,
  past_key_values: Any = None,
  history_clips: torch.Tensor | None = None,
  frame_indices: torch.LongTensor | None = None,
  dt_buckets: torch.LongTensor | None = None,
  pixel_values: torch.Tensor | None = None,
  pixel_values_videos: torch.Tensor | None = None,
  image_grid_thw: torch.LongTensor | None = None,
  video_grid_thw: torch.LongTensor | None = None,
  mm_token_type_ids: torch.IntTensor | None = None,
  **kwargs: Any,
) -> tuple[torch.Tensor, torch.LongTensor | None]:
  inputs_embeds = model.prepare_inputs_embeds(
    input_ids=input_ids,
    history_clips=history_clips,
    frame_indices=frame_indices,
    dt_buckets=dt_buckets,
  )
  qwen = model.qwen
  qwen_model = getattr(qwen, "model", None)
  if pixel_values is not None:
    image_embeds = _qwen_native_image_embeds(qwen, pixel_values, image_grid_thw, inputs_embeds, **kwargs)
    image_mask, _ = _qwen_placeholder_mask(qwen_model, input_ids, inputs_embeds, image_features=image_embeds)
    inputs_embeds = inputs_embeds.masked_scatter(image_mask, image_embeds)
  if pixel_values_videos is not None:
    video_embeds = _qwen_native_video_embeds(qwen, pixel_values_videos, video_grid_thw, inputs_embeds, **kwargs)
    _, video_mask = _qwen_placeholder_mask(qwen_model, input_ids, inputs_embeds, video_features=video_embeds)
    inputs_embeds = inputs_embeds.masked_scatter(video_mask, video_embeds)
  if position_ids is None and _has_native_qwen_visual_inputs(
    pixel_values=pixel_values,
    pixel_values_videos=pixel_values_videos,
    image_grid_thw=image_grid_thw,
    video_grid_thw=video_grid_thw,
  ):
    if qwen_model is None or not hasattr(qwen_model, "compute_3d_position_ids"):
      raise NotImplementedError("native Qwen visual inputs require qwen.model.compute_3d_position_ids")
    position_ids = qwen_model.compute_3d_position_ids(
      input_ids=input_ids,
      inputs_embeds=inputs_embeds,
      image_grid_thw=image_grid_thw,
      video_grid_thw=video_grid_thw,
      attention_mask=attention_mask,
      past_key_values=past_key_values,
      mm_token_type_ids=mm_token_type_ids,
    )
  return inputs_embeds, position_ids


def split_qwen_text_and_rope_position_ids(
  *,
  position_ids: torch.LongTensor | None,
  batch_size: int,
  seq_len: int,
  device: torch.device,
) -> tuple[torch.LongTensor | None, torch.LongTensor]:
  if position_ids is None:
    text_position_ids = torch.arange(seq_len, device=device, dtype=torch.long).view(1, -1).expand(batch_size, -1)
    rope_position_ids = text_position_ids.unsqueeze(0).expand(3, batch_size, seq_len)
    return text_position_ids, rope_position_ids
  if position_ids.ndim == 2:
    text_position_ids = position_ids
    rope_position_ids = position_ids.unsqueeze(0).expand(3, position_ids.shape[0], position_ids.shape[1])
    return text_position_ids, rope_position_ids
  if position_ids.ndim == 3 and position_ids.shape[0] == 4:
    return position_ids[0], position_ids[1:]
  return None, position_ids


def _qwen_native_image_embeds(
  qwen: torch.nn.Module,
  pixel_values: torch.Tensor,
  image_grid_thw: torch.LongTensor | None,
  inputs_embeds: torch.Tensor,
  **kwargs: Any,
) -> torch.Tensor:
  if image_grid_thw is None:
    raise ValueError("image_grid_thw is required when pixel_values are provided")
  if not hasattr(qwen, "get_image_features"):
    raise NotImplementedError("native Qwen visual inputs require qwen.get_image_features")
  _ensure_qwen_native_visual_device(qwen, pixel_values.device)
  image_outputs = qwen.get_image_features(pixel_values, image_grid_thw, return_dict=True, **kwargs)
  return torch.cat(image_outputs.pooler_output, dim=0).to(inputs_embeds.device, inputs_embeds.dtype)


def _qwen_native_video_embeds(
  qwen: torch.nn.Module,
  pixel_values_videos: torch.Tensor,
  video_grid_thw: torch.LongTensor | None,
  inputs_embeds: torch.Tensor,
  **kwargs: Any,
) -> torch.Tensor:
  if video_grid_thw is None:
    raise ValueError("video_grid_thw is required when pixel_values_videos are provided")
  if not hasattr(qwen, "get_video_features"):
    raise NotImplementedError("native Qwen visual inputs require qwen.get_video_features")
  _ensure_qwen_native_visual_device(qwen, pixel_values_videos.device)
  video_outputs = qwen.get_video_features(pixel_values_videos, video_grid_thw, return_dict=True, **kwargs)
  return torch.cat(video_outputs.pooler_output, dim=0).to(inputs_embeds.device, inputs_embeds.dtype)


def _qwen_placeholder_mask(
  qwen_model: torch.nn.Module | None,
  input_ids: torch.LongTensor,
  inputs_embeds: torch.Tensor,
  *,
  image_features: torch.Tensor | None = None,
  video_features: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
  if qwen_model is None or not hasattr(qwen_model, "get_placeholder_mask"):
    raise NotImplementedError("native Qwen visual inputs require qwen.model.get_placeholder_mask")
  return qwen_model.get_placeholder_mask(
    input_ids,
    inputs_embeds=inputs_embeds,
    image_features=image_features,
    video_features=video_features,
  )


def _ensure_qwen_native_visual_device(qwen: torch.nn.Module, device: torch.device) -> None:
  qwen_model = getattr(qwen, "model", None)
  visual = getattr(qwen_model, "visual", None)
  if visual is None:
    return
  if any(parameter.is_meta for parameter in visual.parameters()):
    raise RuntimeError("Qwen native visual parameters are still on meta device")
  if _module_needs_device_transfer(visual, device):
    visual.to(device=device)


def _module_needs_device_transfer(module: torch.nn.Module, device: torch.device) -> bool:
  for tensor in tuple(module.parameters()) + tuple(module.buffers()):
    if tensor.is_meta:
      return True
    if tensor.device != device:
      return True
  return False


def _has_native_qwen_visual_inputs(
  *,
  pixel_values: torch.Tensor | None,
  pixel_values_videos: torch.Tensor | None,
  image_grid_thw: torch.LongTensor | None,
  video_grid_thw: torch.LongTensor | None,
) -> bool:
  return any(value is not None for value in (pixel_values, pixel_values_videos, image_grid_thw, video_grid_thw))


def _tiny_layerwise_forward(
  qwen: torch.nn.Module,
  *,
  text_model: torch.nn.Module,
  inputs_embeds: torch.Tensor,
  labels: torch.LongTensor | None,
  logits_to_keep: int | torch.Tensor,
  resident_controller: LayerResidentController | None,
) -> SimpleNamespace:
  hidden_states = inputs_embeds
  for layer_index, layer in enumerate(text_model.layers):
    if resident_controller is not None:
      resident_controller.ensure_layer_resident(layer_index)
    hidden_states = hidden_states + layer(hidden_states)

  if isinstance(logits_to_keep, int) and logits_to_keep > 0:
    hidden_for_logits = hidden_states[:, -logits_to_keep:, :]
    labels_for_loss = labels[:, -logits_to_keep:] if labels is not None else None
  else:
    hidden_for_logits = hidden_states
    labels_for_loss = labels

  logits = qwen.lm_head(hidden_for_logits)
  loss = None
  if labels_for_loss is not None:
    if logits.shape[1] == labels_for_loss.shape[1] and logits.shape[1] > 1:
      logits_for_loss = logits[:, :-1, :]
      labels_for_loss = labels_for_loss[:, 1:]
    else:
      logits_for_loss = logits
    loss = torch.nn.functional.cross_entropy(
      logits_for_loss.reshape(-1, logits.shape[-1]),
      labels_for_loss.reshape(-1),
      ignore_index=-100,
    )

  return SimpleNamespace(logits=logits, loss=loss, hidden_states=hidden_states, past_key_values=None)
