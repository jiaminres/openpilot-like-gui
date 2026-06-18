from __future__ import annotations

from types import SimpleNamespace
from typing import Any, Protocol

import torch

from guipilot.models.qwen_gui_vla import GuiVLAModel


class LayerResidentController(Protocol):
  def ensure_layer_resident(self, layer_index: int) -> Any:
    # 确保指定 Qwen layer 的参数已经 materialize 到计算设备。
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
  """按语言模型层显式执行 GUI VLA forward，便于训练时逐层 materialize/evict。"""

  # resident_controller 在 autograd 开启时默认不安全，因为前向后可能立即 evict 参数。
  if resident_controller is not None and torch.is_grad_enabled() and not allow_grad_with_residency:
    # 要训练需要 checkpoint/recompute 语义显式保证参数生命周期。
    raise RuntimeError(
      "resident layerwise forward with autograd is not safe yet; "
      "use torch.inference_mode() or implement checkpointed recompute training"
    )

  # qwen 是底层 Qwen VL 模型。
  qwen = model.qwen
  # inputs_embeds 是融合文本 token、openpilot_like 历史视觉和 Qwen native 当前图像后的 embedding，形状 [B, T, hidden]。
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
  # text_model 是 Qwen 语言模型主体。
  text_model = getattr(getattr(qwen, "model", None), "language_model", None)
  # 生产路径要求 qwen.model.language_model 存在。
  if text_model is None:
    # 没有语言模型主体无法逐层执行。
    raise TypeError("model.qwen must expose model.language_model")

  # Qwen MoE/线性注意力实现具有 rotary_emb 和 _update_linear_attn_mask。
  if hasattr(text_model, "rotary_emb") and hasattr(text_model, "_update_linear_attn_mask"):
    # 进入生产 Qwen MoE layerwise forward 路径。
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

  # tiny 路径只服务单元测试/旧轻量模型兼容，不是生产训练路径。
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
  # 延迟导入 transformers 内部实现，避免非 Qwen 测试路径强依赖。
  try:
    # qwen_moe 提供 DynamicCache 和 create_causal_mask。
    from transformers.models.qwen3_5_moe import modeling_qwen3_5_moe as qwen_moe
  # 缺少内部模块时无法执行生产 Qwen layerwise 路径。
  except ImportError as exc:
    # 抛出明确错误，不 fallback 到错误路径。
    raise RuntimeError("transformers qwen3_5_moe internals are required for layerwise forward") from exc

  # config 是 Qwen text config，包含 layer_types 和 head/hidden 配置。
  config = text_model.config
  # use_cache=True 且没有外部 past_key_values 时创建 DynamicCache。
  if use_cache and past_key_values is None:
    # DynamicCache 将接收每层 full attention/linear attention 状态。
    past_key_values = qwen_moe.DynamicCache(config=config)

  # 没有 position_ids 时按当前序列长度和已有 cache 长度生成位置。
  if position_ids is None:
    # past_seen_tokens 是 cache 中已有 prefix token 数。
    past_seen_tokens = past_key_values.get_seq_length() if past_key_values is not None else 0
    # position_ids 初始形状 [T]。
    position_ids = torch.arange(inputs_embeds.shape[1], device=inputs_embeds.device) + past_seen_tokens
    # 扩展为 Qwen M-RoPE 需要的 [4, B, T]。
    position_ids = position_ids.view(1, 1, -1).expand(4, inputs_embeds.shape[0], -1)
  # 2D position_ids 表示普通文本位置 [B, T]。
  elif position_ids.ndim == 2:
    # 扩展为 [4, B, T]，第 0 维给 text position，后 3 维给 RoPE。
    position_ids = position_ids[None, ...].expand(4, position_ids.shape[0], -1)

  # Qwen native visual 输入会产生 [4, B, T] position_ids。
  if position_ids.ndim == 3 and position_ids.shape[0] == 4:
    # text_position_ids 形状 [B, T]，用于 causal mask。
    text_position_ids = position_ids[0]
    # rope_position_ids 形状 [3, B, T]，用于 M-RoPE。
    rope_position_ids = position_ids[1:]
  # 其他形状按 Qwen rotary_emb 的 rope position 直接传入。
  else:
    # 没有独立 text positions。
    text_position_ids = None
    # rope_position_ids 保持原 position_ids。
    rope_position_ids = position_ids

  # causal_mask 是 full attention 层使用的注意力 mask。
  causal_mask = qwen_moe.create_causal_mask(
    config=config,
    inputs_embeds=inputs_embeds,
    attention_mask=attention_mask,
    past_key_values=past_key_values,
    position_ids=text_position_ids,
  )
  # linear_attn_mask 是 linear attention 层使用的 mask。
  linear_attn_mask = text_model._update_linear_attn_mask(attention_mask, past_key_values)

  # hidden_states 初始为融合后的输入 embedding，形状 [B, T, hidden]。
  hidden_states = inputs_embeds
  # position_embeddings 是 rotary_emb 输出，供每层 attention 使用。
  position_embeddings = text_model.rotary_emb(hidden_states, rope_position_ids)
  # layer_types 指示每层 full_attention/linear_attention。
  layer_types = tuple(getattr(config, "layer_types", ()))
  # num_layers 是实际执行的 decoder layer 数量。
  num_layers = int(getattr(config, "num_hidden_layers"))
  # 按层顺序显式执行 decoder layer。
  for layer_index, decoder_layer in enumerate(text_model.layers[:num_layers]):
    # resident_controller 存在时，在执行该层前保证参数驻留。
    if resident_controller is not None:
      # 训练/推理的 resident manager 会在这里 materialize 对应 layer。
      resident_controller.ensure_layer_resident(layer_index)
    # layer_type 决定使用 full attention mask 还是 linear attention mask。
    layer_type = layer_types[layer_index] if layer_types else getattr(decoder_layer, "layer_type", "full_attention")
    # linear_attention 层使用 linear_attn_mask，否则使用 causal_mask。
    layer_mask = linear_attn_mask if layer_type == "linear_attention" else causal_mask
    # decoder_layer 输入/输出 hidden_states 形状均为 [B, T, hidden]。
    hidden_states = decoder_layer(
      hidden_states,
      position_embeddings=position_embeddings,
      attention_mask=layer_mask,
      position_ids=text_position_ids,
      past_key_values=past_key_values,
      use_cache=use_cache,
      **kwargs,
    )

  # 通过最终 RMSNorm/LayerNorm，形状保持 [B, T, hidden]。
  hidden_states = text_model.norm(hidden_states)
  # slice_indices 控制只保留最后 logits_to_keep 个 token 的 logits。
  slice_indices = slice(-logits_to_keep, None) if isinstance(logits_to_keep, int) else logits_to_keep
  # logits 形状 [B, T_keep, vocab]。
  logits = qwen.lm_head(hidden_states[:, slice_indices, :])
  # loss 默认为 None。
  loss = None
  # labels 存在时计算语言建模 loss。
  if labels is not None:
    # qwen.loss_function 内部处理 shift 和 ignore_index。
    loss = qwen.loss_function(logits=logits, labels=labels, vocab_size=qwen.config.text_config.vocab_size)

  # 返回近似 HF output 的 SimpleNamespace。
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
  # model.prepare_inputs_embeds 合并 token embedding 与 openpilot_like 历史视觉 memory。
  inputs_embeds = model.prepare_inputs_embeds(
    input_ids=input_ids,
    history_clips=history_clips,
    frame_indices=frame_indices,
    dt_buckets=dt_buckets,
  )
  # qwen 是底层 Qwen VL 模型。
  qwen = model.qwen
  # qwen_model 是 Qwen wrapper 内部模型，提供 placeholder mask 和 3D position。
  qwen_model = getattr(qwen, "model", None)
  # pixel_values 存在时，需要编码 Qwen native 当前图像。
  if pixel_values is not None:
    # image_embeds 形状 [N_image_tokens, hidden]。
    image_embeds = _qwen_native_image_embeds(qwen, pixel_values, image_grid_thw, inputs_embeds, **kwargs)
    # image_mask 标记 inputs_embeds 中 Qwen image placeholder 位置，形状 [B, T, hidden] 或可 broadcast。
    image_mask, _ = _qwen_placeholder_mask(qwen_model, input_ids, inputs_embeds, image_features=image_embeds)
    # masked_scatter 将 image_embeds 写入 placeholder embedding 位置。
    inputs_embeds = inputs_embeds.masked_scatter(image_mask, image_embeds)
  # pixel_values_videos 存在时，需要编码 Qwen native 视频输入。
  if pixel_values_videos is not None:
    # video_embeds 形状 [N_video_tokens, hidden]。
    video_embeds = _qwen_native_video_embeds(qwen, pixel_values_videos, video_grid_thw, inputs_embeds, **kwargs)
    # video_mask 标记 video placeholder 位置。
    _, video_mask = _qwen_placeholder_mask(qwen_model, input_ids, inputs_embeds, video_features=video_embeds)
    # 将 video_embeds 写入 placeholder embedding 位置。
    inputs_embeds = inputs_embeds.masked_scatter(video_mask, video_embeds)
  # 使用 Qwen native 视觉输入且没有外部 position_ids 时，需要计算 3D position。
  if position_ids is None and _has_native_qwen_visual_inputs(
    pixel_values=pixel_values,
    pixel_values_videos=pixel_values_videos,
    image_grid_thw=image_grid_thw,
    video_grid_thw=video_grid_thw,
  ):
    # Qwen native visual 位置编码依赖 compute_3d_position_ids。
    if qwen_model is None or not hasattr(qwen_model, "compute_3d_position_ids"):
      # 缺方法时不能正确表达图像 token 的三维位置。
      raise NotImplementedError("native Qwen visual inputs require qwen.model.compute_3d_position_ids")
    # position_ids 形状通常为 [4, B, T]，第 0 维文本位置，后 3 维 M-RoPE。
    position_ids = qwen_model.compute_3d_position_ids(
      input_ids=input_ids,
      inputs_embeds=inputs_embeds,
      image_grid_thw=image_grid_thw,
      video_grid_thw=video_grid_thw,
      attention_mask=attention_mask,
      past_key_values=past_key_values,
      mm_token_type_ids=mm_token_type_ids,
    )
  # 返回融合后的 inputs_embeds=[B, T, hidden] 和 position_ids。
  return inputs_embeds, position_ids


def split_qwen_text_and_rope_position_ids(
  *,
  position_ids: torch.LongTensor | None,
  batch_size: int,
  seq_len: int,
  device: torch.device,
) -> tuple[torch.LongTensor | None, torch.LongTensor]:
  # 没有 position_ids 时生成普通文本位置。
  if position_ids is None:
    # text_position_ids 形状 [B, T]。
    text_position_ids = torch.arange(seq_len, device=device, dtype=torch.long).view(1, -1).expand(batch_size, -1)
    # rope_position_ids 形状 [3, B, T]，三维都复用文本位置。
    rope_position_ids = text_position_ids.unsqueeze(0).expand(3, batch_size, seq_len)
    # 返回 text 和 rope 位置。
    return text_position_ids, rope_position_ids
  # 2D position_ids 是 [B, T]。
  if position_ids.ndim == 2:
    # text_position_ids 直接使用输入。
    text_position_ids = position_ids
    # rope_position_ids 扩展为 [3, B, T]。
    rope_position_ids = position_ids.unsqueeze(0).expand(3, position_ids.shape[0], position_ids.shape[1])
    # 返回拆分结果。
    return text_position_ids, rope_position_ids
  # 3D 且第一维为 4 时，按 Qwen native visual 的 [text, t, h, w] 拆分。
  if position_ids.ndim == 3 and position_ids.shape[0] == 4:
    # 返回 text_position=[B, T] 和 rope_position=[3, B, T]。
    return position_ids[0], position_ids[1:]
  # 其他形状没有独立 text position，直接作为 rope position。
  return None, position_ids


def _qwen_native_image_embeds(
  qwen: torch.nn.Module,
  pixel_values: torch.Tensor,
  image_grid_thw: torch.LongTensor | None,
  inputs_embeds: torch.Tensor,
  **kwargs: Any,
) -> torch.Tensor:
  # image_grid_thw 是 Qwen vision tower 需要的图像网格元数据，形状 [B_img, 3]。
  if image_grid_thw is None:
    # 没有 grid 无法编码 pixel_values。
    raise ValueError("image_grid_thw is required when pixel_values are provided")
  # Qwen wrapper 必须提供 get_image_features。
  if not hasattr(qwen, "get_image_features"):
    # 缺方法时不能走 native image tower。
    raise NotImplementedError("native Qwen visual inputs require qwen.get_image_features")
  # 确保 Qwen native visual tower 已在 pixel_values 所在设备。
  _ensure_qwen_native_visual_device(qwen, pixel_values.device)
  # image_outputs.pooler_output 是按图像分组的视觉 token embedding 列表。
  image_outputs = qwen.get_image_features(pixel_values, image_grid_thw, return_dict=True, **kwargs)
  # 拼接为 [N_image_tokens, hidden] 并转换到 inputs_embeds 的 device/dtype。
  return torch.cat(image_outputs.pooler_output, dim=0).to(inputs_embeds.device, inputs_embeds.dtype)


def _qwen_native_video_embeds(
  qwen: torch.nn.Module,
  pixel_values_videos: torch.Tensor,
  video_grid_thw: torch.LongTensor | None,
  inputs_embeds: torch.Tensor,
  **kwargs: Any,
) -> torch.Tensor:
  # video_grid_thw 是 Qwen video tower 需要的视频网格元数据。
  if video_grid_thw is None:
    # 没有 grid 无法编码 pixel_values_videos。
    raise ValueError("video_grid_thw is required when pixel_values_videos are provided")
  # Qwen wrapper 必须提供 get_video_features。
  if not hasattr(qwen, "get_video_features"):
    # 缺方法时不能走 native video tower。
    raise NotImplementedError("native Qwen visual inputs require qwen.get_video_features")
  # 确保 Qwen native visual tower 已在视频输入设备。
  _ensure_qwen_native_visual_device(qwen, pixel_values_videos.device)
  # video_outputs.pooler_output 是按视频分组的视觉 token embedding 列表。
  video_outputs = qwen.get_video_features(pixel_values_videos, video_grid_thw, return_dict=True, **kwargs)
  # 拼接为 [N_video_tokens, hidden] 并转换到 inputs_embeds 的 device/dtype。
  return torch.cat(video_outputs.pooler_output, dim=0).to(inputs_embeds.device, inputs_embeds.dtype)


def _qwen_placeholder_mask(
  qwen_model: torch.nn.Module | None,
  input_ids: torch.LongTensor,
  inputs_embeds: torch.Tensor,
  *,
  image_features: torch.Tensor | None = None,
  video_features: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
  # qwen_model 必须提供 placeholder mask 计算。
  if qwen_model is None or not hasattr(qwen_model, "get_placeholder_mask"):
    # 没有 mask 无法把视觉 embedding 放回 token 序列。
    raise NotImplementedError("native Qwen visual inputs require qwen.model.get_placeholder_mask")
  # 返回 image_mask 和 video_mask。
  return qwen_model.get_placeholder_mask(
    input_ids,
    inputs_embeds=inputs_embeds,
    image_features=image_features,
    video_features=video_features,
  )


def _ensure_qwen_native_visual_device(qwen: torch.nn.Module, device: torch.device) -> None:
  # qwen_model 是 Qwen 内部模型。
  qwen_model = getattr(qwen, "model", None)
  # visual 是 Qwen native visual tower。
  visual = getattr(qwen_model, "visual", None)
  # 没有 visual tower 时无需处理。
  if visual is None:
    # 直接返回。
    return
  # visual 参数不能仍在 meta 设备。
  if any(parameter.is_meta for parameter in visual.parameters()):
    # meta 参数无法执行 native vision forward。
    raise RuntimeError("Qwen native visual parameters are still on meta device")
  # 如果 visual 参数或 buffer 不在目标设备，则整体迁移。
  if _module_needs_device_transfer(visual, device):
    # 将 visual tower 移到 pixel_values 所在设备。
    visual.to(device=device)


def _module_needs_device_transfer(module: torch.nn.Module, device: torch.device) -> bool:
  # 遍历参数和 buffer。
  for tensor in tuple(module.parameters()) + tuple(module.buffers()):
    # meta tensor 表示模块尚未 materialize。
    if tensor.is_meta:
      # 需要处理。
      return True
    # 任一 tensor 不在目标设备都需要迁移。
    if tensor.device != device:
      # 需要处理。
      return True
  # 所有 tensor 已在目标设备。
  return False


def _has_native_qwen_visual_inputs(
  *,
  pixel_values: torch.Tensor | None,
  pixel_values_videos: torch.Tensor | None,
  image_grid_thw: torch.LongTensor | None,
  video_grid_thw: torch.LongTensor | None,
) -> bool:
  # 任一 native 视觉输入或网格存在时，都认为需要 Qwen 视觉位置逻辑。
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
  # tiny 路径仅用于测试轻量模型，hidden_states 形状 [B, T, hidden]。
  hidden_states = inputs_embeds
  # 逐层执行 tiny text_model.layers。
  for layer_index, layer in enumerate(text_model.layers):
    # resident_controller 存在时通知当前层需要驻留。
    if resident_controller is not None:
      # 测试中用来验证逐层通知。
      resident_controller.ensure_layer_resident(layer_index)
    # tiny layer 输出作为 residual 增量，形状保持 [B, T, hidden]。
    hidden_states = hidden_states + layer(hidden_states)

  # logits_to_keep 为正整数时，只计算末尾 token logits。
  if isinstance(logits_to_keep, int) and logits_to_keep > 0:
    # hidden_for_logits 形状 [B, logits_to_keep, hidden]。
    hidden_for_logits = hidden_states[:, -logits_to_keep:, :]
    # labels_for_loss 对齐最后 logits_to_keep 个 token。
    labels_for_loss = labels[:, -logits_to_keep:] if labels is not None else None
  # 否则对完整序列计算 logits。
  else:
    # hidden_for_logits 形状 [B, T, hidden]。
    hidden_for_logits = hidden_states
    # labels_for_loss 使用完整 labels。
    labels_for_loss = labels

  # logits 形状 [B, T_keep, vocab]。
  logits = qwen.lm_head(hidden_for_logits)
  # loss 默认为 None。
  loss = None
  # 有 labels 时计算交叉熵。
  if labels_for_loss is not None:
    # 当 logits/labels 序列长度一致且大于 1 时，按 causal LM shift。
    if logits.shape[1] == labels_for_loss.shape[1] and logits.shape[1] > 1:
      # logits_for_loss 去掉最后一个时间步，形状 [B, T-1, vocab]。
      logits_for_loss = logits[:, :-1, :]
      # labels_for_loss 去掉第一个时间步，形状 [B, T-1]。
      labels_for_loss = labels_for_loss[:, 1:]
    # 长度无法 shift 时直接使用原 logits。
    else:
      # logits_for_loss 形状 [B, T_keep, vocab]。
      logits_for_loss = logits
    # flatten 后计算 cross entropy，logits 形状 [B*T, vocab]，labels 形状 [B*T]。
    loss = torch.nn.functional.cross_entropy(
      logits_for_loss.reshape(-1, logits.shape[-1]),
      labels_for_loss.reshape(-1),
      ignore_index=-100,
    )

  # 返回 tiny 路径输出。
  return SimpleNamespace(logits=logits, loss=loss, hidden_states=hidden_states, past_key_values=None)
