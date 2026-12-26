from __future__ import annotations

from dataclasses import dataclass
import json
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import torch

from guipilot.models.qwen_gui_vla import DEFAULT_QWEN36_LOCAL_PATH, GuiVLAModel
from guipilot.models.backbone import ModelSpec
from guipilot.models.gui_tokens import (FINAL_VOCAB_SIZE, gui_token_id, GUI_ACTION_STEP_BEGIN,
                                       GUI_ACTION_STEP_END, QWEN_IM_END_TOKEN_ID)
from guipilot.training import (
  TrainingScheduleConfig,
  build_qwen_safetensors_resident_manager,
  load_qwen_resident_parameters,
)
from guipilot.training.layers import is_lora_parameter_name, parameter_layer_index


# SCRIPTED_ACTION_OFFSETS 是测试/演示模型循环输出的 GUI token offset 序列。
SCRIPTED_ACTION_OFFSETS: tuple[int, ...] = (4, 4373, 5)


@dataclass(frozen=True, slots=True)
class RuntimeModelHandle:
  # name 记录当前 runtime model 类型，例如 scripted 或 gui-vla。
  name: str

  # model 是真实可调用对象，签名需兼容 QwenActionLogitsProvider。
  model: Any

  # device 是该模型期望输入张量所在设备。
  device: str

  # expected_rgb_width/height 用于 live runtime 校验输入帧尺寸。
  expected_rgb_width: int | None = None
  expected_rgb_height: int | None = None

  def close(self) -> None:
    # 生产模型持有 resident manager，需要显式 close；脚本模型没有 close 时直接跳过。
    close = getattr(self.model, "close", None)
    if close is not None:
      close()


def build_runtime_model(
  name: str,
  *,
  steps: int,
  device: str = "cpu",
  checkpoint_path: str | Path | None = None,
  model_path: str | Path = DEFAULT_QWEN36_LOCAL_PATH,
  qwen_resident_chunk_layers: int = 6,
  scripted_action_steps: int = 1,
  packed_preview: bool = False,
  cancel=None,
  progress=None,
) -> RuntimeModelHandle:
  # 生产 runtime 暂不允许外部 checkpoint_path 注入，避免旧 checkpoint 语义混入当前路径。
  if checkpoint_path is not None:
    raise ValueError("checkpoint_path is not supported by production runtime models")

  # scripted 是确定性测试模型，不加载 Qwen 权重。
  if name == "scripted":
    if scripted_action_steps <= 0:
      raise ValueError("scripted_action_steps must be positive")
    # Only the first action's begin is sampled by the optional-intention
    # selector; later begins are forced by the constrained decoder.
    one_observation = [SCRIPTED_ACTION_OFFSETS[0], *(
      list(SCRIPTED_ACTION_OFFSETS[1:]) * scripted_action_steps)]
    model = ScriptedRuntimeModel(one_observation * max(1, steps), adaptive_plan_steps=scripted_action_steps)
    return RuntimeModelHandle(name=name, model=model, device="cpu")

  # gui-vla 是真实生产推理模型，使用 resident manager 按需加载 Qwen 主干参数。
  if name == "gui-vla":
    model = GuiVLARuntimeModel(
      model_path=model_path,
      device=device,
      qwen_resident_chunk_layers=qwen_resident_chunk_layers,
      **(dict(packed_preview=True, cancel=cancel, progress=progress) if packed_preview else {}),
    )
    # vision 配置决定 live 输入尺寸；当前预处理期望录制区域按 2x 缩放到模型输入。
    vision = model.model.config.vision
    return RuntimeModelHandle(
      name=name,
      model=model,
      device=model.device,
      expected_rgb_width=vision.image_width * 2,
      expected_rgb_height=vision.image_height * 2,
    )

  # 其它名称不是当前 runtime 支持的生产入口。
  raise ValueError(f"Unsupported runtime model: {name}")


class ScriptedRuntimeModel:
  def __init__(self, best_offsets: list[int], *, adaptive_plan_steps: int | None = None):
    # best_offsets 是每次调用时写入最高 logit 的 GUI token offset 列表。
    self.best_offsets = best_offsets
    self.adaptive_plan_steps = adaptive_plan_steps
    self._completed_plan_steps = 0

    # call_index 指向下一次调用应输出的 token。
    self.call_index = 0

    # 以下 last_* 字段仅供测试确认 runtime 是否传递了视觉 memory side metadata。
    self.last_history_shape = None
    self.last_frame_indices = None
    self.last_pixel_values_shape = None

  @property
  def call_count(self) -> int:
    # call_index 正好等于模型已经被调用的次数。
    return self.call_index

  def __call__(
    self,
    *,
    input_ids,
    attention_mask,
    logits_to_keep,
    history_clips=None,
    frame_indices=None,
    **model_kwargs,
  ):
    # 解码器每步只需要最后一个 token 的 logits。
    if logits_to_keep != 1:
      raise ValueError("ScriptedRuntimeModel expects logits_to_keep=1")

    # attention_mask 与 input_ids 必须逐 token 对齐。
    if attention_mask.shape != input_ids.shape:
      raise ValueError("attention_mask must match input_ids shape")

    # 记录传入的视觉历史和 side metadata，供测试断言。
    self.last_history_shape = None if history_clips is None else list(history_clips.shape)
    self.last_frame_indices = None if frame_indices is None else frame_indices.detach().cpu().tolist()
    self.last_pixel_values_shape = (
      None
      if model_kwargs.get("pixel_values") is None
      else list(model_kwargs["pixel_values"].shape)
    )

    # logits 形状为 [B=1, logits_to_keep=1, vocab]，默认全低分。
    logits = torch.full((1, 1, FINAL_VOCAB_SIZE), -1000.0, dtype=torch.float32, device=input_ids.device)

    # 当前 scripted token 的 logit 置高，使 greedy 解码稳定选择它。
    if self.adaptive_plan_steps is None:
      selected = gui_token_id(self.best_offsets[self.call_index])
    else:
      last = int(input_ids[0, -1])
      if last == GUI_ACTION_STEP_BEGIN:
        selected = gui_token_id(SCRIPTED_ACTION_OFFSETS[1])
      elif last == gui_token_id(SCRIPTED_ACTION_OFFSETS[1]):
        selected = GUI_ACTION_STEP_END
        self._completed_plan_steps += 1
      elif last == GUI_ACTION_STEP_END:
        selected = (QWEN_IM_END_TOKEN_ID if self._completed_plan_steps >= self.adaptive_plan_steps
                    else GUI_ACTION_STEP_BEGIN)
        if selected == QWEN_IM_END_TOKEN_ID:
          self._completed_plan_steps = 0
      else:
        selected = GUI_ACTION_STEP_BEGIN
    logits[0, 0, selected] = 10.0

    # 下次调用输出下一个 scripted token。
    self.call_index += 1
    return SimpleNamespace(logits=logits)


class GuiVLARuntimeModel:
  # OpenpilotLikeVisionEncoder uploads each bounded clip chunk itself. Keep the
  # original CPU history here instead of eagerly staging all M clips on CUDA.
  supports_cpu_history_clips = True

  def __init__(
    self,
    *,
    model_path: str | Path = DEFAULT_QWEN36_LOCAL_PATH,
    device: str | torch.device = "cuda",
    dtype: torch.dtype = torch.bfloat16,
    qwen_resident_chunk_layers: int = 6,
    packed_preview: bool = False,
    cancel=None,
    progress=None,
  ) -> None:
    # resident chunk 层数必须为正，推理时至少要能 materialize 一层 Qwen 主干。
    if qwen_resident_chunk_layers <= 0:
      raise ValueError("qwen_resident_chunk_layers must be positive")

    # model_path 指向本地 Qwen3.6 模型目录。
    self.model_path = Path(model_path)
    manifest_path = self.model_path / "guipilot_production_manifest.json"
    self.action_protocol = None
    self.sample_contract = None
    self.train_start_tokens = True
    from guipilot.model_training_mode import resolve_saved_training_mode
    config_payload = json.loads((self.model_path / "config.json").read_text(encoding="utf-8")) if (
      self.model_path / "config.json").is_file() else {}
    from guipilot.action_representation import NATIVE_TEXT_V1, saved_action_representation
    training_payload = config_payload.get("guipilot_training")
    self.action_representation = (saved_action_representation(training_payload) if training_payload else NATIVE_TEXT_V1)
    self.training_mode = resolve_saved_training_mode(config_payload)
    if manifest_path.is_file():
      from guipilot.training.production_checkpoint import load_checkpoint_action_protocol
      from guipilot.action_protocol import validate_action_protocol_for_schema
      from guipilot.models.gui_tokens import GuiTokenSchema
      from guipilot.sample_contract import validate_sample_contract
      manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
      state = manifest.get("training_state", {})
      self.sample_contract = validate_sample_contract(state.get("sample_contract"), self.training_mode)
      metadata = json.loads((self.model_path / "config.json").read_text(encoding="utf-8")).get("guipilot_training", {})
      if validate_sample_contract(metadata.get("sample_contract"), self.training_mode) != self.sample_contract:
        raise ValueError("config and manifest sample_contract disagree")
      saved_protocol = load_checkpoint_action_protocol(self.model_path)
      if saved_protocol is not None:
        self.action_protocol = validate_action_protocol_for_schema(saved_protocol,
            GuiTokenSchema.from_dict(metadata["semantic_action_schema" if self.action_representation == NATIVE_TEXT_V1 else "token_schema"]))
      if state.get("action_representation", self.action_representation) != self.action_representation:
        raise ValueError("Checkpoint/config action representation declarations disagree")
      self.train_start_tokens = state.get("train_start_tokens", True)
      if type(self.train_start_tokens) is not bool:
        raise ValueError("train_start_tokens metadata must be a boolean")

    # device 先解析为实际可用 torch.device；不可用 CUDA 会降到 CPU。
    self.device = str(_resolve_device(device))
    self.torch_device = torch.device(self.device)

    # dtype 控制 resident 权重加载到设备后的计算精度。
    self.dtype = dtype

    # call_count 记录模型调用次数，用于 runtime 监控和测试。
    self.call_count = 0

    # last_* 字段记录最近一次调用的视觉 metadata。
    self.last_history_shape = None
    self.last_frame_indices = None
    self.last_pixel_values_shape = None

    # _closed 防止 close 后继续使用已释放 resident manager。
    self._closed = False

    # 构造 meta 模型骨架，真实权重由 resident manager 和非主干加载器填充。
    self.model = GuiVLAModel.from_config_on_meta(
      model_path=self.model_path,
    )

    # Training configures the structural adapters before loading weights; inference must do the same.
    _configure_runtime_training_modules(self.model, self.model_path)

    # 加载结果中的 Store 常驻设备；推理生命周期不保留仅供初始化使用的统计和 Manifest。
    resident_parameter_load = _load_runtime_resident_parameters(
      self.model,
      model_path=self.model_path,
      device=self.torch_device,
      dtype=dtype,
    )
    self.resident_parameter_store = resident_parameter_load.store
    self.frozen_resident_parameter_store = resident_parameter_load.frozen_store
    self.history_position_migration_receipt = getattr(
      resident_parameter_load, "history_position_migration_receipt", None)

    resident_manager = None
    try:
      # 推理路径复用训练 resident manager；bucket slot 上限由 qwen_resident_chunk_layers 兼容映射。
      model_spec = ModelSpec.from_model_path(self.model_path)
      schedule = TrainingScheduleConfig(
        num_layers=model_spec.num_layers,
        layer_types=model_spec.layer_types,
        resident_bucket_slots=max(1, int(qwen_resident_chunk_layers)),
        max_resident_layers=max(1, int(qwen_resident_chunk_layers)),
      )

      # resident_manager 负责 Qwen 主干 safetensors 权重的按层 materialize/evict。
      if packed_preview:
        from guipilot.mission.packed import PackedResidentManager
        resident_manager = PackedResidentManager(self.model, self.model_path, self.torch_device,
                                                  cancel=cancel, progress=progress)
      else:
        resident_manager = build_qwen_safetensors_resident_manager(
          self.model,
          model_path=self.model_path,
          schedule=schedule,
          device=self.torch_device,
          dtype=dtype,
        )
      self.resident_manager = resident_manager
      self.model.eval()
    except BaseException as primary_error:
      if resident_manager is not None:
        try:
          resident_manager.close()
        except BaseException as cleanup_error:
          primary_error.add_note(
            f"resident manager initialization cleanup also failed: {cleanup_error!r}"
          )
      for store_name, store in (
        ("trainable", self.resident_parameter_store),
        ("frozen", self.frozen_resident_parameter_store),
      ):
        if store is None:
          continue
        try:
          store.evict_from_model(self.model, store.names)
        except BaseException as cleanup_error:
          primary_error.add_note(
            f"{store_name} initialization cleanup also failed: {cleanup_error!r}"
          )
      self._closed = True
      raise

  def __call__(self, **kwargs):
    # close 后 resident 权重可能已被 evict，不能继续 forward。
    if self._closed:
      raise RuntimeError("GuiVLARuntimeModel is closed")

    # 每次模型调用都计数，用于 live runtime 观测。
    self.call_count += 1

    # 读取并记录视觉历史 side metadata；真实 forward 仍通过 kwargs 原样传入。
    history_clips = kwargs.get("history_clips")
    frame_indices = kwargs.get("frame_indices")
    pixel_values = kwargs.get("pixel_values")
    self.last_history_shape = list(history_clips.shape) if history_clips is not None else None
    self.last_frame_indices = frame_indices.detach().cpu().tolist() if frame_indices is not None else None
    self.last_pixel_values_shape = list(pixel_values.shape) if pixel_values is not None else None

    # GuiVLAModel.forward 通过 resident_controller 按需加载/释放主干层。
    return self.model(
      resident_controller=self.resident_manager,
      **kwargs,
    )

  def close(self) -> None:
    # close 是幂等操作，重复调用不再访问已释放资源。
    if self._closed:
      return

    cleanup_errors: list[BaseException] = []
    try:
      # 先关闭主干 resident manager，释放按层驻留权重。
      self.resident_manager.close()
    except BaseException as exc:
      cleanup_errors.append(exc)

    # Trainable and frozen resident stores own independent materialized bucket
    # storages.  Both must be evicted even if an earlier cleanup step fails.
    for store_name, store in (
      ("trainable", self.resident_parameter_store),
      ("frozen", self.frozen_resident_parameter_store),
    ):
      if store is None:
        continue
      try:
        store.evict_from_model(self.model, store.names)
      except BaseException as exc:
        exc.add_note(f"failed while evicting {store_name} resident parameters")
        cleanup_errors.append(exc)

    # 标记关闭状态，后续 __call__ 会直接报错。
    self._closed = True
    if cleanup_errors:
      primary_error = cleanup_errors[0]
      for secondary_error in cleanup_errors[1:]:
        primary_error.add_note(f"additional runtime cleanup failure: {secondary_error!r}")
      raise primary_error


def _resolve_device(device: str | torch.device) -> torch.device:
  # 统一转换为 torch.device，调用方可传字符串或已有 device 对象。
  resolved = torch.device(device)
  # A 35B/27B production runtime must not silently fall back to a host-only path.
  if resolved.type == "cuda" and not torch.cuda.is_available():
    raise RuntimeError("CUDA was requested for GUI runtime but is unavailable")
  return resolved


def _configure_runtime_training_modules(model: GuiVLAModel, model_path: Path) -> None:
  """Restore the adapter recipe before safetensors names are matched to the model graph."""

  from guipilot.models.qwen_lora import LoRARecipe, configure_gui_training_modules
  from guipilot.action_representation import GUI_TOKENS_V1, NATIVE_TEXT_V1, saved_action_representation

  recipe_payload = None
  base_vocab_size = None
  output_head_kind = None
  input_initialization = None
  representation = getattr(getattr(model, "config", None), "action_representation", GUI_TOKENS_V1)
  config_path = model_path / "config.json"
  if config_path.exists():
    config_payload = json.loads(config_path.read_text(encoding="utf-8"))
    training_payload = config_payload.get("guipilot_training")
    if training_payload is not None and not isinstance(training_payload, dict):
      raise ValueError("Unsupported guipilot_training config metadata")
    if training_payload:
      if not isinstance(training_payload, dict) or training_payload.get("version") != 1:
        raise ValueError("Unsupported guipilot_training config metadata")
      recipe_payload = training_payload.get("lora_recipe")
      representation = saved_action_representation(training_payload)
      embedding_payload = training_payload.get("input_embedding")
      if not isinstance(recipe_payload, dict):
        raise ValueError("guipilot_training.lora_recipe must be an object")
      expected_embedding_kind = "native_frozen" if representation == NATIVE_TEXT_V1 else "partitioned"
      if not isinstance(embedding_payload, dict) or embedding_payload.get("kind") != expected_embedding_kind:
        raise ValueError(f"guipilot_training.input_embedding must describe {expected_embedding_kind}")
      base_vocab_size = embedding_payload.get("base_vocab_size")
      input_initialization = embedding_payload.get("initialization", {"kind": "qwen_normal"})
      initialization_kinds = ("native_frozen",) if representation == NATIVE_TEXT_V1 else ("qwen_normal", "semantic_mean_norm_noise_v1")
      if (not isinstance(input_initialization, dict) or input_initialization.get("kind") not in initialization_kinds):
        raise ValueError("Saved input embedding initialization descriptor is invalid")
      if isinstance(base_vocab_size, bool) or not isinstance(base_vocab_size, int) or base_vocab_size <= 0:
        raise ValueError("guipilot_training input embedding base_vocab_size must be positive")
      output = training_payload.get("output_head", {})
      gui = training_payload.get("gui_config", {})
      if not isinstance(output, dict) or not isinstance(gui, dict):
        raise ValueError("Saved output_head/gui_config must be objects")
      output_head_kind = output.get("kind", gui.get("output_head_kind", "lora"))
      valid_heads = ("native_frozen",) if representation == NATIVE_TEXT_V1 else ("partitioned", "lora")
      if output_head_kind not in valid_heads:
        raise ValueError("Unsupported saved output head kind")
      if representation == NATIVE_TEXT_V1:
        native_size = training_payload.get("native_vocab_size")
        if type(native_size) is not int or native_size != base_vocab_size or output.get("vocab_size") != native_size:
          raise ValueError("Native frozen vocabulary boundaries disagree")
      if "output_head_kind" in gui and gui["output_head_kind"] != output_head_kind:
        raise ValueError("Saved output head kind declarations disagree")

  manifest_path = model_path / "guipilot_production_manifest.json"
  if manifest_path.exists():
    payload = json.loads(manifest_path.read_text(encoding="utf-8"))
    training_state = payload.get("training_state")
    if isinstance(training_state, dict) and training_state.get("action_representation", representation) != representation:
      raise ValueError("Checkpoint/config action representation declarations disagree")
    if output_head_kind is None:
      output_head_kind = "lora"  # Manifest-only old recipes predate partitioned output.
    saved_kind = training_state.get("output_head_kind") if isinstance(training_state, dict) else None
    if saved_kind is not None and saved_kind != output_head_kind:
      raise ValueError("Checkpoint/config output head kind declarations disagree")
    saved_initialization = training_state.get("input_embedding_initialization") if isinstance(training_state, dict) else None
    if saved_initialization is not None and saved_initialization != input_initialization:
      raise ValueError("Checkpoint/config input initialization descriptors disagree")
    lora_manifest = payload.get("lora_manifest")
    candidates = (
      payload.get("lora_recipe"),
      payload.get("training_recipe"),
      None if not isinstance(lora_manifest, dict) else lora_manifest.get("recipe"),
      None if not isinstance(training_state, dict) else training_state.get("lora_recipe"),
      None if not isinstance(training_state, dict) else training_state.get("training_recipe"),
    )
    if recipe_payload is None:
      recipe_payload = next((item for item in candidates if isinstance(item, dict)), None)
    if recipe_payload is None:
      raise RuntimeError(
        "Training artifact is missing its LoRA recipe; explicitly migrate the legacy QKV-only artifact"
      )
  # 裸模型推理没有保存的适配器，保持原来的占用，不随新训练的默认秩增大。
  recipe = (LoRARecipe.from_dict(recipe_payload) if recipe_payload is not None
            else LoRARecipe(attention_rank=32, dense_mlp_rank=32))
  configure_gui_training_modules(model, recipe=recipe, base_vocab_size=base_vocab_size,
                                 output_head_kind=output_head_kind)


def _requires_complete_training_artifact(model_path: Path) -> bool:
  """Return whether a directory claims to be a resumed/trained artifact."""

  config_path = model_path / "config.json"
  if config_path.exists():
    payload = json.loads(config_path.read_text(encoding="utf-8"))
    if "guipilot_training" in payload:
      return True
  return (model_path / "guipilot_production_manifest.json").exists()


def _load_runtime_resident_parameters(
  model: GuiVLAModel,
  *,
  model_path: Path,
  device: torch.device,
  dtype: torch.dtype,
):
  requires_complete_artifact = _requires_complete_training_artifact(model_path)
  load_result = load_qwen_resident_parameters(
    model,
    model_path=model_path,
    device=device,
    dtype=dtype,
    include_qwen_visual=True,
    strict_source_parameters=requires_complete_artifact,
  )
  if not requires_complete_artifact:
    return load_result

  try:
    _validate_complete_runtime_resident_artifact(model, load_result)
  except BaseException as primary_error:
    # The loader has already materialized the stores by this point.  A
    # rejected artifact must not leak those device buckets.
    for store_name, store in (
      ("trainable", load_result.store),
      ("frozen", load_result.frozen_store),
    ):
      if store is None:
        continue
      try:
        store.evict_from_model(model, store.names)
      except BaseException as cleanup_error:
        primary_error.add_note(
          f"{store_name} resident cleanup after artifact rejection also failed: "
          f"{cleanup_error!r}"
        )
    raise
  return load_result


def _validate_complete_runtime_resident_artifact(model: GuiVLAModel, load_result) -> None:
  """Reject trained artifacts that would silently initialize resident state.

  Raw Qwen base checkpoints intentionally lack GUI history, adapters, and the
  partitioned embedding suffix; first training may initialize those.  Once a
  directory advertises training metadata, every resident tensor must instead
  come explicitly from its safetensors shards.
  """

  expected_resident_names = {
    name
    for name, _parameter in model.named_parameters()
    if parameter_layer_index(name) is None or is_lora_parameter_name(name)
  }
  loaded_parameter_names = set(load_result.store.names)
  if load_result.frozen_store is not None:
    loaded_parameter_names.update(load_result.frozen_store.names)
  locally_initialized_names = set(load_result.locally_initialized_parameter_names)
  missing_loaded_names = expected_resident_names - loaded_parameter_names
  if not missing_loaded_names and not locally_initialized_names:
    return

  details = []
  if missing_loaded_names:
    details.append(f"missing={sorted(missing_loaded_names)}")
  if locally_initialized_names:
    details.append(f"locally_initialized={sorted(locally_initialized_names)}")
  raise RuntimeError(
    "Self-describing GUI training artifact has incomplete resident weights; "
    + "; ".join(details)
  )
