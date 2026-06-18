from __future__ import annotations

from dataclasses import dataclass
import importlib
import importlib.metadata
import importlib.util
from typing import Any, Iterable

import torch


@dataclass(frozen=True, slots=True)
class TrainingOperatorStack:
  torch_version: str
  torch_cuda_version: str | None
  cuda_device_name: str | None
  cuda_capability: tuple[int, int] | None
  flash_attn_version: str
  triton_version: str
  triton_windows_version: str
  liger_kernel_version: str
  flash_linear_attention_version: str
  causal_conv1d_version: str
  flash_linear_attention_available: bool
  causal_conv1d_available: bool
  grouped_mm_available: bool


def require_training_operator_stack(
  *,
  require_cuda: bool = True,
  require_flash_attn: bool = True,
  require_liger: bool = True,
  require_qwen_linear_attention: bool = True,
  require_grouped_moe: bool = True,
) -> TrainingOperatorStack:
  """Require the production training operator stack.

  This function is intentionally strict. Production training should fail loudly
  when required kernels are unavailable instead of silently falling back to a
  slower or more memory-hungry path.
  """

  errors: list[str] = []

  if require_cuda and not torch.cuda.is_available():
    errors.append("CUDA is not available")

  flash_attn_version = _dist_version("flash-attn", errors if require_flash_attn else None)
  if require_flash_attn:
    _require_import("flash_attn", errors)
    _require_import("flash_attn_2_cuda", errors)

  triton_version = _dist_version("triton", errors if require_liger else None)
  triton_windows_version = _dist_version("triton-windows", errors if require_liger else None)
  liger_kernel_version = _dist_version("liger-kernel", errors if require_liger else None)
  if require_liger:
    _require_import("triton", errors)
    _require_import("liger_kernel", errors)
    _ensure_torch_distributed_tensor_loaded(errors)

  flash_linear_attention_version = _dist_version(
    "flash-linear-attention",
    errors if require_qwen_linear_attention else None,
  )
  causal_conv1d_version = _dist_version(
    "causal-conv1d",
    errors if require_qwen_linear_attention else None,
  )
  flash_linear_attention_available, causal_conv1d_available = _qwen_linear_attention_available(
    errors if require_qwen_linear_attention else None
  )
  if require_qwen_linear_attention:
    if not flash_linear_attention_available:
      errors.append("Qwen linear_attention fast path is unavailable: flash-linear-attention/fla is incomplete")
    if not causal_conv1d_available:
      errors.append("Qwen linear_attention convolution fast path is unavailable: causal-conv1d is incomplete")

  grouped_mm_available = _qwen_grouped_mm_available(errors if require_grouped_moe else None)
  if require_grouped_moe and not grouped_mm_available:
    errors.append("Qwen MoE grouped_mm fast path is unavailable")

  if errors:
    raise RuntimeError("training operator stack is incomplete: " + "; ".join(errors))

  device_name = torch.cuda.get_device_name(0) if torch.cuda.is_available() else None
  capability = torch.cuda.get_device_capability(0) if torch.cuda.is_available() else None
  return TrainingOperatorStack(
    torch_version=torch.__version__,
    torch_cuda_version=torch.version.cuda,
    cuda_device_name=device_name,
    cuda_capability=capability,
    flash_attn_version=flash_attn_version,
    triton_version=triton_version,
    triton_windows_version=triton_windows_version,
    liger_kernel_version=liger_kernel_version,
    flash_linear_attention_version=flash_linear_attention_version,
    causal_conv1d_version=causal_conv1d_version,
    flash_linear_attention_available=flash_linear_attention_available,
    causal_conv1d_available=causal_conv1d_available,
    grouped_mm_available=grouped_mm_available,
  )


def require_qwen_model_operator_paths(model: torch.nn.Module) -> None:
  """Require that the instantiated Qwen module dispatches to production kernels."""

  errors: list[str] = []
  text_model = _qwen_text_model(model, errors)
  if text_model is None:
    raise RuntimeError("Qwen model operator paths are invalid: " + "; ".join(errors))

  config = getattr(text_model, "config", None)
  attn_impl = getattr(config, "_attn_implementation", None)
  if attn_impl != "flash_attention_2":
    errors.append(f"Qwen full_attention uses {attn_impl!r}; expected 'flash_attention_2'")
  else:
    try:
      from transformers.modeling_utils import ALL_ATTENTION_FUNCTIONS

      attention_interface = ALL_ATTENTION_FUNCTIONS.get_interface(attn_impl, None)
      module_name = getattr(attention_interface, "__module__", "")
      function_name = getattr(attention_interface, "__name__", "")
      if module_name != "transformers.integrations.flash_attention" or function_name != "flash_attention_forward":
        errors.append(f"Qwen full_attention resolved to {module_name}.{function_name}; expected flash_attention_forward")
    except Exception as exc:
      errors.append(f"Qwen full_attention interface check failed: {exc}")

  experts_impl = getattr(config, "_experts_implementation", None)
  if _has_qwen_moe_experts(text_model) and experts_impl != "grouped_mm":
    errors.append(f"Qwen MoE experts_implementation is {experts_impl!r}; expected 'grouped_mm'")

  layers = tuple(getattr(text_model, "layers", ()))
  if not layers:
    errors.append("Qwen text model has no decoder layers")
  for index, layer in enumerate(layers):
    layer_type = str(getattr(layer, "layer_type", "unknown"))
    if layer_type == "linear_attention":
      _validate_linear_attention_layer(index, layer, errors)
    elif layer_type == "full_attention":
      if getattr(layer, "self_attn", None) is None:
        errors.append(f"Qwen layer {index} full_attention is missing self_attn")

  if errors:
    raise RuntimeError("Qwen model operator paths are invalid: " + "; ".join(errors))


def _dist_version(name: str, errors: list[str] | None) -> str:
  try:
    return importlib.metadata.version(name)
  except importlib.metadata.PackageNotFoundError:
    if errors is not None:
      errors.append(f"Python distribution is missing: {name}")
    return ""


def _require_import(module_name: str, errors: list[str]) -> None:
  if importlib.util.find_spec(module_name) is None:
    errors.append(f"Python module is missing: {module_name}")


def _ensure_torch_distributed_tensor_loaded(errors: list[str]) -> None:
  try:
    import torch.distributed.tensor  # noqa: F401
  except Exception as exc:  # pragma: no cover - message matters more than subtype here.
    errors.append(f"torch.distributed.tensor failed to import: {exc}")


def _qwen_linear_attention_available(errors: list[str] | None = None) -> tuple[bool, bool]:
  try:
    from transformers.utils import is_causal_conv1d_available, is_flash_linear_attention_available
  except Exception as exc:
    if errors is not None:
      errors.append(f"transformers operator availability helpers failed to import: {exc}")
    return False, False

  flash_ok = bool(is_flash_linear_attention_available())
  causal_ok = bool(is_causal_conv1d_available())

  for module_name, attr_name in (
    ("fla.modules", "FusedRMSNormGated"),
    ("fla.ops.gated_delta_rule", "chunk_gated_delta_rule"),
    ("fla.ops.gated_delta_rule", "fused_recurrent_gated_delta_rule"),
  ):
    if not _has_module_attr(module_name, attr_name, errors):
      flash_ok = False

  for attr_name in ("causal_conv1d_fn", "causal_conv1d_update"):
    if not _has_module_attr("causal_conv1d", attr_name, errors):
      causal_ok = False

  return flash_ok, causal_ok


def _qwen_grouped_mm_available(errors: list[str] | None = None) -> bool:
  try:
    import transformers.integrations.moe as moe
  except Exception as exc:
    if errors is not None:
      errors.append(f"Transformers MoE integration failed to import: {exc}")
    return False

  has_grouped_mm = hasattr(torch.nn.functional, "grouped_mm") or hasattr(torch, "_grouped_mm")
  if not has_grouped_mm:
    if errors is not None:
      errors.append("PyTorch grouped_mm/_grouped_mm is missing")
    return False

  if not torch.cuda.is_available():
    return has_grouped_mm

  try:
    device = torch.device("cuda")
    input_tensor = torch.empty((2, 8), device=device, dtype=torch.bfloat16)
    weight_tensor = torch.empty((1, 8, 8), device=device, dtype=torch.bfloat16)
    offsets = torch.tensor([2], device=device, dtype=torch.int32)
    if not bool(moe._can_use_grouped_mm(input_tensor, weight_tensor, offsets)):
      if errors is not None:
        errors.append("Transformers MoE integration reports grouped_mm unavailable for current CUDA device")
      return False
  except Exception as exc:
    if errors is not None:
      errors.append(f"Transformers MoE grouped_mm availability probe failed: {exc}")
    return False
  return True


def _qwen_text_model(model: torch.nn.Module, errors: list[str]) -> torch.nn.Module | None:
  candidates: list[Any] = [model, getattr(model, "qwen", None)]
  for candidate in tuple(candidates):
    if candidate is None:
      continue
    root = getattr(candidate, "model", None)
    if root is not None:
      candidates.append(root)
      language_model = getattr(root, "language_model", None)
      if language_model is not None:
        return language_model
    language_model = getattr(candidate, "language_model", None)
    if language_model is not None:
      return language_model
  errors.append("could not locate qwen.model.language_model")
  return None


def _has_qwen_moe_experts(text_model: torch.nn.Module) -> bool:
  for layer in getattr(text_model, "layers", ()):
    mlp = getattr(layer, "mlp", None)
    if mlp is not None and hasattr(mlp, "experts"):
      return True
  return False


def _validate_linear_attention_layer(index: int, layer: torch.nn.Module, errors: list[str]) -> None:
  linear_attn = getattr(layer, "linear_attn", None)
  if linear_attn is None:
    errors.append(f"Qwen layer {index} linear_attention is missing linear_attn")
    return
  for attr_name in (
    "causal_conv1d_fn",
    "causal_conv1d_update",
    "chunk_gated_delta_rule",
    "recurrent_gated_delta_rule",
  ):
    fn = getattr(linear_attn, attr_name, None)
    if fn is None:
      errors.append(f"Qwen layer {index} linear_attention {attr_name} is None")
      continue
    fn_name = str(getattr(fn, "__name__", ""))
    fn_module = str(getattr(fn, "__module__", ""))
    if fn_name.startswith("torch_") or fn_module.startswith("transformers.models."):
      errors.append(f"Qwen layer {index} linear_attention {attr_name} resolved to fallback {fn_module}.{fn_name}")
  norm = getattr(linear_attn, "norm", None)
  if type(norm).__name__ != "FusedRMSNormGated":
    errors.append(f"Qwen layer {index} linear_attention norm is {type(norm).__name__}; expected FusedRMSNormGated")


def _has_module_attr(module_name: str, attr_name: str, errors: list[str] | None = None) -> bool:
  try:
    module = importlib.import_module(module_name)
  except Exception as exc:
    if errors is not None:
      errors.append(f"Python module failed to import: {module_name}: {exc}")
    return False
  if not hasattr(module, attr_name):
    if errors is not None:
      errors.append(f"Python module attribute is missing: {module_name}.{attr_name}")
    return False
  return True


def require_no_missing_operator_names(names: Iterable[str]) -> None:
  missing = tuple(name for name in names if importlib.util.find_spec(name) is None)
  if missing:
    raise RuntimeError(f"missing required training operator modules: {missing}")
