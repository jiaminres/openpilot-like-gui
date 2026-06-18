import pytest
from types import SimpleNamespace

from guipilot.training import operators


def _patch_base_operator_stack(monkeypatch):
  versions = {
    "flash-attn": "2.8.4+winfull",
    "triton": "3.7.0",
    "triton-windows": "3.7.0.post26",
    "liger-kernel": "0.8.0",
    "flash-linear-attention": "0.3.1",
    "causal-conv1d": "1.6.2.post1+win120",
  }
  monkeypatch.setattr(operators.torch.cuda, "is_available", lambda: True)
  monkeypatch.setattr(operators.torch.cuda, "get_device_name", lambda index: "NVIDIA test GPU")
  monkeypatch.setattr(operators.torch.cuda, "get_device_capability", lambda index: (12, 0))
  monkeypatch.setattr(operators, "_dist_version", lambda name, errors: versions[name])
  monkeypatch.setattr(operators, "_require_import", lambda module_name, errors: None)
  monkeypatch.setattr(operators, "_ensure_torch_distributed_tensor_loaded", lambda errors: None)
  monkeypatch.setattr(operators, "_qwen_grouped_mm_available", lambda errors=None: True)


def test_require_training_operator_stack_returns_versions(monkeypatch):
  _patch_base_operator_stack(monkeypatch)
  monkeypatch.setattr(operators, "_qwen_linear_attention_available", lambda errors=None: (True, True))

  stack = operators.require_training_operator_stack()

  assert stack.cuda_device_name == "NVIDIA test GPU"
  assert stack.cuda_capability == (12, 0)
  assert stack.flash_attn_version == "2.8.4+winfull"
  assert stack.flash_linear_attention_version == "0.3.1"
  assert stack.causal_conv1d_version == "1.6.2.post1+win120"
  assert stack.flash_linear_attention_available is True
  assert stack.causal_conv1d_available is True
  assert stack.grouped_mm_available is True


def test_require_training_operator_stack_hard_fails_missing_qwen_fast_path(monkeypatch):
  _patch_base_operator_stack(monkeypatch)
  monkeypatch.setattr(operators, "_qwen_linear_attention_available", lambda errors=None: (False, True))

  with pytest.raises(RuntimeError, match="Qwen linear_attention fast path is unavailable"):
    operators.require_training_operator_stack()


def test_require_training_operator_stack_hard_fails_missing_cuda(monkeypatch):
  _patch_base_operator_stack(monkeypatch)
  monkeypatch.setattr(operators.torch.cuda, "is_available", lambda: False)
  monkeypatch.setattr(operators, "_qwen_linear_attention_available", lambda errors=None: (True, True))

  with pytest.raises(RuntimeError, match="CUDA is not available"):
    operators.require_training_operator_stack()


def test_require_qwen_model_operator_paths_accepts_fast_paths(monkeypatch):
  _patch_flash_attention_interface(monkeypatch)
  model = _fake_qwen_model(experts_implementation="grouped_mm")

  operators.require_qwen_model_operator_paths(model)


def test_require_qwen_model_operator_paths_rejects_eager_moe(monkeypatch):
  _patch_flash_attention_interface(monkeypatch)
  model = _fake_qwen_model(experts_implementation="eager")

  with pytest.raises(RuntimeError, match="experts_implementation"):
    operators.require_qwen_model_operator_paths(model)


def test_require_qwen_model_operator_paths_rejects_linear_attention_fallback(monkeypatch):
  _patch_flash_attention_interface(monkeypatch)
  model = _fake_qwen_model(experts_implementation="grouped_mm")
  fallback = _named_function("torch_chunk_gated_delta_rule", "transformers.models.qwen3_5_moe.modeling_qwen3_5_moe")
  model.qwen.model.language_model.layers[0].linear_attn.chunk_gated_delta_rule = fallback

  with pytest.raises(RuntimeError, match="resolved to fallback"):
    operators.require_qwen_model_operator_paths(model)


def _patch_flash_attention_interface(monkeypatch):
  import transformers.modeling_utils as modeling_utils

  flash = _named_function("flash_attention_forward", "transformers.integrations.flash_attention")
  monkeypatch.setattr(modeling_utils.ALL_ATTENTION_FUNCTIONS, "get_interface", lambda impl, default: flash)


def _fake_qwen_model(*, experts_implementation: str):
  text_model = SimpleNamespace(
    config=SimpleNamespace(
      _attn_implementation="flash_attention_2",
      _experts_implementation=experts_implementation,
    ),
    layers=[
      SimpleNamespace(
        layer_type="linear_attention",
        linear_attn=SimpleNamespace(
          causal_conv1d_fn=_named_function("causal_conv1d_fn", "causal_conv1d.causal_conv1d_interface"),
          causal_conv1d_update=_named_function("causal_conv1d_update", "causal_conv1d.causal_conv1d_interface"),
          chunk_gated_delta_rule=_named_function("chunk_gated_delta_rule", "fla.ops.gated_delta_rule.chunk"),
          recurrent_gated_delta_rule=_named_function(
            "fused_recurrent_gated_delta_rule",
            "fla.ops.gated_delta_rule.fused_recurrent",
          ),
          norm=FusedRMSNormGated(),
        ),
        mlp=SimpleNamespace(experts=object()),
      ),
      SimpleNamespace(layer_type="full_attention", self_attn=object(), mlp=SimpleNamespace(experts=object())),
    ],
  )
  return SimpleNamespace(qwen=SimpleNamespace(model=SimpleNamespace(language_model=text_model)))


class FusedRMSNormGated:
  pass


def _named_function(name: str, module: str):
  def fn():
    return None

  fn.__name__ = name
  fn.__module__ = module
  return fn
