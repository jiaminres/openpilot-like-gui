import pytest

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
  monkeypatch.setattr(operators, "_qwen_flash_attention_symbols_available", lambda errors=None: True)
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
