import json

from guipilot.training import preflight


def test_preflight_quick_fails_outside_virtual_environment(monkeypatch, tmp_path, capsys):
  model_path = _write_required_model_files(tmp_path / "model")
  _patch_cuda_available(monkeypatch)
  monkeypatch.setattr(preflight.sys, "prefix", str(tmp_path / "python"))
  monkeypatch.setattr(preflight.sys, "base_prefix", str(tmp_path / "python"))

  result = preflight.main(["--model-path", str(model_path), "--skip-model-checks"])

  output = capsys.readouterr().out
  assert result == 1
  assert "virtual_environment: fail" in output
  assert "model_deep_checks: ok skipped=True" in output
  assert "overall: fail" in output


def test_preflight_quick_json_passes_inside_virtual_environment(monkeypatch, tmp_path, capsys):
  model_path = _write_required_model_files(tmp_path / "model")
  _patch_cuda_available(monkeypatch)
  monkeypatch.setattr(preflight.sys, "prefix", str(tmp_path / ".venv"))
  monkeypatch.setattr(preflight.sys, "base_prefix", str(tmp_path / "python"))

  result = preflight.main(["--model-path", str(model_path), "--skip-model-checks", "--json"])

  report = json.loads(capsys.readouterr().out)
  assert result == 0
  assert report["ok"] is True
  assert report["checks"]["virtual_environment"]["ok"] is True
  assert report["checks"]["torch_cuda"]["ok"] is True
  assert report["checks"]["cuda_free_vram"]["free_gb"] == 24.0
  assert report["checks"]["qwen_linear_attention_fast_path"]["required"] is False
  assert report["checks"]["qwen_local_files"]["ok"] is True
  assert report["checks"]["model_deep_checks"]["skipped"] is True


def test_preflight_can_require_fast_linear_attention(monkeypatch, tmp_path, capsys):
  import transformers.utils as hf_utils

  model_path = _write_required_model_files(tmp_path / "model")
  _patch_cuda_available(monkeypatch)
  monkeypatch.setattr(preflight.sys, "prefix", str(tmp_path / ".venv"))
  monkeypatch.setattr(preflight.sys, "base_prefix", str(tmp_path / "python"))
  monkeypatch.setattr(hf_utils, "is_flash_linear_attention_available", lambda: False)
  monkeypatch.setattr(hf_utils, "is_causal_conv1d_available", lambda: True)

  result = preflight.main(
    [
      "--model-path",
      str(model_path),
      "--skip-model-checks",
      "--require-fast-linear-attention",
      "--json",
    ]
  )

  report = json.loads(capsys.readouterr().out)
  assert result == 1
  assert report["checks"]["qwen_linear_attention_fast_path"]["ok"] is False
  assert report["checks"]["qwen_linear_attention_fast_path"]["flash_linear_attention"] is False
  assert report["checks"]["qwen_linear_attention_fast_path"]["causal_conv1d"] is True


def _write_required_model_files(model_path):
  model_path.mkdir()
  for name in ("config.json", "model.safetensors.index.json", "tokenizer.json", "tokenizer_config.json"):
    (model_path / name).write_text("{}", encoding="utf-8")
  return model_path


def _patch_cuda_available(monkeypatch):
  monkeypatch.setattr(preflight.torch.cuda, "is_available", lambda: True)
  monkeypatch.setattr(preflight.torch.cuda, "get_device_name", lambda index: "Fake CUDA GPU")
  monkeypatch.setattr(preflight.torch.cuda, "mem_get_info", lambda: (24 * 1024**3, 32 * 1024**3))
