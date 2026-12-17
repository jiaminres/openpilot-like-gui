import json
import hashlib
from types import SimpleNamespace

import pytest
import torch
from safetensors.torch import save_file
from torch import nn

from guipilot.models.qwen_lora import LoRALinear
from guipilot.models.trainable_embeddings import PartitionedEmbedding, PartitionedOutputHead
from guipilot.models.qwen_weight_mapping import QwenWeightNameMapping
import guipilot.training.non_backbone as non_backbone_mod
from guipilot.training import (
  build_safetensors_manifest,
  load_qwen_resident_parameters,
  load_resident_parameters_from_manifest,
)


class FakeLanguageModel(nn.Module):
  def __init__(self):
    super().__init__()
    self.config = SimpleNamespace(initializer_range=0.031)
    self.embed_tokens = nn.Embedding(5, 2, device="meta")
    self.layers = nn.ModuleList([nn.Linear(2, 2, bias=False, device="meta")])
    self.norm = nn.LayerNorm(2, elementwise_affine=True, device="meta")


class FakeQwenModel(nn.Module):
  def __init__(self):
    super().__init__()
    self.language_model = FakeLanguageModel()


class FakeGuiRoot(nn.Module):
  def __init__(self):
    super().__init__()
    self.qwen = nn.Module()
    self.qwen.model = FakeQwenModel()
    self.qwen.lm_head = nn.Linear(2, 5, bias=False, device="meta")


class FakeGuiLocalRoot(FakeGuiRoot):
  def __init__(self):
    super().__init__()
    self.memory_encoder = nn.Linear(2, 3, bias=True, device="meta")
    self.memory_bridge = nn.Linear(3, 2, bias=False, device="meta")


class FakeLocalRoot(nn.Module):
  def __init__(self):
    super().__init__()
    self.local = nn.Module()
    self.local.model = FakeQwenModel()
    self.local.lm_head = nn.Linear(2, 5, bias=False, device="meta")


def write_fake_model(tmp_path, *, embedding_rows=3, head_rows=3, trainable_rows=None, output_trainable_rows=None):
  tensors = {
    "model.language_model.embed_tokens.weight": torch.arange(embedding_rows*2, dtype=torch.float32).reshape(embedding_rows, 2),
    "model.language_model.layers.0.input_layernorm.weight": torch.ones(2, dtype=torch.float32),
    "model.language_model.norm.weight": torch.ones(2, dtype=torch.float32),
    "model.language_model.norm.bias": torch.zeros(2, dtype=torch.float32),
    "lm_head.weight": torch.arange(head_rows*2, dtype=torch.float32).reshape(head_rows, 2),
  }
  if trainable_rows is not None:
    tensors["model.language_model.embed_tokens.trainable_rows"] = trainable_rows
  if output_trainable_rows is not None:
    tensors["lm_head.trainable_rows"] = output_trainable_rows
  save_file(tensors, tmp_path / "model-00001-of-00001.safetensors", metadata={"format": "pt"})
  with (tmp_path / "model.safetensors.index.json").open("w", encoding="utf-8") as f:
    json.dump(
      {
        "metadata": {"total_size": 0},
        "weight_map": {name: "model-00001-of-00001.safetensors" for name in tensors},
      },
      f,
    )


def test_load_non_backbone_resident_pads_extended_vocab_and_skips_layers(tmp_path):
  write_fake_model(tmp_path)
  manifest = build_safetensors_manifest(tmp_path)
  model = FakeGuiRoot()

  resident = load_resident_parameters_from_manifest(
    model,
    manifest=manifest,
    device="cpu",
    dtype=torch.float32,
  )

  assert "qwen.model.language_model.layers.0.input_layernorm.weight" not in resident.store.names
  assert resident.stats.tensor_count == 4
  assert resident.stats.padded_tensor_count == 2
  assert resident.stats.skipped_tensor_count == 0
  assert resident.stats.materialized_params == 24
  assert set(resident.source_parameter_names) == {
    "qwen.model.language_model.embed_tokens.weight",
    "qwen.model.language_model.norm.weight",
    "qwen.model.language_model.norm.bias",
    "qwen.lm_head.weight",
  }
  assert resident.locally_initialized_parameter_names == ()
  assert model.qwen.model.language_model.embed_tokens.weight.is_meta is False
  assert model.qwen.lm_head.weight.is_meta is False
  assert torch.allclose(model.qwen.model.language_model.embed_tokens.weight[:3], torch.arange(6).reshape(3, 2).float())
  assert torch.allclose(model.qwen.model.language_model.embed_tokens.weight[3:], torch.zeros(2, 2))


def test_load_non_backbone_resident_uses_qwen_name_mapping(tmp_path):
  write_fake_model(tmp_path)
  manifest = build_safetensors_manifest(tmp_path)
  model = FakeLocalRoot()

  resident = load_resident_parameters_from_manifest(
    model,
    manifest=manifest,
    device="cpu",
    dtype=torch.float32,
    name_mapping=QwenWeightNameMapping(model_prefix="local."),
  )

  assert "local.model.language_model.embed_tokens.weight" in resident.store.names
  assert "local.lm_head.weight" in resident.store.names
  assert model.local.model.language_model.embed_tokens.weight.is_meta is False
  assert model.local.lm_head.weight.is_meta is False


def test_load_non_backbone_resident_initializes_missing_gui_local_modules(tmp_path):
  write_fake_model(tmp_path)
  manifest = build_safetensors_manifest(tmp_path)
  model = FakeGuiLocalRoot()

  resident = load_resident_parameters_from_manifest(
    model,
    manifest=manifest,
    device="cpu",
    dtype=torch.float32,
  )

  assert "memory_encoder.weight" in resident.store.names
  assert "memory_encoder.bias" in resident.store.names
  assert "memory_bridge.weight" in resident.store.names
  assert model.memory_encoder.weight.is_meta is False
  assert model.memory_encoder.bias.is_meta is False
  assert model.memory_bridge.weight.is_meta is False
  assert tuple(resident.store.tensor("memory_encoder.weight").shape) == (3, 2)
  assert tuple(resident.store.tensor("memory_bridge.weight").shape) == (2, 3)


def test_load_non_backbone_resident_initializes_missing_meta_lora(tmp_path):
  write_fake_model(tmp_path)
  manifest = build_safetensors_manifest(tmp_path)
  model = FakeGuiRoot()

  layer = nn.Module()
  layer.self_attn = nn.Module()
  layer.self_attn.q_proj = LoRALinear(nn.Linear(2, 2, bias=False, device="meta"), rank=1)
  model.qwen.model.language_model.layers = nn.ModuleList([layer])

  resident = load_resident_parameters_from_manifest(
    model,
    manifest=manifest,
    device="cpu",
    dtype=torch.float32,
  )

  lora_a_name = "qwen.model.language_model.layers.0.self_attn.q_proj.lora_a"
  lora_b_name = "qwen.model.language_model.layers.0.self_attn.q_proj.lora_b"
  assert lora_a_name in resident.store.names
  assert lora_b_name in resident.store.names
  assert model.qwen.model.language_model.layers[0].self_attn.q_proj.lora_a.is_meta is False
  assert model.qwen.model.language_model.layers[0].self_attn.q_proj.lora_b.is_meta is False
  assert tuple(resident.store.tensor(lora_a_name).shape) == (1, 2)
  assert torch.allclose(resident.store.tensor(lora_b_name), torch.zeros((2, 1)))
  assert {lora_a_name, lora_b_name}.issubset(
    set(resident.locally_initialized_parameter_names)
  )


def test_frozen_embedding_and_head_use_device_dtype_store_not_fp32_master(tmp_path):
  write_fake_model(tmp_path)
  manifest = build_safetensors_manifest(tmp_path)
  model = FakeGuiRoot()
  model.qwen.model.language_model.embed_tokens.weight.requires_grad_(False)
  model.qwen.lm_head.weight.requires_grad_(False)

  resident = load_resident_parameters_from_manifest(
    model,
    manifest=manifest,
    device="cpu",
    dtype=torch.bfloat16,
    master_dtype=torch.float32,
  )

  embedding_name = "qwen.model.language_model.embed_tokens.weight"
  head_name = "qwen.lm_head.weight"
  assert embedding_name not in resident.store.names
  assert head_name not in resident.store.names
  assert resident.frozen_store is not None
  assert embedding_name in resident.frozen_store.names
  assert head_name in resident.frozen_store.names
  assert resident.frozen_store.tensor(embedding_name).dtype is torch.bfloat16
  assert resident.frozen_store.tensor(head_name).dtype is torch.bfloat16
  assert resident.store.tensor("qwen.model.language_model.norm.weight").dtype is torch.float32
  assert model.qwen.model.language_model.embed_tokens.weight.dtype is torch.bfloat16
  assert model.qwen.lm_head.weight.dtype is torch.bfloat16


def test_partitioned_embedding_loads_frozen_base_and_trainable_gui_rows_separately(tmp_path):
  write_fake_model(tmp_path)
  manifest = build_safetensors_manifest(tmp_path)
  model = FakeGuiRoot()
  model.qwen.model.language_model.embed_tokens = PartitionedEmbedding.from_embedding(
    model.qwen.model.language_model.embed_tokens,
    base_vocab_size=3,
  )

  resident = load_resident_parameters_from_manifest(
    model,
    manifest=manifest,
    device="cpu",
    dtype=torch.bfloat16,
    master_dtype=torch.float32,
  )

  base_name = "qwen.model.language_model.embed_tokens.weight"
  rows_name = "qwen.model.language_model.embed_tokens.trainable_rows"
  assert resident.frozen_store is not None
  assert base_name in resident.frozen_store.names
  assert base_name not in resident.store.names
  assert rows_name in resident.store.names
  assert resident.frozen_store.tensor(base_name).dtype is torch.bfloat16
  assert resident.store.tensor(rows_name).dtype is torch.float32
  assert bool(torch.isfinite(resident.store.tensor(rows_name)).all())
  assert torch.count_nonzero(resident.store.tensor(rows_name)).item() == 4
  assert model.qwen.model.language_model.embed_tokens.weight.requires_grad is False
  assert model.qwen.model.language_model.embed_tokens.trainable_rows.requires_grad is True
  assert rows_name in resident.locally_initialized_parameter_names
  assert base_name in resident.source_parameter_names


def test_self_describing_artifact_rejects_local_resident_initialization_before_store_allocation(
    tmp_path,
    monkeypatch,
):
  write_fake_model(tmp_path)
  (tmp_path / "config.json").write_text(
    json.dumps({"guipilot_training": {"version": 1}}),
    encoding="utf-8",
  )
  model = FakeGuiLocalRoot()
  model.qwen.model.language_model.embed_tokens = nn.Embedding(3, 2, device="meta")
  model.qwen.lm_head = nn.Linear(2, 3, bias=False, device="meta")
  allocation_calls = []

  def reject_allocation(*args, **kwargs):
    allocation_calls.append((args, kwargs))
    raise AssertionError("strict artifact validation must run before store allocation")

  monkeypatch.setattr(
    non_backbone_mod,
    "load_cpu_master_store_from_safetensors",
    reject_allocation,
  )

  with pytest.raises(
      RuntimeError,
      match="self-describing training artifact cannot initialize missing resident tensors",
  ):
    load_qwen_resident_parameters(
      model,
      model_path=tmp_path,
      device="cpu",
      dtype=torch.float32,
    )

  assert allocation_calls == []


def test_self_describing_artifact_rejects_truncated_vocab_instead_of_padding(tmp_path):
  write_fake_model(tmp_path)
  (tmp_path / "config.json").write_text(
    json.dumps({"guipilot_training": {"version": 1}}),
    encoding="utf-8",
  )

  with pytest.raises(
      ValueError,
      match="cannot pad resident tensor shapes.*embed_tokens.weight",
  ):
    load_qwen_resident_parameters(
      FakeGuiRoot(),
      model_path=tmp_path,
      device="cpu",
      dtype=torch.float32,
    )


def test_fresh_meta_gui_rows_use_owning_text_config_std_and_leave_frozen_weights_unchanged(tmp_path, monkeypatch):
  write_fake_model(tmp_path)
  source_path = tmp_path / "model-00001-of-00001.safetensors"
  before = hashlib.sha256(source_path.read_bytes()).hexdigest()
  manifest = build_safetensors_manifest(tmp_path)
  model = FakeGuiRoot()
  model.qwen.model.language_model.config.initializer_range = .073
  model.qwen.model.language_model.embed_tokens = PartitionedEmbedding.from_embedding(
    model.qwen.model.language_model.embed_tokens, base_vocab_size=3)
  torch.manual_seed(5090)
  expected = torch.empty(2, 2).normal_(mean=0, std=.073)
  torch.manual_seed(5090)
  calls = []
  original = nn.init.normal_
  def record(tensor, mean=0, std=1, generator=None):
    calls.append((tensor.dtype, tuple(tensor.shape), mean, std))
    return original(tensor, mean=mean, std=std, generator=generator)
  monkeypatch.setattr(nn.init, "normal_", record)
  resident = load_resident_parameters_from_manifest(model, manifest=manifest, device="cpu",
    dtype=torch.bfloat16, master_dtype=torch.float32)
  rows = resident.store.tensor("qwen.model.language_model.embed_tokens.trainable_rows")
  torch.testing.assert_close(rows, expected, rtol=0, atol=0)
  assert calls == [(torch.float32, (2, 2), 0.0, .073)]
  # Frozen base/head padding is deliberately unchanged by this trainable-only fix.
  frozen = resident.frozen_store.tensor("qwen.model.language_model.embed_tokens.weight")
  torch.testing.assert_close(frozen[:3], torch.arange(6).reshape(3, 2).bfloat16(), rtol=0, atol=0)
  assert torch.count_nonzero(frozen[3:]) == 0
  assert torch.count_nonzero(model.qwen.lm_head.weight[3:]) == 0
  assert hashlib.sha256(source_path.read_bytes()).hexdigest() == before


@pytest.mark.parametrize("std", [None, True, False, 0, -.02, float("nan"), float("inf"), "0.02"])
def test_fresh_gui_rows_reject_invalid_text_initializer_range(tmp_path, std):
  write_fake_model(tmp_path)
  model = FakeGuiRoot()
  model.qwen.model.language_model.config.initializer_range = std
  model.qwen.model.language_model.embed_tokens = PartitionedEmbedding.from_embedding(
    model.qwen.model.language_model.embed_tokens, base_vocab_size=3)
  with pytest.raises(ValueError, match="initializer_range.*finite positive"):
    load_resident_parameters_from_manifest(model, manifest=build_safetensors_manifest(tmp_path),
      device="cpu", dtype=torch.float32)


def _gui_rows_loader(tmp_path, *, dtype=torch.float32, std=.041):
  manifest = build_safetensors_manifest(tmp_path)
  return non_backbone_mod._make_partitioned_embedding_rows_loader(manifest=manifest,
    entry=manifest.entries["model.language_model.embed_tokens.weight"], start_row=3,
    target_shape=(3, 2), dtype=dtype, initializer_range=std)


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_partial_source_gui_suffix_is_preserved_and_only_missing_tail_is_initialized(tmp_path, dtype, monkeypatch):
  write_fake_model(tmp_path, embedding_rows=4)
  loader = _gui_rows_loader(tmp_path, dtype=dtype, std=.057)
  torch.manual_seed(83)
  expected_tail = torch.empty(2, 2, dtype=torch.float32).normal_(mean=0, std=.057).to(dtype)
  torch.manual_seed(83)
  calls = []
  original = nn.init.normal_
  def record(tensor, mean=0, std=1, generator=None):
    calls.append((tensor.dtype, tuple(tensor.shape), mean, std))
    return original(tensor, mean=mean, std=std, generator=generator)
  monkeypatch.setattr(nn.init, "normal_", record)
  actual = loader()
  assert actual.dtype == dtype
  torch.testing.assert_close(actual[:1], torch.tensor([[6, 7]], dtype=dtype), rtol=0, atol=0)
  torch.testing.assert_close(actual[1:], expected_tail, rtol=0, atol=0)
  assert calls == [(torch.float32, (2, 2), 0.0, .057)]


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_full_source_gui_suffix_is_exact_and_consumes_no_rng(tmp_path, dtype, monkeypatch):
  write_fake_model(tmp_path, embedding_rows=6)
  loader = _gui_rows_loader(tmp_path, dtype=dtype)
  def reject_random(*args, **kwargs):
    raise AssertionError("fully covered GUI rows must not be randomly initialized")
  monkeypatch.setattr(nn.init, "normal_", reject_random)
  before = torch.get_rng_state().clone()
  actual = loader()
  assert torch.equal(torch.get_rng_state(), before)
  torch.testing.assert_close(actual, torch.arange(6, 12).reshape(3, 2).to(dtype), rtol=0, atol=0)


@pytest.mark.parametrize("std", [None, "unused", float("nan")])
def test_fully_covered_source_suffix_does_not_validate_an_unused_initialization_std(tmp_path, std, monkeypatch):
  write_fake_model(tmp_path, embedding_rows=6)
  loader = _gui_rows_loader(tmp_path, std=std)
  def reject_random(*args, **kwargs):
    raise AssertionError("fully covered source suffix must not initialize")
  monkeypatch.setattr(nn.init, "normal_", reject_random)
  before = torch.get_rng_state().clone()
  actual = loader()
  assert torch.equal(torch.get_rng_state(), before)
  torch.testing.assert_close(actual, torch.arange(6, 12).reshape(3, 2).float(), rtol=0, atol=0)


def test_full_source_suffix_without_explicit_rows_does_not_read_text_config_or_rng(tmp_path, monkeypatch):
  write_fake_model(tmp_path, embedding_rows=5, head_rows=5)
  model = FakeGuiRoot()
  model.qwen.model.language_model.embed_tokens = PartitionedEmbedding.from_embedding(
    model.qwen.model.language_model.embed_tokens, base_vocab_size=3)
  class ConfigMustNotBeRead:
    @property
    def initializer_range(self):
      raise AssertionError("a fully covered suffix needs no text initialization config")
  model.qwen.model.language_model.config = ConfigMustNotBeRead()
  def reject_random(*args, **kwargs):
    raise AssertionError("a fully covered suffix must not consume RNG")
  monkeypatch.setattr(nn.init, "normal_", reject_random)
  before = torch.get_rng_state().clone()
  resident = load_resident_parameters_from_manifest(model, manifest=build_safetensors_manifest(tmp_path),
    device="cpu", dtype=torch.float32)
  assert torch.equal(torch.get_rng_state(), before)
  torch.testing.assert_close(resident.store.tensor("qwen.model.language_model.embed_tokens.trainable_rows"),
    torch.arange(6, 10).reshape(2, 2).float(), rtol=0, atol=0)


def test_bfloat16_fresh_rows_are_seeded_fp32_samples_then_cast(tmp_path, monkeypatch):
  write_fake_model(tmp_path)
  loader = _gui_rows_loader(tmp_path, dtype=torch.bfloat16, std=.063)
  torch.manual_seed(129)
  expected = torch.empty(3, 2, dtype=torch.float32).normal_(mean=0, std=.063).bfloat16()
  torch.manual_seed(129)
  first = loader()
  torch.manual_seed(129)
  second = loader()
  torch.testing.assert_close(first, expected, rtol=0, atol=0)
  assert torch.equal(first, second)


def test_explicit_checkpoint_trainable_rows_resume_verbatim_without_rng_or_local_initializer(tmp_path, monkeypatch):
  explicit = torch.tensor([[.125, -.375], [.0625, .75]])
  write_fake_model(tmp_path, embedding_rows=5, head_rows=5, trainable_rows=explicit)
  before_files = {path.name: hashlib.sha256(path.read_bytes()).hexdigest() for path in tmp_path.iterdir()}
  model = FakeGuiRoot()
  model.qwen.model.language_model.embed_tokens = PartitionedEmbedding.from_embedding(
    model.qwen.model.language_model.embed_tokens, base_vocab_size=3)
  # Resume must not consult an initialization recipe for explicitly saved rows.
  model.qwen.model.language_model.config.initializer_range = "not-used-on-resume"
  def reject_initializer(*args, **kwargs):
    raise AssertionError("saved GUI rows must bypass fresh initialization")
  monkeypatch.setattr(non_backbone_mod, "_make_partitioned_embedding_rows_loader", reject_initializer)
  monkeypatch.setattr(nn.init, "normal_", reject_initializer)
  before_rng = torch.get_rng_state().clone()
  resident = load_resident_parameters_from_manifest(model, manifest=build_safetensors_manifest(tmp_path),
    device="cpu", dtype=torch.float32, strict_source_parameters=True)
  assert torch.equal(torch.get_rng_state(), before_rng)
  torch.testing.assert_close(resident.store.tensor("qwen.model.language_model.embed_tokens.trainable_rows"),
    explicit, rtol=0, atol=0)
  assert resident.locally_initialized_parameter_names == ()
  assert before_files == {path.name: hashlib.sha256(path.read_bytes()).hexdigest() for path in tmp_path.iterdir()}


def partitioned_root():
  model = FakeGuiRoot()
  language = model.qwen.model.language_model
  language.embed_tokens = PartitionedEmbedding.from_embedding(language.embed_tokens, base_vocab_size=3)
  model.qwen.lm_head = PartitionedOutputHead.from_linear(model.qwen.lm_head, base_vocab_size=3)
  return model


@pytest.mark.parametrize("device_dtype", [torch.float32, torch.bfloat16])
def test_partitioned_head_fresh_master_copies_input_once_with_independent_suffix_and_no_second_rng(
    tmp_path, monkeypatch, device_dtype,
):
  write_fake_model(tmp_path)
  model = partitioned_root()
  model.qwen.model.language_model.config.initializer_range = .073
  source_path = tmp_path / "model-00001-of-00001.safetensors"
  before_source = hashlib.sha256(source_path.read_bytes()).hexdigest()
  torch.manual_seed(5090)
  expected = torch.empty(2, 2, dtype=torch.float32).normal_(0, .073)
  expected_rng = torch.get_rng_state().clone()
  torch.manual_seed(5090)
  calls = []
  original = nn.init.normal_
  def record(tensor, mean=0, std=1, generator=None):
    calls.append((tensor.dtype, tuple(tensor.shape), mean, std))
    return original(tensor, mean=mean, std=std, generator=generator)
  monkeypatch.setattr(nn.init, "normal_", record)
  resident = load_resident_parameters_from_manifest(model, manifest=build_safetensors_manifest(tmp_path),
    device="cpu", dtype=device_dtype)
  input_name = "qwen.model.language_model.embed_tokens.trainable_rows"
  output_name = "qwen.lm_head.trainable_rows"
  left, right = resident.store.tensor(input_name), resident.store.tensor(output_name)
  assert calls == [(torch.float32, (2, 2), 0.0, .073)]
  assert torch.equal(torch.get_rng_state(), expected_rng)
  torch.testing.assert_close(left, expected, rtol=0, atol=0)
  torch.testing.assert_close(right, expected, rtol=0, atol=0)
  assert not non_backbone_mod._tensor_byte_ranges_overlap(left, right)
  assert left.data_ptr() != right.data_ptr()
  assert {input_name, output_name}.issubset(resident.locally_initialized_parameter_names)
  assert "qwen.lm_head.weight" not in resident.store.names
  assert "qwen.model.language_model.embed_tokens.weight" not in resident.store.names
  assert {"qwen.lm_head.weight", "qwen.model.language_model.embed_tokens.weight"}.issubset(resident.frozen_store.names)
  head = model.qwen.lm_head
  embedding = model.qwen.model.language_model.embed_tokens
  assert not head.weight.requires_grad and not embedding.weight.requires_grad
  assert head.trainable_rows.requires_grad and embedding.trainable_rows.requires_grad
  torch.testing.assert_close(head.trainable_rows, embedding.trainable_rows, rtol=0, atol=0)
  with torch.no_grad():
    head.trainable_rows.add_(1)
  assert not torch.equal(head.trainable_rows, embedding.trainable_rows)
  assert hashlib.sha256(source_path.read_bytes()).hexdigest() == before_source


def test_partitioned_head_placeholder_never_captures_a_random_gui_tensor():
  loader = non_backbone_mod._make_deferred_output_rows_loader((2, 3), torch.float32)
  assert all(not isinstance(cell.cell_contents, torch.Tensor) for cell in loader.__closure__)
  before = torch.get_rng_state().clone()
  assert loader().shape == (2, 3)
  assert torch.equal(torch.get_rng_state(), before)


def test_partitioned_head_resume_preserves_distinct_saved_sides_without_rng_or_fresh_copy(tmp_path, monkeypatch):
  left = torch.tensor([[.125, -.375], [.0625, .75]])
  right = torch.tensor([[.5, -.25], [.875, -.5]])
  write_fake_model(tmp_path, embedding_rows=5, head_rows=5, trainable_rows=left, output_trainable_rows=right)
  (tmp_path / "config.json").write_text(json.dumps({"guipilot_training": {"version": 1, "output_head": {"kind": "partitioned"}}}))
  model = partitioned_root()
  model.qwen.model.language_model.config.initializer_range = "must-not-be-read"
  before_files = {path.name: hashlib.sha256(path.read_bytes()).hexdigest() for path in tmp_path.iterdir()}
  def reject(*args, **kwargs): raise AssertionError("resume must not initialize or copy from the other side")
  monkeypatch.setattr(non_backbone_mod, "_make_deferred_output_rows_loader", reject)
  monkeypatch.setattr(non_backbone_mod, "_make_partitioned_embedding_rows_loader", reject)
  monkeypatch.setattr(nn.init, "normal_", reject)
  before_rng = torch.get_rng_state().clone()
  resident = load_qwen_resident_parameters(model, model_path=tmp_path, device="cpu", dtype=torch.float32)
  assert torch.equal(torch.get_rng_state(), before_rng)
  torch.testing.assert_close(resident.store.tensor("qwen.model.language_model.embed_tokens.trainable_rows"), left, rtol=0, atol=0)
  torch.testing.assert_close(resident.store.tensor("qwen.lm_head.trainable_rows"), right, rtol=0, atol=0)
  assert resident.locally_initialized_parameter_names == ()
  assert before_files == {path.name: hashlib.sha256(path.read_bytes()).hexdigest() for path in tmp_path.iterdir()}


@pytest.mark.parametrize("missing", ["input", "output"])
def test_partitioned_self_describing_artifact_missing_either_suffix_rejected_before_store_even_direct_non_strict(
    tmp_path, monkeypatch, missing,
):
  values = torch.ones(2, 2)
  write_fake_model(tmp_path, embedding_rows=5, head_rows=5,
    trainable_rows=None if missing == "input" else values,
    output_trainable_rows=None if missing == "output" else values)
  (tmp_path / "config.json").write_text(json.dumps({"guipilot_training": {"version": 1, "output_head": {"kind": "partitioned"}}}))
  model = partitioned_root()
  def reject(*args, **kwargs): raise AssertionError("incomplete artifact must fail before CPU allocation")
  monkeypatch.setattr(non_backbone_mod, "load_cpu_master_store_from_safetensors", reject)
  before = torch.get_rng_state().clone()
  with pytest.raises(RuntimeError, match="both independent input/output rows"):
    load_resident_parameters_from_manifest(model, manifest=build_safetensors_manifest(tmp_path),
      device="cpu", dtype=torch.float32, strict_source_parameters=False)
  assert torch.equal(torch.get_rng_state(), before)


@pytest.mark.parametrize("side", ["input", "output"])
def test_explicit_partitioned_saved_rows_cannot_be_silently_padded(tmp_path, side):
  write_fake_model(tmp_path, embedding_rows=5, head_rows=5,
    trainable_rows=torch.ones(1 if side == "input" else 2, 2),
    output_trainable_rows=torch.ones(1 if side == "output" else 2, 2))
  with pytest.raises(ValueError, match="rows require an exact shape"):
    load_resident_parameters_from_manifest(partitioned_root(), manifest=build_safetensors_manifest(tmp_path),
      device="cpu", dtype=torch.float32)


def test_fresh_output_copies_final_partial_source_input_not_unused_frozen_head_tail(tmp_path):
  write_fake_model(tmp_path, embedding_rows=4, head_rows=5)
  model = partitioned_root()
  resident = load_resident_parameters_from_manifest(model, manifest=build_safetensors_manifest(tmp_path),
    device="cpu", dtype=torch.float32)
  left = resident.store.tensor("qwen.model.language_model.embed_tokens.trainable_rows")
  right = resident.store.tensor("qwen.lm_head.trainable_rows")
  assert torch.equal(left, right)
  assert torch.equal(left[0], torch.tensor([6., 7.]))
  assert not torch.equal(right, model.qwen.lm_head.weight[3:])


def test_generic_store_export_roundtrip_keeps_two_trained_suffixes_and_unused_frozen_shadows(tmp_path, monkeypatch):
  from guipilot.training.production_checkpoint import save_parameter_stores_hf_folder
  source = tmp_path / "base"
  source.mkdir()
  write_fake_model(source)
  model = partitioned_root()
  resident = load_resident_parameters_from_manifest(model, manifest=build_safetensors_manifest(source),
    device="cpu", dtype=torch.float32)
  left = torch.tensor([[.125, -.375], [.0625, .75]])
  right = torch.tensor([[.5, -.25], [.875, -.5]])
  resident.store.tensor("qwen.model.language_model.embed_tokens.trainable_rows").copy_(left)
  resident.store.tensor("qwen.lm_head.trainable_rows").copy_(right)
  def reject_merge(*args, **kwargs):
    raise AssertionError("generic store export must not materialize a merged vocabulary W")
  monkeypatch.setattr(model.qwen.lm_head, "merged_weight", reject_merge)
  monkeypatch.setattr(model.qwen.model.language_model.embed_tokens, "merged_weight", reject_merge)
  artifact = tmp_path / "artifact"
  save_parameter_stores_hf_folder(artifact, (resident.store, resident.frozen_store),
    name_mapping=QwenWeightNameMapping(), max_shard_bytes=32)
  (artifact / "config.json").write_text(json.dumps({"guipilot_training": {"version": 1,
    "output_head": {"kind": "partitioned"}}}))
  index = json.loads((artifact / "model.safetensors.index.json").read_text())
  assert "model.language_model.embed_tokens.trainable_rows" in index["weight_map"]
  assert "lm_head.trainable_rows" in index["weight_map"]
  restored_model = partitioned_root()
  restored_model.qwen.model.language_model.config.initializer_range = "not-used"
  before_rng = torch.get_rng_state().clone()
  restored = load_qwen_resident_parameters(restored_model, model_path=artifact,
    device="cpu", dtype=torch.float32)
  assert torch.equal(before_rng, torch.get_rng_state())
  torch.testing.assert_close(restored.store.tensor("qwen.model.language_model.embed_tokens.trainable_rows"), left, rtol=0, atol=0)
  torch.testing.assert_close(restored.store.tensor("qwen.lm_head.trainable_rows"), right, rtol=0, atol=0)
  assert torch.count_nonzero(restored_model.qwen.lm_head.weight[3:]) == 0
  assert not torch.equal(restored_model.qwen.lm_head.trainable_rows, restored_model.qwen.lm_head.weight[3:])
  hidden = torch.tensor([[1., 2.]])
  logits = restored_model.qwen.lm_head(hidden)
  torch.testing.assert_close(logits[:, 3:], torch.nn.functional.linear(hidden, right), rtol=0, atol=0)


@pytest.mark.parametrize("defect", ["tied_suffix", "unfrozen_base", "mismatched_boundary"])
def test_partitioned_pair_contract_rejects_alias_or_double_training(tmp_path, defect):
  write_fake_model(tmp_path)
  model = partitioned_root()
  if defect == "tied_suffix":
    model.qwen.lm_head.trainable_rows = model.qwen.model.language_model.embed_tokens.trainable_rows
  elif defect == "unfrozen_base":
    model.qwen.lm_head.weight.requires_grad_(True)
  else:
    model.qwen.lm_head.base_vocab_size = 2
  with pytest.raises(RuntimeError, match="must|Only"):
    load_resident_parameters_from_manifest(model, manifest=build_safetensors_manifest(tmp_path),
      device="cpu", dtype=torch.float32)


class NativeSemanticTokenizer:
  def __len__(self): return 248320
  def get_added_vocab(self): return {}
  def encode(self, text, *, add_special_tokens):
    assert add_special_tokens is False
    return [ord(char) % 61 + 1 for char in text]


def canonical_partitioned_root():
  model = FakeGuiRoot()
  model.config = SimpleNamespace(input_embedding_initialization_kind="semantic_mean_norm_noise_v1")
  language = model.qwen.model.language_model
  language.embed_tokens = PartitionedEmbedding.from_embedding(
    nn.Embedding(252908, 2, device="meta"), base_vocab_size=248320)
  model.qwen.lm_head = PartitionedOutputHead.from_linear(
    nn.Linear(2, 252908, bias=False, device="meta"), base_vocab_size=248320)
  return model


def install_native_semantic_tokenizer(monkeypatch, tmp_path):
  from transformers import AutoTokenizer
  calls = []
  def load(path, **kwargs):
    calls.append((path, kwargs))
    assert path == str(tmp_path) and kwargs == {"local_files_only": True}
    return NativeSemanticTokenizer()
  monkeypatch.setattr(AutoTokenizer, "from_pretrained", load)
  return calls


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_semantic_fresh_loader_gathers_only_native_anchor_slices_and_preserves_other_normal_rows(tmp_path, monkeypatch, dtype):
  from guipilot.models.gui_semantic_initialization import prepare_semantic_rows, apply_prepared_semantic_rows_
  write_fake_model(tmp_path, embedding_rows=248320, head_rows=248320)
  before_source = {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in tmp_path.iterdir()}
  manifest = build_safetensors_manifest(tmp_path)
  entry = manifest.entries["model.language_model.embed_tokens.weight"]
  tokenizer_calls = install_native_semantic_tokenizer(monkeypatch, tmp_path)
  plan = prepare_semantic_rows(NativeSemanticTokenizer(), base_vocab_size=248320)
  selected = torch.tensor([[2*i, 2*i+1] for i in plan.unique_old_token_ids], dtype=torch.float32)
  torch.manual_seed(341)
  expected = torch.empty(4588, 2).normal_(0, .031).to(dtype)
  after_normal_rng = torch.get_rng_state().clone()
  original_normal = expected.clone()
  expected_receipt = apply_prepared_semantic_rows_(expected, selected, plan, noise_ratio=.01, seed=0)
  torch.manual_seed(341)
  calls = []
  original_safe_open = non_backbone_mod.safe_open
  class SliceOnlyHandle:
    def __init__(self, *args, **kwargs): self.inner = original_safe_open(*args, **kwargs)
    def __enter__(self):
      self.inner.__enter__()
      return self
    def __exit__(self, *args): return self.inner.__exit__(*args)
    def get_tensor(self, name): raise AssertionError("semantic loader must not materialize full native embedding")
    def get_slice(self, name):
      native = self.inner.get_slice(name)
      class LoggedSlice:
        def __getitem__(self, key):
          assert isinstance(key, slice) and key.start >= 0
          calls.append((key.start, key.stop))
          return native[key]
      return LoggedSlice()
  monkeypatch.setattr(non_backbone_mod, "safe_open", SliceOnlyHandle)
  receipt = {}
  loader = non_backbone_mod._make_partitioned_embedding_rows_loader(
    manifest=manifest, entry=entry, start_row=248320, target_shape=(4588, 2),
    dtype=dtype, initializer_range=.031, semantic_initialization=True, initialization_receipt=receipt)
  actual = loader()
  assert tokenizer_calls == [(str(tmp_path), {"local_files_only": True})]
  assert [i for first, last in calls for i in range(first, last)] == list(plan.unique_old_token_ids)
  assert sum(last-first for first, last in calls) == len(plan.unique_old_token_ids) < 248320
  assert torch.equal(torch.get_rng_state(), after_normal_rng)
  torch.testing.assert_close(actual, expected, rtol=0, atol=0)
  ignored = torch.ones(4588, dtype=torch.bool)
  ignored[list(plan.destination_row_indices)] = False
  assert torch.equal(actual[ignored], original_normal[ignored])
  assert receipt == expected_receipt and receipt["covered_rows"] == 82 and receipt["fallback_rows"] == 4506
  assert before_source == {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in tmp_path.iterdir()}


def test_semantic_fresh_resident_copies_final_82_rows_to_independent_output_and_records_actual_receipt(tmp_path, monkeypatch):
  write_fake_model(tmp_path, embedding_rows=248320, head_rows=248320)
  calls = install_native_semantic_tokenizer(monkeypatch, tmp_path)
  model = canonical_partitioned_root()
  resident = load_resident_parameters_from_manifest(model, manifest=build_safetensors_manifest(tmp_path),
    device="cpu", dtype=torch.bfloat16)
  left = resident.store.tensor("qwen.model.language_model.embed_tokens.trainable_rows")
  right = resident.store.tensor("qwen.lm_head.trainable_rows")
  assert calls and torch.equal(left, right)
  assert not non_backbone_mod._tensor_byte_ranges_overlap(left, right)
  assert model.input_embedding_initialization_receipt == resident.input_embedding_initialization_receipt
  assert resident.input_embedding_initialization_receipt["kind"] == "semantic_mean_norm_noise_v1"
  assert resident.input_embedding_initialization_receipt["covered_rows"] == 82
  assert resident.input_embedding_initialization_receipt["calibration_l2_norm"] > 0


@pytest.mark.parametrize("bad_tokenizer", ["unavailable", "extended"])
def test_semantic_cannot_silently_fallback_when_original_local_tokenizer_is_unavailable_or_extended(tmp_path, monkeypatch, bad_tokenizer):
  from transformers import AutoTokenizer
  write_fake_model(tmp_path, embedding_rows=248320, head_rows=248320)
  def load(*args, **kwargs):
    assert kwargs == {"local_files_only": True}
    if bad_tokenizer == "unavailable":
      raise OSError("local tokenizer missing")
    class Extended(NativeSemanticTokenizer):
      def get_added_vocab(self): return {"<|gui_key_000|>": 248330}
    return Extended()
  monkeypatch.setattr(AutoTokenizer, "from_pretrained", load)
  def reject_store(*args, **kwargs): raise AssertionError("invalid tokenizer must fail before packed stores")
  monkeypatch.setattr(non_backbone_mod, "load_cpu_master_store_from_safetensors", reject_store)
  error = OSError if bad_tokenizer == "unavailable" else ValueError
  with pytest.raises(error, match="local tokenizer missing|original local tokenizer"):
    load_resident_parameters_from_manifest(canonical_partitioned_root(), manifest=build_safetensors_manifest(tmp_path),
      device="cpu", dtype=torch.float32)


def test_semantic_partial_full_source_suffix_rejects_before_tokenizer_rng_or_store(tmp_path, monkeypatch):
  write_fake_model(tmp_path, embedding_rows=248321, head_rows=248320)
  def reject(*args, **kwargs): raise AssertionError("partial GUI source must be rejected without initialization")
  monkeypatch.setattr(non_backbone_mod, "_prepare_partitioned_embedding_semantics", reject)
  monkeypatch.setattr(non_backbone_mod, "load_cpu_master_store_from_safetensors", reject)
  before = torch.get_rng_state().clone()
  with pytest.raises(ValueError, match="without any GUI suffix"):
    load_resident_parameters_from_manifest(canonical_partitioned_root(), manifest=build_safetensors_manifest(tmp_path),
      device="cpu", dtype=torch.float32)
  assert torch.equal(torch.get_rng_state(), before)


def test_semantic_explicit_resume_preserves_two_sides_recipe_and_rng_without_any_recalculation(tmp_path, monkeypatch):
  left = torch.arange(9176).reshape(4588, 2).float()*.0001
  right = left+1
  write_fake_model(tmp_path, embedding_rows=252908, head_rows=252908, trainable_rows=left, output_trainable_rows=right)
  receipt = {"kind": "semantic_mean_norm_noise_v1", "covered_rows": 82, "fallback_rows": 4506,
    "description_sha256": "a"*64, "tokenization_sha256": "b"*64, "noise_ratio": .01, "seed": 0,
    "calibration_kind": "median_l2_of_unique_old_description_rows", "calibration_l2_norm": 1.34, "compute_dtype": "float32"}
  (tmp_path / "config.json").write_text(json.dumps({"guipilot_training": {"version": 1,
    "output_head": {"kind": "partitioned"}, "input_embedding": {"initialization": receipt}}}))
  model = canonical_partitioned_root()
  def reject(*args, **kwargs): raise AssertionError("explicit saved rows must bypass tokenizer/recipe/RNG")
  monkeypatch.setattr(non_backbone_mod, "_make_partitioned_embedding_rows_loader", reject)
  monkeypatch.setattr(non_backbone_mod, "_prepare_partitioned_embedding_semantics", reject)
  monkeypatch.setattr(nn.init, "normal_", reject)
  before = torch.get_rng_state().clone()
  resident = load_qwen_resident_parameters(model, model_path=tmp_path, device="cpu", dtype=torch.float32)
  assert torch.equal(torch.get_rng_state(), before)
  assert torch.equal(resident.store.tensor("qwen.model.language_model.embed_tokens.trainable_rows"), left)
  assert torch.equal(resident.store.tensor("qwen.lm_head.trainable_rows"), right)
  assert resident.input_embedding_initialization_receipt == receipt == model.input_embedding_initialization_receipt
  assert resident.locally_initialized_parameter_names == ()


def test_semantic_noncanonical_toy_requires_explicit_normal_recipe(tmp_path, monkeypatch):
  write_fake_model(tmp_path)
  model = partitioned_root()
  model.config = SimpleNamespace(input_embedding_initialization_kind="semantic_mean_norm_noise_v1")
  with pytest.raises(ValueError, match="canonical untouched"):
    load_resident_parameters_from_manifest(model, manifest=build_safetensors_manifest(tmp_path), device="cpu", dtype=torch.float32)
  model.config.input_embedding_initialization_kind = "qwen_normal"
  result = load_resident_parameters_from_manifest(model, manifest=build_safetensors_manifest(tmp_path), device="cpu", dtype=torch.float32)
  assert result.input_embedding_initialization_receipt == {"kind": "qwen_normal"}
