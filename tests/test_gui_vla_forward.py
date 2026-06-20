from types import SimpleNamespace

import torch

import guipilot.models.qwen_gui_vla as qwen_gui_vla_mod
from guipilot.models.qwen_gui_vla import GuiVLAModel


def test_qwen_moe_forward_uses_project_owned_loss(monkeypatch):
  qwen = FakeQwenMoeForRuntimeLoss()
  model = GuiVLAModel(qwen=qwen, resize_qwen_vocab=False)
  input_ids = torch.tensor([[0, 1, 2, 3]], dtype=torch.long)
  labels = torch.tensor([[-100, -100, -100, 2]], dtype=torch.long)

  monkeypatch.setattr(qwen_gui_vla_mod, "require_qwen3_5_moe_runtime", lambda: FakeQwenRuntime)

  output = model(input_ids=input_ids, labels=labels, logits_to_keep=2)

  assert output.logits.shape == (1, 2, qwen.vocab_size)
  assert torch.isfinite(output.loss)


def test_gui_vla_model_forward_does_not_call_qwen_forward(monkeypatch):
  qwen = FakeQwenMoeForRuntimeLoss()
  model = GuiVLAModel(qwen=qwen, resize_qwen_vocab=False)
  input_ids = torch.tensor([[0, 1, 2, 3]], dtype=torch.long)
  labels = torch.tensor([[-100, -100, -100, 2]], dtype=torch.long)

  monkeypatch.setattr(qwen_gui_vla_mod, "require_qwen3_5_moe_runtime", lambda: FakeQwenRuntime)

  output = model(input_ids=input_ids, labels=labels, logits_to_keep=2)

  assert output.logits.shape == (1, 2, qwen.vocab_size)
  assert torch.isfinite(output.loss)


class FakeQwenRuntime:
  DynamicCache = object

  @staticmethod
  def create_causal_mask(**kwargs):
    del kwargs
    return None

  @staticmethod
  def apply_mask_to_padding_states(hidden_states, attention_mask):
    del attention_mask
    return hidden_states

  @staticmethod
  def update_linear_attention_mask(text_model, attention_mask, past_key_values=None):
    return text_model._update_linear_attn_mask(attention_mask, past_key_values)

  @staticmethod
  def rotary_position_embeddings(text_model, hidden_states, rope_position_ids):
    return text_model.rotary_emb(hidden_states, rope_position_ids)

  @staticmethod
  def decoder_layer_forward(layer, hidden_states, **kwargs):
    return layer(
      hidden_states,
      position_embeddings=kwargs["position_embeddings"],
      attention_mask=kwargs["attention_mask"],
      position_ids=kwargs["text_position_ids"],
      past_key_values=kwargs["past_key_values"],
      use_cache=kwargs.get("use_cache"),
    )

  @staticmethod
  def final_norm(text_model, hidden_states):
    return text_model.norm(hidden_states)


class FakeQwenMoeTextModel(torch.nn.Module):
  def __init__(self, *, vocab_size: int, hidden_size: int):
    super().__init__()
    self.embed_tokens = torch.nn.Embedding(vocab_size, hidden_size)
    self.layers = torch.nn.ModuleList()
    self.norm = torch.nn.Identity()
    self.config = SimpleNamespace(layer_types=(), num_hidden_layers=0)

  def rotary_emb(self, hidden_states, position_ids):
    del hidden_states, position_ids
    return None, None

  def _update_linear_attn_mask(self, attention_mask, past_key_values):
    del past_key_values
    return attention_mask


class FakeQwenMoeForRuntimeLoss(torch.nn.Module):
  def __init__(self):
    super().__init__()
    self.vocab_size = 8
    hidden_size = 5
    text_model = FakeQwenMoeTextModel(vocab_size=self.vocab_size, hidden_size=hidden_size)
    self.model = torch.nn.Module()
    self.model.language_model = text_model
    self.lm_head = torch.nn.Linear(hidden_size, self.vocab_size, bias=False)
    self.config = SimpleNamespace(text_config=SimpleNamespace(vocab_size=self.vocab_size))

  def get_input_embeddings(self):
    return self.model.language_model.embed_tokens

  def loss_function(self, *args, **kwargs):
    del args, kwargs
    raise AssertionError("GuiVLAModel.forward must not call qwen.loss_function")

  def forward(self, *args, **kwargs):
    del args, kwargs
    raise AssertionError("GuiVLAModel.forward must not call qwen.forward")
