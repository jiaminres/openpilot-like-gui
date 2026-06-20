from types import SimpleNamespace

import torch

import guipilot.models.qwen_gui_vla as qwen_gui_vla_mod
from guipilot.models.qwen_gui_vla import GuiVLAModel


def test_gui_vla_model_forward_delegates_to_qwen_forward():
  qwen = FakeQwenMoeForRuntimeLoss()
  model = GuiVLAModel(qwen=qwen, resize_qwen_vocab=False)
  input_ids = torch.tensor([[0, 1, 2, 3]], dtype=torch.long)
  labels = torch.tensor([[-100, -100, -100, 2]], dtype=torch.long)

  output = model(input_ids=input_ids, labels=labels, logits_to_keep=2)

  assert qwen.forward_calls == 1
  assert output.logits.shape == (1, 2, qwen.vocab_size)
  assert torch.isfinite(output.loss)


def test_gui_vla_resident_forward_keeps_explicit_layer_management(monkeypatch):
  qwen = FakeQwenMoeForRuntimeLoss()
  qwen.raise_on_forward = True
  model = GuiVLAModel(qwen=qwen, resize_qwen_vocab=False)
  input_ids = torch.tensor([[0, 1, 2, 3]], dtype=torch.long)
  labels = torch.tensor([[-100, -100, -100, 2]], dtype=torch.long)

  monkeypatch.setattr(qwen_gui_vla_mod, "require_qwen3_5_moe_runtime", lambda: FakeQwenRuntime)

  output = model(
    input_ids=input_ids,
    labels=labels,
    logits_to_keep=2,
    resident_controller=FakeResidentController(),
    allow_grad_with_residency=True,
  )

  assert qwen.forward_calls == 0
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
    self.forward_calls = 0
    self.raise_on_forward = False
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
    del args
    if self.raise_on_forward:
      raise AssertionError("resident GuiVLAModel.forward must not call qwen.forward")
    self.forward_calls += 1
    inputs_embeds = kwargs["inputs_embeds"]
    logits_to_keep = kwargs.get("logits_to_keep", 0)
    labels = kwargs.get("labels")
    slice_indices = slice(-logits_to_keep, None) if isinstance(logits_to_keep, int) and logits_to_keep > 0 else slice(None)
    logits = self.lm_head(inputs_embeds[:, slice_indices, :])
    loss = None
    if labels is not None:
      loss = qwen_gui_vla_mod._qwen_causal_lm_loss(logits, labels, vocab_size=self.vocab_size)
    return SimpleNamespace(
      loss=loss,
      logits=logits,
      past_key_values=kwargs.get("past_key_values"),
      hidden_states=inputs_embeds,
      attentions=None,
      router_logits=None,
    )


class FakeResidentController:
  def ensure_layer_resident(self, layer_index: int) -> None:
    del layer_index
