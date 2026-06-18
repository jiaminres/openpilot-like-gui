import torch

from guipilot.data import GuiTextPairBatch
from guipilot.models import build_tiny_gui_vla_model
from guipilot.training import (
  SupervisedTrainerConfig,
  TrainerState,
  batch_to_model_kwargs,
  load_training_checkpoint,
  train_supervised,
)


def test_tiny_supervised_training_saves_and_loads_checkpoint(tmp_path):
  torch.manual_seed(11)
  model = build_tiny_gui_vla_model()
  optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=0.0)

  result = train_supervised(
    model,
    optimizer,
    SupervisedTrainerConfig(max_steps=2, device="cpu", output_dir=tmp_path),
  )

  assert result.state.step == 2
  assert len(result.state.losses) == 2
  assert result.checkpoint_path.exists()

  expected = {name: tensor.detach().clone() for name, tensor in model.state_dict().items()}
  restored = build_tiny_gui_vla_model()
  restored_optimizer = torch.optim.AdamW(restored.parameters(), lr=1e-3, weight_decay=0.0)
  restored_state = load_training_checkpoint(result.checkpoint_path, restored, restored_optimizer)

  assert restored_state.step == 2
  assert restored_state.losses == result.state.losses
  for name, tensor in restored.state_dict().items():
    assert torch.equal(tensor, expected[name])


def test_tiny_supervised_training_resumes_from_state(tmp_path):
  model = build_tiny_gui_vla_model()
  optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=0.0)

  first = train_supervised(
    model,
    optimizer,
    SupervisedTrainerConfig(max_steps=1, device="cpu", output_dir=tmp_path / "first"),
  )

  resumed_model = build_tiny_gui_vla_model()
  resumed_optimizer = torch.optim.AdamW(resumed_model.parameters(), lr=1e-3, weight_decay=0.0)
  state = load_training_checkpoint(first.checkpoint_path, resumed_model, resumed_optimizer)
  resumed = train_supervised(
    resumed_model,
    resumed_optimizer,
    SupervisedTrainerConfig(max_steps=3, device="cpu", output_dir=tmp_path / "resumed"),
    initial_state=state,
  )

  assert resumed.state.step == 3
  assert len(resumed.state.losses) == 3
  assert resumed.state.losses[0] == first.state.losses[0]


def test_tiny_training_noops_when_initial_state_already_complete(tmp_path):
  model = build_tiny_gui_vla_model()
  optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=0.0)

  result = train_supervised(
    model,
    optimizer,
    SupervisedTrainerConfig(max_steps=2, device="cpu", output_dir=tmp_path),
    initial_state=TrainerState(step=2, last_loss=1.5, losses=[2.0, 1.5]),
  )

  assert result.state.step == 2
  assert result.state.losses == [2.0, 1.5]
  assert result.checkpoint_path.exists()


def test_batch_to_model_kwargs_forwards_native_qwen_visual_fields():
  batch = GuiTextPairBatch(
    input_ids=torch.tensor([[1, 2]], dtype=torch.long),
    labels=torch.tensor([[-100, 2]], dtype=torch.long),
    attention_mask=torch.ones((1, 2), dtype=torch.long),
    context_lengths=(1,),
    target_lengths=(1,),
    target_chunk_starts=(0,),
    pixel_values=torch.ones((1, 3, 4, 4), dtype=torch.float32),
    image_grid_thw=torch.tensor([[1, 2, 2]], dtype=torch.long),
    mm_token_type_ids=torch.tensor([[0, 1]], dtype=torch.int32),
  )

  kwargs = batch_to_model_kwargs(batch, device=torch.device("cpu"))

  assert kwargs["pixel_values"].shape == (1, 3, 4, 4)
  assert kwargs["image_grid_thw"].tolist() == [[1, 2, 2]]
  assert kwargs["mm_token_type_ids"].dtype == torch.int32
