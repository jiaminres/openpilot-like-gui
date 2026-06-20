import pytest
import torch
from torch.nn import functional as F

from guipilot.training.losses import qwen_causal_lm_loss


def test_qwen_causal_lm_loss_matches_full_sequence_shift():
  logits = torch.tensor(
    [
      [
        [0.0, 2.0, 0.0, 0.0],
        [0.0, 0.0, 3.0, 0.0],
        [9.0, 0.0, 0.0, 0.0],
        [0.0, 0.0, 0.0, 9.0],
      ]
    ]
  )
  labels = torch.tensor([[-100, 1, 2, -100]])

  loss = qwen_causal_lm_loss(logits, labels)
  expected = F.cross_entropy(
    torch.stack((logits[0, 0], logits[0, 1])),
    torch.tensor([1, 2]),
  )

  assert torch.allclose(loss, expected)


def test_qwen_causal_lm_loss_aligns_tail_logits_with_tail_shifted_labels():
  logits = torch.tensor(
    [
      [
        [0.0, 0.0, 0.0, 4.0],
        [0.0, 5.0, 0.0, 0.0],
        [8.0, 0.0, 0.0, 0.0],
      ]
    ]
  )
  labels = torch.tensor([[-100, -100, 2, 3, 1]])

  loss = qwen_causal_lm_loss(logits, labels, vocab_size=4)
  expected = F.cross_entropy(
    torch.stack((logits[0, 0], logits[0, 1])),
    torch.tensor([3, 1]),
  )

  assert torch.allclose(loss, expected)


def test_qwen_causal_lm_loss_rejects_batches_without_supervised_tokens():
  logits = torch.zeros((1, 2, 4))
  labels = torch.full((1, 5), -100, dtype=torch.long)

  with pytest.raises(ValueError, match="no supervised token"):
    qwen_causal_lm_loss(logits, labels)
