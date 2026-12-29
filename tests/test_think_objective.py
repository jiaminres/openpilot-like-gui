"""Independent dense-oracle checks for the two thought-opening objectives."""
import pytest
import torch
import torch.nn.functional as F

from guipilot.training.frozen_head_loss import chunked_frozen_linear_cross_entropy
from guipilot.training.qwen_lora_resident_training import masked_causal_lm_loss_from_hidden


@pytest.mark.parametrize("chunk", [1, 2, 4, 23])
@pytest.mark.parametrize("opening", [0, 4, 10])
def test_positive_and_negative_rows_match_full_vocab_and_hidden_gradient(chunk, opening):
    torch.manual_seed(113)
    w = torch.randn(11, 7, dtype=torch.float64)
    h = torch.randn(6, 7, dtype=torch.float64, requires_grad=True)
    labels = torch.tensor([opening, 1, 2, 3, 5, 6])
    weights = torch.tensor([4., 1., 1., 1., 1., 1.], dtype=h.dtype)
    rows = torch.tensor([1, 4])
    obj, plain = chunked_frozen_linear_cross_entropy(w, h, labels, chunk_size=chunk,
        token_weights=weights, return_unweighted_loss=True, negative_rows=rows, negative_token=opening)
    logits = h @ w.T
    ce = F.cross_entropy(logits, labels, reduction="none")
    negative = -torch.log1p(-logits.softmax(-1)[rows, opening])
    expected = ((ce*weights).sum() + negative.sum()) / (weights.sum()+len(rows))
    torch.testing.assert_close(obj, expected)
    torch.testing.assert_close(plain, ce.mean())
    grad, = torch.autograd.grad(obj * .25, h)
    ref, = torch.autograd.grad(expected * .25, h)
    torch.testing.assert_close(grad, ref, rtol=1e-11, atol=1e-12)
    assert not plain.requires_grad and w.grad is None


def test_confident_wrong_opening_stays_finite_and_suppresses_it():
    logits = torch.tensor([[1000.,-1000.,0.]], requires_grad=True)
    obj = chunked_frozen_linear_cross_entropy(torch.eye(3), logits, torch.tensor([2]),
        chunk_size=1, negative_rows=torch.tensor([0]), negative_token=0)
    torch.testing.assert_close(obj, torch.tensor(1000.))
    grad, = torch.autograd.grad(obj, logits)
    torch.testing.assert_close(grad, torch.tensor([[1.,0.,-1.]]))


def test_negative_only_applies_to_first_new_action_not_history_or_padding(monkeypatch):
    monkeypatch.setattr("guipilot.subtask_text.THINK_OPEN_ID", 0)
    head = torch.nn.Linear(5, 5, bias=False, dtype=torch.float64)
    head.native_frozen_vocab = True
    head.weight.requires_grad_(False)
    head.weight.copy_(torch.eye(5))
    hidden = torch.randn(3, 6, 5, dtype=torch.float64, requires_grad=True)
    # Teacher: masked <think>, text, closing tag, action and EOS.
    labels = torch.tensor([[-100,-100,1,2,3,4],[-100,3,4,-100,-100,-100],[-100,-100,0,1,3,4]])
    weights = (labels != -100).double()
    weights[2,2] = 4
    obj, raw = masked_causal_lm_loss_from_hidden(
        hidden, head, labels, token_weights=weights, negative_rows=torch.tensor([4]),
        return_unweighted_loss=True)
    mask = labels[:,1:] != -100
    scores = hidden[:,:-1][mask]
    ce = F.cross_entropy(scores, labels[:,1:][mask], reduction="none")
    ref = ((ce * weights[:,1:][mask]).sum() - torch.log1p(-hidden[1,0].softmax(-1)[0])) / 14
    torch.testing.assert_close(raw, ce.mean())
    torch.testing.assert_close(obj, ref)
    torch.testing.assert_close(torch.autograd.grad(obj, hidden)[0],torch.autograd.grad(ref, hidden)[0])


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_think_objective_bf16_on_device_across_imperfect_chunk_boundary():
    torch.manual_seed(391)
    h = torch.randn(29, 64, device="cuda", dtype=torch.bfloat16, requires_grad=True)
    w = (torch.randn(1025, 64, device="cuda") / 8).bfloat16()
    labels = torch.arange(29, device=h.device)
    opening = 1024
    labels[0] = opening
    weights = torch.ones(29, device=h.device)
    weights[0] = 4.
    rows = torch.tensor([1, 5, 10, 24], device=h.device)
    obj, raw = chunked_frozen_linear_cross_entropy(w, h, labels, chunk_size=256,
        token_weights=weights, return_unweighted_loss=True, negative_rows=rows, negative_token=opening)
    logits = h.float() @ w.float().T
    ce = F.cross_entropy(logits, labels, reduction="none")
    ref = ((weights * ce).sum() - torch.log1p(-logits.softmax(-1)[rows, opening]).sum()) / 36
    torch.testing.assert_close(obj, ref)
    torch.testing.assert_close(raw, ce.mean())
    g, = torch.autograd.grad(obj, h)
    baseline, = torch.autograd.grad(ref, h)
    torch.testing.assert_close(g, baseline, atol=6e-5, rtol=1e-2)
