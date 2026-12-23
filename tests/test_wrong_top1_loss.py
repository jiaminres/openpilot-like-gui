"""Compare the production streaming gradient with an independent dense oracle."""
import pytest
import torch
from torch.nn import functional as F

from guipilot.training.frozen_head_loss import chunked_frozen_linear_cross_entropy
from guipilot.training.qwen_lora_resident_training import masked_causal_lm_loss_from_hidden
from guipilot.training.token_loss_policy import NATIVE_LOSS_FORMULA


def dense(logits, labels, weights=None):
    ce = F.cross_entropy(logits, labels, reduction="none")
    best = logits.argmax(-1)
    rest = logits.masked_fill(F.one_hot(best, logits.shape[1]).bool(), -torch.inf)
    penalty = torch.where(best != labels, logits.logsumexp(1) - rest.logsumexp(1), 0.)
    rows = ce + penalty
    return (rows.mean() if weights is None else (rows * weights).sum() / weights.sum()), ce.mean()


def test_new_loss_and_plain_ce_have_distinct_window_and_ema_values():
    from guipilot.recorder.training_ui import (
        training_window_loss_status_line, training_objective_status_lines,
        training_loss_definition, training_token_weighted_loss_trend, training_phase_markers,
    )
    old = dict(loss_weighting="uniform", configured_micro_batch_size=8,
               gradient_accumulation_steps=10, supervised_token_count=3)
    new = dict(old, loss_formula=NATIVE_LOSS_FORMULA, window_supervised_token_count=3,
               unweighted_loss=1.25, wrong_top1_penalty=.5, loss_token_sum=3.75,
               window_loss=1.75, window_unweighted_loss=1.25, window_loss_token_sum=3.75)
    rows = [(1, 5., old), (2, 1.75, new)]
    assert training_loss_definition(old) != training_loss_definition(new)
    assert training_token_weighted_loss_trend(rows)[-1] == pytest.approx((2, 1.25, 3))
    assert training_token_weighted_loss_trend([(1, 5., dict(old, loss_formula=NATIVE_LOSS_FORMULA))]) == ()
    assert "CE+惩罚" in training_phase_markers(rows)[-1][1]
    assert "窗口损失：1.7500" in training_window_loss_status_line(new)
    assert "普通CE：1.2500" in training_window_loss_status_line(new)
    assert "惩罚：0.5000" in training_objective_status_lines(new, loss=1.75)[0]


@pytest.mark.parametrize("chunk", [1, 2, 5, 32])
@pytest.mark.parametrize("weighted", [False, True])
def test_wrong_top1_global_not_per_chunk(chunk, weighted):
    torch.manual_seed(39)
    h = torch.randn(11, 7, dtype=torch.float64, requires_grad=True)
    w = torch.randn(19, 7, dtype=torch.float64)
    labels = (h @ w.T).argmax(-1)
    labels[1::2] = (labels[1::2] + 5) % len(w)
    weights = torch.linspace(.01, 2., 11, dtype=h.dtype) if weighted else None
    loss, ce = chunked_frozen_linear_cross_entropy(
        w, h, labels, chunk_size=chunk, token_weights=weights, return_unweighted_loss=True,
        penalize_wrong_top1=True)
    expected, raw = dense(h @ w.T, labels, weights)
    torch.testing.assert_close(loss, expected, rtol=1e-12, atol=1e-12)
    torch.testing.assert_close(ce, raw, rtol=1e-12, atol=1e-12)
    assert not ce.requires_grad
    torch.testing.assert_close(torch.autograd.grad(.37 * loss, h)[0],
                               torch.autograd.grad(.37 * expected, h)[0], rtol=1e-11, atol=1e-12)


def test_native_dispatch_shift_mask_and_window_scaling(monkeypatch):
    monkeypatch.setenv("GUIPILOT_HEAD_VOCAB_CHUNK", "2")
    head = torch.nn.Linear(4, 4, bias=False, dtype=torch.float64)
    head.weight.requires_grad_(False)
    head.weight.copy_(torch.eye(4))
    head.native_frozen_vocab = True
    hidden = torch.tensor([[[1,2,3,4],[4,3,2,1],[2,1,5,1],[0,0,0,0]],
                           [[1,3,2,1],[4,3,2,1],[2,5,0,1],[5,5,5,5]]],
                          dtype=torch.float64, requires_grad=True)
    labels = torch.tensor([[-100, 3, -100, -100], [-100, 0, 3, 2]])
    mask = labels[:, 1:] != -100
    expected, ce = dense(hidden[:, :-1][mask], labels[:, 1:][mask])
    combined = 0
    diagnostic = 0
    for x, y, n in zip(hidden.split(1), labels.split(1), (1, 3)):
        loss, raw = masked_causal_lm_loss_from_hidden(
            x, head, y, prevalidated_supervised_token_count=n, return_unweighted_loss=True)
        if n == 1:
            torch.testing.assert_close(loss, raw)
        else:
            assert loss > raw
        combined = combined + loss * (n / 4)
        diagnostic = diagnostic + raw * (n / 4)
    torch.testing.assert_close(combined, expected)
    torch.testing.assert_close(diagnostic, ce)
    actual_grad, = torch.autograd.grad(combined, hidden)
    torch.testing.assert_close(actual_grad, torch.autograd.grad(expected, hidden)[0])
    assert not actual_grad[0, 1:].count_nonzero() and not actual_grad[:, -1].count_nonzero()
    assert head.weight.grad is None


@pytest.mark.parametrize("chunk", [1, 3, 8])
def test_saturated_wrong_winner_and_ties_stay_finite(chunk):
    h = torch.tensor([[1000., 0., 0., -1000.], [0., -5., 0., -6.],
                      [0., -5., 0., -6.], [0., 0., 0., 1000.]], requires_grad=True)
    labels = torch.tensor([1, 0, 2, 3])
    loss = chunked_frozen_linear_cross_entropy(torch.eye(4), h, labels,
                                               chunk_size=chunk, penalize_wrong_top1=True)
    grad, = torch.autograd.grad(loss, h)
    expected, _ = dense(h, labels)
    assert torch.isfinite(loss) and torch.isfinite(grad).all()
    torch.testing.assert_close(loss, expected)
    torch.testing.assert_close(grad, torch.autograd.grad(expected, h)[0])
    torch.testing.assert_close(grad[0]*4, torch.tensor([2., -1.5, -.5, 0.]))


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_native_cuda_bf16_matches_fp32_oracle():
    torch.manual_seed(983)
    h = torch.randn(16, 128, device="cuda", dtype=torch.bfloat16, requires_grad=True)
    w = torch.randn(9217, 128, device="cuda", dtype=torch.bfloat16) * .1
    ref = h.detach().float().requires_grad_()
    logits = ref @ w.float().T
    labels = logits.argmax(1)
    labels[::2] = (labels[::2] + 129) % len(w)
    loss, raw = chunked_frozen_linear_cross_entropy(
        w, h, labels, chunk_size=4096, penalize_wrong_top1=True, return_unweighted_loss=True)
    expected, ce = dense(logits, labels)
    torch.testing.assert_close(loss, expected)
    torch.testing.assert_close(raw, ce)
    grad, = torch.autograd.grad(loss, h)
    torch.testing.assert_close(grad.float(), torch.autograd.grad(expected, ref)[0], atol=1e-5, rtol=.005)
