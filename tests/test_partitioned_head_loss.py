import pytest
import torch
from torch.nn import functional as F

from guipilot.models.trainable_embeddings import PartitionedOutputHead
from guipilot.training.partitioned_head_loss import chunked_partitioned_linear_cross_entropy as ce
from guipilot.training.qwen_lora_resident_training import masked_causal_lm_loss_from_hidden


@pytest.mark.parametrize("chunk", [1, 4, 64])
@pytest.mark.parametrize("weighted", [False, True])
@pytest.mark.parametrize("label_kind", ["mixed", "old_only", "new_only"])
def test_chunked_loss_and_both_gradients_equal_full_matrix(chunk, weighted, label_kind):
    torch.manual_seed(314)
    base, vocab, hidden_dim, count = 7, 12, 5, 6
    weight = torch.randn(vocab, hidden_dim, dtype=torch.double)
    weight[base:] = 1000  # Unused frozen GUI shadow must not enter softmax.
    rows = torch.randn(vocab-base, hidden_dim, dtype=torch.double, requires_grad=True)
    hidden = torch.randn(count, hidden_dim, dtype=torch.double, requires_grad=True)
    labels = torch.tensor({"mixed": [0, 8, 8, 6, 11, 2], "old_only": [0, 1, 1, 2, 3, 6],
                           "new_only": [7, 8, 8, 9, 10, 11]}[label_kind])
    weights = torch.tensor([.1, 8., 2., .5, 1., 3.], dtype=torch.double) if weighted else None
    loss, raw = ce(weight, rows, hidden, labels, base_vocab_size=base, chunk_size=chunk,
                   token_weights=weights, return_unweighted_loss=True)
    grads = torch.autograd.grad(loss*1.7, (rows, hidden))
    ref_rows = rows.detach().clone().requires_grad_()
    ref_hidden = hidden.detach().clone().requires_grad_()
    full = F.linear(ref_hidden, torch.cat((weight[:base], ref_rows)))
    per_row = F.cross_entropy(full, labels, reduction="none")
    expected = per_row.mean() if weights is None else (per_row*weights).sum()/weights.sum()
    ref_grads = torch.autograd.grad(expected*1.7, (ref_rows, ref_hidden))
    torch.testing.assert_close(loss, expected, rtol=1e-12, atol=1e-12)
    torch.testing.assert_close(raw, per_row.mean(), rtol=1e-12, atol=1e-12)
    assert not raw.requires_grad and weight.grad is None
    for actual, reference in zip(grads, ref_grads, strict=True):
        torch.testing.assert_close(actual, reference, rtol=1e-12, atol=1e-12)
    assert grads[0].abs().sum() > 0  # Old-word targets must still train GUI competition.


def test_causal_shift_ignore_weights_and_optimizer_update_only_new_rows():
    torch.manual_seed(12)
    head = PartitionedOutputHead(torch.nn.Linear(5, 12, bias=False).double().weight, base_vocab_size=7)
    h = torch.randn(2, 5, 5, dtype=torch.double, requires_grad=True)
    labels = torch.tensor([[-100, 0, 8, -100, 11], [-100, 2, -100, 9, 7]])
    weights = torch.tensor([[0., .2, 3., 0., 2.], [0., 1., 0., .5, 4.]], dtype=torch.double)
    old = head.weight.detach().clone()
    gui = head.trainable_rows.detach().clone()
    opt = torch.optim.AdamW([head.trainable_rows], lr=.01)
    loss, raw = masked_causal_lm_loss_from_hidden(h, head, labels, token_weights=weights,
        return_unweighted_loss=True, prevalidated_supervised_token_count=6)
    logits = head(h[:, :-1])
    mask = labels[:, 1:] != -100
    losses = F.cross_entropy(logits[mask], labels[:, 1:][mask], reduction="none")
    target_weights = weights[:, 1:][mask]
    torch.testing.assert_close(loss, (target_weights*losses).sum()/target_weights.sum())
    torch.testing.assert_close(raw, losses.mean())
    loss.backward()
    assert head.weight.grad is None and head.trainable_rows.grad.abs().sum() > 0
    opt.step()
    assert torch.equal(head.weight, old) and not torch.equal(head.trainable_rows, gui)
    assert set(opt.state) == {head.trainable_rows}


@pytest.mark.parametrize("problem", ["weight_grad", "bad_shape", "bad_boundary", "bad_label", "bad_weights", "bad_chunk"])
def test_invalid_inputs_are_rejected(problem):
    w = torch.randn(12, 5)
    rows = torch.randn(5, 5, requires_grad=True)
    h = torch.randn(3, 5, requires_grad=True)
    y = torch.tensor([0, 8, 11])
    kwargs = dict(base_vocab_size=7)
    if problem == "weight_grad":
        w.requires_grad_()
    elif problem == "bad_shape":
        rows = rows[:3]
    elif problem == "bad_boundary":
        kwargs["base_vocab_size"] = 12
    elif problem == "bad_label":
        y[0] = 12
    elif problem == "bad_weights":
        kwargs["token_weights"] = torch.tensor([1., 0., float("nan")])
    elif problem == "bad_chunk":
        kwargs["chunk_size"] = 0
    with pytest.raises(ValueError):
        ce(w, rows, h, y, **kwargs)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA not available")
def test_real_cuda_small_partition_loss_matches_dense_bfloat16():
    torch.manual_seed(4)
    w = torch.randn(29, 16, device="cuda", dtype=torch.bfloat16)
    rows = torch.randn(10, 16, device="cuda", dtype=torch.bfloat16, requires_grad=True)
    h = torch.randn(7, 16, device="cuda", dtype=torch.bfloat16, requires_grad=True)
    y = torch.tensor([0, 2, 18, 19, 19, 22, 28], device="cuda")
    loss = ce(w, rows, h, y, base_vocab_size=19, chunk_size=8)
    actual = torch.autograd.grad(loss, (rows, h))
    r = rows.detach().float().requires_grad_()
    x = h.detach().float().requires_grad_()
    expected = F.cross_entropy(F.linear(x, torch.cat((w[:19].float(), r))), y)
    reference = torch.autograd.grad(expected, (r, x))
    torch.testing.assert_close(loss, expected, rtol=1e-5, atol=1e-5)
    for a, b in zip(actual, reference, strict=True):
        torch.testing.assert_close(a.float(), b.to(torch.bfloat16).float(), rtol=.01, atol=.001)
