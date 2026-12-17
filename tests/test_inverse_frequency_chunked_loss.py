"""Exact weighted LoRA-head CE; no trained checkpoint or dataset is loaded."""
import copy
from types import SimpleNamespace

import pytest
import torch
import torch.nn.functional as F

from guipilot.data.text_pair import GuiTextPairBatch
from guipilot.training import qwen_lora_resident_training as core
from guipilot.training.schedule import TrainingScheduleConfig
from guipilot.training.qwen_lora_resident_training import (
    chunked_lora_linear_cross_entropy,
    masked_causal_lm_loss_from_hidden,
)


class TinyLoRAHead(torch.nn.Module):
    def __init__(self, *, device="cpu", dtype=torch.float64):
        super().__init__()
        self.weight = torch.nn.Parameter(torch.randn(13, 7, device=device, dtype=dtype), requires_grad=False)
        self.a = torch.nn.Parameter(torch.randn(3, 7, device=device, dtype=dtype) / 5)
        self.b = torch.nn.Parameter(torch.randn(13, 3, device=device, dtype=dtype) / 5)
        self.bias = None
        self.scaling = 0.7

    def lora_loss_components(self):
        return self.weight, self.a, self.b, self.scaling

    def forward(self, hidden):
        return F.linear(hidden, self.weight) + self.scaling * F.linear(F.linear(hidden, self.a), self.b)


def reference_loss(head, hidden, labels, weights):
    dtype = torch.float64 if hidden.dtype == torch.float64 else torch.float32
    h = hidden.to(dtype)
    logits = F.linear(h, head.weight.to(dtype)) + head.scaling * F.linear(
        F.linear(h, head.a.to(dtype)), head.b.to(dtype))
    rows = F.cross_entropy(logits, labels, reduction="none")
    raw = rows.mean()
    loss = raw if weights is None else (rows * weights.to(dtype)).sum() / weights.double().sum().item()
    return loss, raw


@pytest.mark.parametrize("chunk", [1, 3, 13, 29])
@pytest.mark.parametrize("weighted", [False, True])
def test_chunked_forward_hidden_and_all_lora_gradients_match_reference(chunk, weighted):
    torch.manual_seed(93)
    head = TinyLoRAHead()
    baseline = copy.deepcopy(head)
    hidden = torch.randn(4, 7, dtype=torch.float64, requires_grad=True)
    other = hidden.detach().clone().requires_grad_()
    labels = torch.tensor([0, 3, 7, 12])
    weights = torch.tensor([0.01, 15.04, 0.25, 3.0], dtype=torch.float64) if weighted else None
    expected, expected_raw = reference_loss(baseline, other, labels, weights)
    loss, raw = chunked_lora_linear_cross_entropy(
        head.weight, head.a, head.b, hidden, labels, scaling=head.scaling, chunk_size=chunk,
        token_weights=weights, return_unweighted_loss=True)
    assert not raw.requires_grad
    torch.testing.assert_close(loss, expected)
    torch.testing.assert_close(raw, expected_raw)
    (loss * 0.37).backward()
    (expected * 0.37).backward()
    for actual, target in ((hidden.grad, other.grad), (head.a.grad, baseline.a.grad), (head.b.grad, baseline.b.grad)):
        torch.testing.assert_close(actual, target)
    assert head.weight.grad is None


def test_reference_frequency_common_factor_cancels_in_value_and_gradients():
    torch.manual_seed(94)
    head = TinyLoRAHead()
    hidden = torch.randn(3, 7, dtype=torch.float64, requires_grad=True)
    labels = torch.tensor([0, 4, 12])
    weights = torch.tensor([1 / 1504, 1 / 10, 1.0], dtype=torch.float64)
    outputs = []
    for factor in (1.0, 71.25):
        loss = chunked_lora_linear_cross_entropy(head.weight, head.a, head.b, hidden, labels,
            scaling=head.scaling, chunk_size=3, token_weights=weights * factor)
        outputs.append((loss.detach(), torch.autograd.grad(loss, (hidden, head.a, head.b))))
    torch.testing.assert_close(outputs[0][0], outputs[1][0])
    for first, second in zip(outputs[0][1], outputs[1][1]):
        torch.testing.assert_close(first, second)


def test_masked_weight_positions_follow_the_same_single_causal_shift():
    torch.manual_seed(95)
    head = TinyLoRAHead()
    baseline = copy.deepcopy(head)
    hidden = torch.randn(2, 5, 7, dtype=torch.float64, requires_grad=True)
    other = hidden.detach().clone().requires_grad_()
    labels = torch.tensor([[-100, -100, 3, 7, 12], [-100, 4, -100, 1, 0]])
    weights = torch.tensor([[0, 0, .1, 10, 1], [0, 2, 0, .3, 4]], dtype=torch.float64)
    valid = labels[:, 1:] != -100
    expected, expected_raw = reference_loss(baseline, other[:, :-1][valid], labels[:, 1:][valid], weights[:, 1:][valid])
    loss, raw = masked_causal_lm_loss_from_hidden(hidden, head, labels,
        token_weights=weights, return_unweighted_loss=True)
    torch.testing.assert_close(loss, expected)
    torch.testing.assert_close(raw, expected_raw)
    loss.backward()
    expected.backward()
    torch.testing.assert_close(hidden.grad, other.grad)
    torch.testing.assert_close(head.a.grad, baseline.a.grad)
    torch.testing.assert_close(head.b.grad, baseline.b.grad)


@pytest.mark.parametrize("bad", [0.0, -1.0, float("inf"), float("nan")])
def test_nonpositive_or_nonfinite_supervised_weights_are_not_silently_accepted(bad):
    head = TinyLoRAHead()
    with pytest.raises(ValueError, match="finite positive"):
        chunked_lora_linear_cross_entropy(head.weight, head.a, head.b, torch.randn(2, 7, dtype=torch.float64),
            torch.tensor([0, 1]), scaling=.7, token_weights=torch.tensor([1.0, bad]))


def test_weighted_head_passes_double_precision_gradcheck():
    torch.manual_seed(96)
    head = TinyLoRAHead()
    hidden = torch.randn(2, 7, dtype=torch.float64, requires_grad=True)
    labels = torch.tensor([0, 12])
    weights = torch.tensor([.1, 7.0], dtype=torch.float64)
    def run(h, a, b):
        return chunked_lora_linear_cross_entropy(head.weight, a, b, h, labels,
            scaling=.7, chunk_size=4, token_weights=weights)
    assert torch.autograd.gradcheck(run, (hidden, head.a, head.b))


def test_three_train_steps_use_weight_mass_once_not_token_count_or_G(monkeypatch):
    torch.manual_seed(98)
    head = TinyLoRAHead()
    embed = torch.nn.Embedding(32, 7, dtype=torch.float64)
    ref_head, ref_embed = copy.deepcopy(head), copy.deepcopy(embed)
    parameters = [embed.weight, head.a, head.b]
    captured = []

    class Optimizer:
        param_groups = [{"params": parameters}]
        state_tensor_count = state_numel = 0
        last_update = SimpleNamespace(updated_params=sum(p.numel() for p in parameters))
        def zero_grad(self, *, set_to_none):
            for parameter in parameters:
                parameter.grad = None
        def step(self, **_kwargs):
            captured.append([p.grad.detach().clone() for p in parameters])

    model = SimpleNamespace(qwen=SimpleNamespace(
        lm_head=head, get_input_embeddings=lambda: embed,
        model=SimpleNamespace(language_model=SimpleNamespace(norm=torch.nn.Identity()))))
    monkeypatch.setattr(core, "prepare_qwen_training_inputs",
        lambda _model, _batch, **kw: (embed(kw["input_ids"]), None))
    monkeypatch.setattr(core, "split_qwen_text_and_rope_position_ids",
        lambda **kw: (torch.arange(kw["seq_len"])[None], torch.arange(kw["seq_len"])[None]))
    monkeypatch.setattr(core, "qwen_rotary_position_embeddings", lambda *_args: None)
    monkeypatch.setattr(core, "qwen_final_norm", lambda _text, hidden: hidden)
    context = SimpleNamespace(run_backbone=lambda hidden, **_kw: hidden)
    manager = SimpleNamespace(reset_execution_state=lambda: None)
    schedule = TrainingScheduleConfig(num_layers=1, max_resident_layers=1,
                                      gradient_accumulation_steps=3, layer_types=("full_attention",))
    labels_list = [[-100, 0, -100, 12], [-100, 1, 2, -100], [-100, 3, 7, 8]]
    weight_list = [[0, .02, 0, .03], [0, .5, .75, 0], [0, 1, 2, 3]]
    batches = [GuiTextPairBatch(
        input_ids=torch.tensor([[i+1, i+2, i+3, i+4]]), labels=torch.tensor([labels]),
        attention_mask=torch.ones((1,4), dtype=torch.long), context_lengths=(1,),
        target_lengths=(3,), target_chunk_starts=(0,), loss_weights=torch.tensor([weights], dtype=torch.float64))
        for i, (labels, weights) in enumerate(zip(labels_list, weight_list))]
    total_mass = sum(float(b.loss_weights.double().sum()) for b in batches)
    total_tokens = sum(int((b.labels != -100).sum()) for b in batches)
    ref_sum = torch.zeros((), dtype=torch.float64)
    optimizer = Optimizer()
    for index, batch in enumerate(batches):
        valid = batch.labels[:, 1:] != -100
        ref_loss, _raw = reference_loss(ref_head, ref_embed(batch.input_ids)[:, :-1][valid],
                                       batch.labels[:, 1:][valid], batch.loss_weights[:, 1:][valid])
        mass = float(batch.loss_weights.double().sum())
        ref_sum = ref_sum + ref_loss * mass / total_mass
        result = core.qwen_train_step_once(
            model=model, manager=manager, schedule=schedule, checkpoint_recompute_layers=1,
            device=torch.device("cpu"), batch=batch, resident_optimizer=optimizer,
            all_layer_types=("full_attention",), profiler=core._TrainStepProfiler(enabled=False, device=torch.device("cpu")),
            streaming_context=context, reset_resident_gradients=index == 0, apply_resident_optimizer=index == 2,
            gradient_accumulation_scale=3, gradient_accumulation_supervised_tokens=total_tokens,
            gradient_accumulation_weight_mass=total_mass)
        assert result.supervised_weight_mass == pytest.approx(mass)
        assert result.gradient_accumulation_weight_mass == pytest.approx(total_mass)
        assert result.unweighted_loss is not None
    ref_sum.backward()
    assert len(captured) == 1
    for actual, reference in zip(captured[0], (ref_embed.weight.grad, ref_head.a.grad, ref_head.b.grad)):
        torch.testing.assert_close(actual, reference)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="actual CUDA weighted-head comparison")
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_cuda_weighted_chunked_loss_matches_reference_without_full_production_logits(dtype):
    torch.manual_seed(97)
    head = TinyLoRAHead(device="cuda", dtype=dtype)
    baseline = copy.deepcopy(head)
    hidden = torch.randn(5, 7, device="cuda", dtype=dtype, requires_grad=True)
    other = hidden.detach().clone().requires_grad_()
    labels = torch.tensor([0, 3, 7, 12, 3], device="cuda")
    weights = torch.tensor([.01, 15.04, .25, 3, 15.04], device="cuda")
    loss, raw = chunked_lora_linear_cross_entropy(head.weight, head.a, head.b, hidden, labels,
        scaling=.7, chunk_size=4, token_weights=weights, return_unweighted_loss=True)
    expected, expected_raw = reference_loss(baseline, other, labels, weights)
    loss.backward()
    expected.backward()
    tolerance = {"rtol": .03, "atol": .03} if dtype == torch.bfloat16 else {"rtol": 1e-4, "atol": 1e-5}
    torch.testing.assert_close(loss, expected, **tolerance)
    torch.testing.assert_close(raw, expected_raw, **tolerance)
    for actual, target in ((hidden.grad, other.grad), (head.a.grad, baseline.a.grad), (head.b.grad, baseline.b.grad)):
        torch.testing.assert_close(actual, target, **tolerance)
