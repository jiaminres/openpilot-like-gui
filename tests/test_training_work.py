"""CPU accounting checks + opt-in numerical verification on a real SM120."""
from types import SimpleNamespace
import os

import pytest
import torch

from guipilot.training.training_work import TrainingWork, attention_flops
from tools.diagnostics.pearl_attention_probe import _online_pv, shapes


def test_user_example_contraction_dimensions_and_non_multiple_tails():
    sizes = shapes(31710, (800, 849, 900, 945))
    assert sizes["qk_dp_common"] == 256
    assert sizes["shared_pv_dq"] == [20964, 31710, 256]
    assert sizes["shared_dk_dv"] == [31710, 20964, 256]
    assert sizes["complete_shared_kv_chunks"] == (30, 990)
    assert sizes["complete_shared_query_chunks"] == (20, 484)
    assert sizes["private_pv_dq"][-1] == [5670,945,256]
    assert sizes["private_dk_dv"][-1] == [945,5670,256]
    with pytest.raises(ValueError):
        shapes(-1, (1,))


def test_online_pv_uses_one_normalizer_and_keeps_nonmining_tail():
    torch.manual_seed(7)
    q, k, v = (torch.randn(n, 16) for n in (7, 2051, 2051))
    # Make tail dominant: dropping it or individually normalizing each tile
    # must produce a large, easy-to-detect discrepancy.
    k[-1] = 20*q[0]
    products = []
    def multiply(p, values):
        products.append(tuple(p.shape))
        return p @ values
    value, blocks = _online_pv(q,k,v,multiply)
    torch.testing.assert_close(value, ((q @ k.T)/4).softmax(1) @ v, rtol=2e-5, atol=2e-6)
    assert blocks == 2 and products == [(7,1024)]*2


def test_attention_estimator_counts_both_backward_visits_but_not_the_replay_twice():
    assert attention_flops(17, 4, 256, backward=False) == 17*4*(4*256 + 5)
    assert attention_flops(17, 4, 256, backward=True) == 17*4*(14*256 + 11)
    assert attention_flops(17, 4, 256, backward=True, split_backward=True) == 17*4*(18*256+17)
    layer = SimpleNamespace(layer_type="full_attention",
        self_attn=SimpleNamespace(config=SimpleNamespace(num_attention_heads=24, num_key_value_heads=4),
                                  head_dim=256),
        mlp=SimpleNamespace(hidden_size=5120, down_proj=SimpleNamespace(in_features=17408)))
    counter = TrainingWork()
    counter.decoder(layer, 2, 3, 5, grad=False, split=True)
    # 2*(3*5+3+2+1) visible positions, NOT 2*(3*8).
    assert counter.ops["text_attention"] == 42*24*(4*256+5)


def test_whole_training_denominator_includes_replays_loss_and_adam():
    work = TrainingWork()
    projection = dict(text=3000, vision=1000)
    work.finish_step(SimpleNamespace(weight=torch.empty(100, 8)), 4, 15)
    step = work.metrics(projection)
    assert "lottery" not in step and "fraction" not in step
    assert step["parts"]["text_base"] == 6000 and step["parts"]["vision_base"] == 2000
    assert step["parts"]["output_head"] == 3 * 2 * 4 * 100 * 8
    assert step["parts"]["adam"] == 14 * 15
    assert step["total"] == sum(step["parts"].values())
    assert step["complete"] and step["total"] == step["step_total"]
    skipped = work.metrics(projection)
    assert skipped["step_total"] == 0 and skipped["total"] == step["total"]
    work.ops["history_conv"] += 1000
    step = work.metrics(dict(text=4000, vision=1000))
    assert step["step_total"] == 3000
    work.calls["vision_grid_unavailable"] = 1
    assert not work.metrics(dict(text=4000, vision=1000))["complete"]


def test_aggregate_shared_kv_across_batch_and_groups_not_private_kv():
    torch.manual_seed(3)
    # Q heads in a group write to the same KV head. A concatenation is
    # justified by that sum, not by adding unrelated QK scores.
    q, do = (torch.randn(4,6,17,32,dtype=torch.float64) for _ in range(2))
    ds, p = (torch.randn(4,6,17,29,dtype=torch.float64) for _ in range(2))
    for left, right in ((ds,q),(p,do)):
        separate = (left.transpose(-1,-2) @ right).sum((0,1))
        merged = left.reshape(-1,29).T @ right.reshape(-1,32)
        torch.testing.assert_close(merged,separate)


CUDA = pytest.mark.skipif(os.getenv("GUIPILOT_RUN_SHARED_PREFIX_CUDA") != "1" or
                          not torch.cuda.is_available() or torch.cuda.get_device_capability() != (12, 0),
                          reason="explicit SM120 tests")


@CUDA
@pytest.mark.parametrize("prefix,batch,width", [(0, 1, 193), (21, 2, 83), (129, 4, 95)])
def test_mx_uses_real_mma_causal_direct_and_connected_gradients(prefix, batch, width):
    from guipilot.training import shared_prefix_attention as sa
    from tests.test_shared_prefix_attention import _inputs
    torch.manual_seed(12)
    xs = _inputs(batch, width, prefix, 24, 4, 256, device="cuda", dtype=torch.bfloat16, strided=True)
    lengths = torch.tensor([width, 0, width-3, 1][:batch], device="cuda")
    ys = [x.detach().float().requires_grad_(True) for x in xs]
    ref = sa.reference_shared_prefix_attention(*ys,valid_suffix_lengths=lengths)
    actual = sa.shared_prefix_attention(*xs,valid_suffix_lengths=lengths,mxfp8=True)
    seed = torch.randn_like(actual)
    grads = torch.autograd.grad(actual, xs, seed)
    oracle = torch.autograd.grad(ref, ys, seed.float())
    for value, expected in zip((actual, *grads),(ref,*oracle),strict=True):
        assert torch.isfinite(value).all()
        if expected.numel():
            assert (value.float()-expected).norm()/expected.norm() < .115
            assert torch.cosine_similarity(value.float().flatten(),expected.flatten(),dim=0) > .993
    if batch > 1:
        assert actual[1].count_nonzero() == 0
        assert all(v[1].count_nonzero() == 0 for v in grads[:3])
    # Future V scales and padded K cannot perturb an already visible row.
    later = [t.detach().clone() for t in xs]
    for x in later[:3]:
        x[:, 34:] *= 256.
    result = sa.shared_prefix_attention(*later,valid_suffix_lengths=lengths,mxfp8=True)
    assert torch.equal(actual[:,:34],result[:,:34])
    if prefix:
        buffers = tuple(torch.full(x.shape,torch.nan,device=x.device,dtype=x.dtype) for x in xs[3:])
        ready = []
        direct = sa.shared_prefix_attention(*xs, valid_suffix_lengths=lengths, mxfp8=True,
            prefix_grad_buffers=buffers,prefix_grad_mode="direct",prefix_grad_ready=lambda:ready.append(True))
        direct.backward(seed)
        assert ready == [True]
        assert all(x.grad is None for x in xs[3:])
        for actual_grad, buf in zip(grads[3:],buffers,strict=True):
            torch.testing.assert_close(actual_grad,buf,rtol=0,atol=0)
    for op in (sa._forward, sa._backward_q, sa._backward_kv):
        assert any("kind::mxf8f6f4.block_scale" in kernel.asm["ptx"]
                   for kernel in op.device_caches[torch.cuda.current_device()][0].values())
