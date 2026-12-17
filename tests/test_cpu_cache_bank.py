from types import SimpleNamespace

import pytest
import torch

from guipilot.training.cpu_cache_bank import CacheBoundaryId, CpuCacheBank, LayerCacheSpec


def identity(tokens, *, version=0, segment=0, history=None):
    return CacheBoundaryId(segment, tokens, tokens if history is None else history, version)


def full_spec(layer=0):
    return LayerCacheSpec.full(layer, (1, 2), dtype=torch.float64)


def linear_spec(layer=1):
    return LayerCacheSpec.linear(layer, (1, 2, 4), (1, 2, 2),
                                 conv_dtype=torch.float64, recurrent_dtype=torch.float64)


def publish(bank, boundary, parent=None, *, offset=0.0):
    start = 0 if parent is None else parent.token_count
    with bank.begin(boundary, parent) as transaction:
        for layer, spec in bank.layer_specs.items():
            if spec.kind == 'full_attention':
                key = torch.arange(start*2, boundary.token_count*2, dtype=torch.float64).reshape(-1, 1, 2)+offset
                transaction.append_full(layer, key, key+1)
            else:
                transaction.capture_linear(layer, torch.full(spec.conv_shape, offset),
                                             torch.full(spec.recurrent_shape, offset+1))
        assert transaction.publish() == boundary


def grads(bank, boundary, layer, value=1.0):
    return {name: torch.full_like(tensor, value)
            for name, tensor in bank.read_layer(boundary, layer).items()}


def test_full_values_share_one_storage_and_old_views_are_unchanged_by_append():
    bank = CpuCacheBank([full_spec()], 10)
    first, second = identity(2), identity(5)
    publish(bank, first)
    old = bank.read_layer(first, 0)
    snapshot = {name: tensor.clone() for name, tensor in old.items()}
    publish(bank, second, first)
    newest = bank.read_layer(second, 0)
    for name in old:
        assert old[name].data_ptr() == newest[name].data_ptr()
        assert torch.equal(old[name], snapshot[name])
        assert not old[name].requires_grad
        assert old[name].untyped_storage().nbytes() == 10*1*2*8
    assert bank.boundary_count == 2
    assert bank.value_bytes == bank.gradient_bytes == 2*10*1*2*8
    assert bank.total_bytes == 4*10*1*2*8


def test_latest_boundary_exposes_only_atomic_publication_and_release():
    bank = CpuCacheBank([full_spec()], 6)
    assert bank.latest_boundary(0, 0) is None
    first, second = identity(2), identity(4)
    publish(bank, first)
    assert bank.latest_boundary(0, 0) == first
    transaction = bank.begin(second, first)
    transaction.append_full(0, torch.ones(2, 1, 2), torch.ones(2, 1, 2))
    assert bank.latest_boundary(0, 0) == first
    transaction.publish()
    assert bank.latest_boundary(0, 0) == second
    bank.release_window()
    assert bank.latest_boundary(0, 0) is None


def test_atomic_publish_requires_all_layers_and_rollback_hides_partial_tail():
    bank = CpuCacheBank([full_spec(), linear_spec()], 8)
    first, second = identity(2), identity(4)
    publish(bank, first, offset=2.0)
    before = {name: tensor.clone() for name, tensor in bank.read_layer(first, 0).items()}
    transaction = bank.begin(second, first)
    transaction.append_full(0, torch.full((2, 1, 2), 99.0), torch.full((2, 1, 2), 99.0))
    with pytest.raises(RuntimeError, match='all Full and Linear'):
        transaction.publish()
    with pytest.raises(ValueError, match='not published'):
        bank.read_layer(second, 0)
    transaction.rollback()
    for name, tensor in bank.read_layer(first, 0).items():
        assert torch.equal(tensor, before[name])
    publish(bank, second, first, offset=7.0)
    assert torch.equal(bank.read_layer(second, 0)['full_key'][2:], torch.tensor([[[11., 12.]], [[13., 14.]]]))


def test_context_exit_rolls_back_unpublished_new_segment():
    bank = CpuCacheBank([full_spec()], 8)
    with bank.begin(identity(2)) as transaction:
        transaction.append_full(0, torch.ones(2, 1, 2), torch.ones(2, 1, 2))
    assert bank.segment_count == 0
    assert not transaction.segment.full_layers
    with pytest.raises(RuntimeError, match='closed'):
        transaction.publish()


def test_releasing_an_active_transaction_closes_it_and_drops_owned_capacity():
    bank = CpuCacheBank([full_spec(), linear_spec()], 8)
    transaction = bank.begin(identity(2))
    transaction.capture_linear(1, torch.ones(1, 2, 4), torch.ones(1, 2, 2))
    assert bank.value_bytes > 0
    bank.release_window()
    assert not transaction.segment.full_layers
    assert not transaction._linear
    assert bank.total_bytes == 0
    with pytest.raises(RuntimeError, match='closed'):
        transaction.append_full(0, torch.ones(2, 1, 2), torch.ones(2, 1, 2))


def test_append_requires_latest_parent_range_and_valid_geometry():
    bank = CpuCacheBank([full_spec()], 5)
    first, second = identity(2), identity(3)
    publish(bank, first)
    with pytest.raises(ValueError, match='unpublished parent'):
        bank.begin(identity(3, segment=8), first)
    assert bank.segment_count == 1
    with pytest.raises(ValueError, match='max_tokens'):
        bank.begin(identity(6), first)
    transaction = bank.begin(second, first)
    with pytest.raises(ValueError, match='start/end'):
        transaction.append_full(0, torch.ones(1, 1, 2), torch.ones(1, 1, 2), start=0)
    with pytest.raises(ValueError, match='geometry'):
        transaction.append_full(0, torch.ones(2, 1, 2), torch.ones(1, 1, 2))
    transaction.append_full(0, torch.ones(1, 1, 2), torch.ones(1, 1, 2))
    with pytest.raises(ValueError, match='already appended'):
        transaction.append_full(0, torch.ones(1, 1, 2), torch.ones(1, 1, 2))
    transaction.publish()
    with pytest.raises(ValueError, match='latest'):
        bank.begin(identity(4), first)
    with pytest.raises(ValueError, match='overwritten'):
        bank.begin(second)


def test_linear_values_are_independent_boundary_snapshots_not_full_prefix_views():
    bank = CpuCacheBank([linear_spec()], 6)
    first, second = identity(1), identity(2)
    source = torch.ones(1, 2, 4)
    with bank.begin(first) as transaction:
        transaction.capture_linear(1, source, torch.ones(1, 2, 2))
        transaction.publish()
    source.fill_(99)
    publish(bank, second, first, offset=3.0)
    assert torch.equal(bank.read_layer(first, 1)['linear_conv'], torch.ones(1, 2, 4))
    assert bank.read_layer(first, 1)['linear_conv'].data_ptr() != bank.read_layer(second, 1)['linear_conv'].data_ptr()
    bank.add_layer_grads(second, 1, grads(bank, second, 1, 7.0))
    bank.release_linear_values(second)
    with pytest.raises(ValueError, match='released'):
        bank.read_layer(second, 1)
    seed = bank.take_output_seed(second, first, 1)
    assert all(torch.all(tensor == 7) for tensor in seed.values())


def test_one_full_gradient_bank_accumulates_prefix_feedback_and_consumes_only_new_range():
    bank = CpuCacheBank([full_spec()], 8)
    first, second = identity(2), identity(5)
    publish(bank, first)
    publish(bank, second, first)
    bank.add_layer_grads(first, 0, grads(bank, first, 0, 2))
    bank.add_layer_grads(second, 0, grads(bank, second, 0, 3))
    seed = bank.take_output_seed(second, first, 0)
    assert all(tensor.shape == (3, 1, 2) and torch.all(tensor == 3) for tensor in seed.values())
    # Add *indirect* feedback. The child's direct prefix 3 is already there.
    bank.add_input_feedback(first, 0, grads(bank, first, 0, 4))
    bank.consume_output_seed(second, first, 0)
    assert all(torch.all(tensor == 3) for tensor in seed.values())  # seeds do not alias the cleared bank
    parent_seed = bank.take_output_seed(first, None, 0)
    assert all(torch.all(tensor == 9) for tensor in parent_seed.values())
    bank.consume_output_seed(first, None, 0)
    assert all(torch.count_nonzero(tensor) == 0 for tensor in bank._segments[first.segment_key].full_layers[0].grads.values())


def test_reverse_order_and_exact_append_parent_are_enforced():
    bank = CpuCacheBank([full_spec()], 8)
    a, b, c = identity(1), identity(2), identity(3)
    publish(bank, a)
    publish(bank, b, a)
    publish(bank, c, b)
    with pytest.raises(RuntimeError, match='reverse append order'):
        bank.take_output_seed(b, a, 0)
    with pytest.raises(ValueError, match='recorded append parent'):
        bank.take_output_seed(c, a, 0)
    with pytest.raises(ValueError, match='recorded parent'):
        bank.take_output_seed(c, None, 0)
    with pytest.raises(RuntimeError, match='taken'):
        bank.consume_output_seed(c, b, 0)
    bank.take_output_seed(c, b, 0)
    with pytest.raises(RuntimeError, match='already taken'):
        bank.take_output_seed(c, b, 0)
    with pytest.raises(RuntimeError, match='reverse consumption'):
        bank.add_layer_grads(a, 0, grads(bank, a, 0))
    with pytest.raises(ValueError, match='active reverse boundary'):
        bank.add_input_feedback(a, 0, grads(bank, a, 0))
    with pytest.raises(RuntimeError, match='reverse consumption'):
        bank.begin(identity(4), c)


def test_invalid_gradient_geometry_is_rejected_before_any_state_mutates():
    bank = CpuCacheBank([full_spec()], 5)
    boundary = identity(2)
    publish(bank, boundary)
    with pytest.raises(ValueError, match='geometry'):
        bank.add_layer_grads(boundary, 0, {'full_key': torch.ones(2, 1, 2), 'full_value': torch.ones(1)})
    seed = bank.take_output_seed(boundary, None, 0)
    assert all(torch.count_nonzero(tensor) == 0 for tensor in seed.values())


def test_versions_segments_and_release_lifetimes_are_independent():
    bank = CpuCacheBank([full_spec()], 5)
    boundaries = [identity(2), identity(2, segment=1), identity(2, version=1)]
    for index, boundary in enumerate(boundaries):
        publish(bank, boundary, offset=index*10)
    pointers = [bank.read_layer(boundary, 0)['full_key'].data_ptr() for boundary in boundaries]
    assert len(set(pointers)) == 3
    bank.release_segment(0, 1)
    assert bank.segment_count == 2
    with pytest.raises(ValueError, match='not published'):
        bank.read_layer(boundaries[1], 0)
    bank.release_window(0)
    assert bank.segment_count == 1
    assert torch.equal(bank.read_layer(boundaries[2], 0)['full_key'][0], torch.tensor([[20., 21.]]))
    bank.release_window()
    assert bank.segment_count == 0
    assert bank.total_bytes == bank.value_bytes == bank.gradient_bytes == 0


@pytest.mark.parametrize('bad', [0, -1, True, 1.5])
def test_invalid_capacity_is_rejected(bad):
    with pytest.raises(ValueError, match='max_tokens'):
        CpuCacheBank([full_spec()], bad)


def test_none_feedback_is_legitimate_zero_and_dtype_is_explicit():
    bank = CpuCacheBank([LayerCacheSpec.full(0, (1, 2), dtype=torch.bfloat16)],
                        4, gradient_dtype=torch.float64)
    boundary = identity(2)
    publish(bank, boundary)
    bank.add_layer_grads(boundary, 0, {'full_key': None, 'full_value': torch.ones(2, 1, 2)})
    seed = bank.take_output_seed(boundary, None, 0)
    assert seed['full_key'].dtype == seed['full_value'].dtype == torch.float64
    assert torch.count_nonzero(seed['full_key']) == 0
    assert torch.all(seed['full_value'] == 1)
    assert bank.read_layer(boundary, 0)['full_key'].dtype == torch.bfloat16
    bank.consume_output_seed(boundary, None, 0)


def test_layer_specs_and_identity_reject_ambiguous_coordinates():
    with pytest.raises(ValueError, match='unique'):
        CpuCacheBank([full_spec(), full_spec()], 4)
    with pytest.raises(ValueError, match='floating point'):
        LayerCacheSpec.full(0, (1, 2), dtype=torch.int64)
    with pytest.raises(ValueError, match='integer'):
        CacheBoundaryId(0, 2.5, 0, 0)
    bank = CpuCacheBank([full_spec()], 4)
    publish(bank, identity(1))
    with pytest.raises(ValueError, match='layer_index'):
        bank.read_layer(identity(1), True)


def test_duck_identity_and_mapping_identity_are_supported():
    duck = SimpleNamespace(segment_id=2, token_count=3, history_count=1, parameter_version=4)
    expected = CacheBoundaryId(2, 3, 1, 4)
    assert CacheBoundaryId.from_identity(duck) == expected
    assert CacheBoundaryId.from_identity(vars(duck)) == expected
    with pytest.raises(TypeError, match='missing'):
        CacheBoundaryId.from_identity(object())


def test_full_bank_append_and_feedback_do_not_allocate_per_boundary_storage(monkeypatch):
    bank = CpuCacheBank([full_spec()], 8, gradient_dtype=torch.float64)
    first, second = identity(2), identity(5)
    publish(bank, first)
    pointers = [tensor.data_ptr() for tensor in bank._segments[first.segment_key].full_layers[0].values.values()]
    with monkeypatch.context() as context:
        def forbidden(*args, **kwargs):
            raise AssertionError('Full banks must only allocate once per segment')
        context.setattr(torch, 'empty', forbidden)
        publish(bank, second, first)
        bank.add_layer_grads(second, 0, grads(bank, second, 0))
    assert pointers == [tensor.data_ptr() for tensor in bank._segments[first.segment_key].full_layers[0].values.values()]


def _transition(theta, previous, x, hybrid):
    low = torch.tanh(x*theta)
    low_k, low_v = low.unsqueeze(1), torch.tanh(x+theta).unsqueeze(1)
    old_low = None if previous is None else previous[0]
    old_high = None if previous is None else previous[2 if hybrid else 1]
    prefix = low.new_zeros(()) if old_low is None else .04*old_low['full_key'].sum()+.03*old_low['full_value'].sum()
    hidden = low + prefix
    result = {}
    result[0] = {'full_key': low_k, 'full_value': low_v}
    if hybrid:
        old_u = low.new_zeros((1, 2, 4)) if previous is None else previous[1]['linear_conv']
        old_s = low.new_zeros((1, 2, 2)) if previous is None else previous[1]['linear_recurrent']
        raw = low.transpose(0, 1).unsqueeze(0)
        new_u = torch.cat((old_u, raw), dim=-1)[..., -4:]
        new_s = torch.tanh(.7*old_s + low.sum(dim=0)[:, None]*theta[None, :] + .02*old_u.sum())
        result[1] = {'linear_conv': new_u, 'linear_recurrent': new_s}
        hidden = hidden + .03*old_s.sum() + .02*old_u.sum() + .01*new_s.sum()
    high_layer = 2 if hybrid else 1
    result[high_layer] = {
        'full_key': (hidden*theta.flip(0)).unsqueeze(1),
        'full_value': torch.tanh(hidden+theta).unsqueeze(1),
    }
    for layer, old in ((0, old_low), (high_layer, old_high)):
        if old is not None:
            result[layer] = {name: torch.cat((old[name], new), dim=0) for name, new in result[layer].items()}
    return result


@pytest.mark.parametrize('hybrid', [False, True])
def test_single_full_gradient_bank_matches_full_graph_and_old_multiboundary_vjp(hybrid):
    torch.manual_seed(47)
    specs = [full_spec(0), linear_spec(1), full_spec(2)] if hybrid else [full_spec(0), full_spec(1)]
    bank = CpuCacheBank(specs, 10)
    xs = [torch.randn(count, 2, dtype=torch.float64) for count in (2, 1, 2, 1)]
    theta_value = torch.tensor([.6, -.25], dtype=torch.float64)
    reference = theta_value.clone().requires_grad_()
    states, direct, boundaries = [], [], []
    previous, total = None, 0
    for index, x in enumerate(xs):
        current = _transition(reference, previous, x, hybrid)
        total += len(x)
        boundaries.append(identity(total, history=index+1))
        states.append(current)
        direct.append({layer: {name: torch.randn_like(value) for name, value in values.items()}
                       for layer, values in current.items()})
        previous = current
    loss = sum((tensor*direct[index][layer][name]).sum()
               for index, state in enumerate(states) for layer, values in state.items() for name, tensor in values.items())
    loss.backward()
    values = [{layer: {name: value.detach() for name, value in states_at_t.items()}
               for layer, states_at_t in state.items()} for state in states]
    for index, (boundary, state) in enumerate(zip(boundaries, values)):
        parent = None if index == 0 else boundaries[index-1]
        start = 0 if parent is None else parent.token_count
        with bank.begin(boundary, parent) as transaction:
            for spec in specs:
                current = state[spec.layer_index]
                if spec.kind == 'full_attention':
                    transaction.append_full(spec.layer_index, current['full_key'][start:], current['full_value'][start:])
                else:
                    transaction.capture_linear(spec.layer_index, current['linear_conv'], current['linear_recurrent'])
            transaction.publish()
        for layer, gradient in direct[index].items():
            bank.add_layer_grads(boundary, layer, gradient)
    old_theta = theta_value.clone().requires_grad_()
    old_g = [{layer: {name: value.clone() for name, value in layer_values.items()}
              for layer, layer_values in item.items()} for item in direct]
    new_theta = theta_value.clone().requires_grad_()
    for index in reversed(range(len(boundaries))):
        def leaves(source):
            return {layer: {name: tensor.detach().clone().requires_grad_() for name, tensor in item.items()}
                    for layer, item in source.items()}
        old_parent = None if index == 0 else leaves(values[index-1])
        old_output = _transition(old_theta, old_parent, xs[index], hybrid)
        torch.autograd.backward(
            tuple(tensor for layer in old_output.values() for tensor in layer.values()),
            tuple(old_g[index][layer][name] for layer, item in old_output.items() for name in item),
        )
        if index:
            for layer, item in old_parent.items():
                for name, tensor in item.items():
                    if tensor.grad is not None:
                        old_g[index-1][layer][name].add_(tensor.grad)
        parent_id = None if index == 0 else boundaries[index-1]
        start = 0 if parent_id is None else parent_id.token_count
        new_parent = None if parent_id is None else leaves({spec.layer_index: bank.read_layer(parent_id, spec.layer_index) for spec in specs})
        new_output = _transition(new_theta, new_parent, xs[index], hybrid)
        seeds = {spec.layer_index: bank.take_output_seed(boundaries[index], parent_id, spec.layer_index) for spec in specs}
        torch.autograd.backward(
            tuple(value[start:] if bank.layer_specs[layer].kind == 'full_attention' else value
                  for layer, item in new_output.items() for value in item.values()),
            tuple(seeds[layer][name] for layer, item in new_output.items() for name in item),
        )
        if parent_id is not None:
            for layer, item in new_parent.items():
                bank.add_input_feedback(parent_id, layer, {name: tensor.grad for name, tensor in item.items()})
        for spec in specs:
            bank.consume_output_seed(boundaries[index], parent_id, spec.layer_index)
    torch.testing.assert_close(old_theta.grad, reference.grad, atol=1e-12, rtol=1e-12)
    torch.testing.assert_close(new_theta.grad, reference.grad, atol=1e-12, rtol=1e-12)
    for full in bank._segments[boundaries[0].segment_key].full_layers.values():
        assert all(torch.count_nonzero(gradient) == 0 for gradient in full.grads.values())
    assert not bank._segments[boundaries[0].segment_key].linear_grads.get(boundaries[-1], {})
