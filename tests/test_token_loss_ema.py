from copy import deepcopy
import math

import pytest

from guipilot.recorder.training_ui import TokenLossEma, training_token_weighted_loss_trend


def row(step, loss, count, **metrics):
    return step, loss, {"supervised_token_count": count, **metrics}


def test_half_life_and_startup_normalization_have_an_independent_closed_form():
    rows = [row(1, 1., 2048), row(2, 3., 2048)]
    result = training_token_weighted_loss_trend(rows)
    assert result[0] == (1, 1., 2048)
    assert result[-1][1] == pytest.approx(7/3)
    assert result[-1][2] == 4096  # cumulative valid tokens, NOT an EMA window size


def test_constant_density_block_splitting_does_not_change_the_endpoint():
    merged = [row(1, 1., 2048), row(2, 3., 2048)]
    split = [row(1, 1., 2048), row(2, 3., 1024), row(3, 3., 1024)]
    assert training_token_weighted_loss_trend(merged)[-1][1:] == pytest.approx(
        training_token_weighted_loss_trend(split)[-1][1:])


def test_per_token_reference_is_equal_weight_even_when_training_uses_inverse_frequency():
    rows = [row(i+1, loss, 1, loss_weighting="inverse_frequency", supervised_weight_mass=weight,
                weighted_loss_sum=loss*weight, unweighted_loss=loss)
            for i, (loss, weight) in enumerate([(9., 1.), (2., 5.), (7., 3.)])]
    d = 2**(-1/10)
    expected = (9*d*d + 2*d + 7)/(d*d + d + 1)
    actual = training_token_weighted_loss_trend(rows, half_life_tokens=10)
    assert actual[-1][1] == pytest.approx(expected)
    assert actual[-1][1] != pytest.approx(sum([9., 2., 7.])/3)


def test_unweighted_ce_sum_is_authoritative_and_training_weights_have_no_effect():
    base = [row(1, 1., 2048, loss_weighting="inverse_frequency", supervised_weight_mass=9*2048.,
                weighted_loss_sum=9*2048., loss_token_sum=2048., unweighted_loss=9999.),
            row(2, 3., 2048, loss_weighting="inverse_frequency", supervised_weight_mass=2048.,
                weighted_loss_sum=3*2048., loss_token_sum=3*2048., unweighted_loss=9999.)]
    result = training_token_weighted_loss_trend(base)
    assert result[-1][1] == pytest.approx(7/3)
    scaled = deepcopy(base)
    for _, _, metrics in scaled:
        metrics["supervised_weight_mass"] *= 1.e10
        metrics["weighted_loss_sum"] *= 1.e10
    assert training_token_weighted_loss_trend(scaled) == result


def test_weighted_training_without_unweighted_diagnostics_is_not_relabelled_as_ce():
    assert training_token_weighted_loss_trend([row(1, 123., 10, loss_weighting="inverse_frequency",
        supervised_weight_mass=100., weighted_loss_sum=12300.)]) == ()
    assert training_token_weighted_loss_trend([row(1, 123., 10, loss_weighting="inverse_frequency",
        unweighted_loss=2.)]) == ((1, 2., 10),)


def test_a_large_batch_spike_is_not_the_entire_displayed_trend():
    rows = [row(i, 1., 256) for i in range(1, 51)]
    rows += [row(51, 100., 256), row(52, 1., 256)]
    trend = training_token_weighted_loss_trend(rows)
    assert 1 < trend[-2][1] < 20
    assert 1 < trend[-1][1] < trend[-2][1]
    assert trend[-1][2] == 52*256


def test_old_contributions_decay_instead_of_hard_disappearing():
    rows = [row(1, 9., 10)] + [row(i, 1., 10) for i in range(2, 12)]
    result = training_token_weighted_loss_trend(rows, half_life_tokens=10)
    assert 1 < result[-1][1] < result[-2][1]


@pytest.mark.parametrize("change", [
    {"training_run_id": "second"}, {"training_mode": "history_only"},
    {"loss_objective_checksum": "different"}, {"loss_mask_policy": "different"},
    {"phase_id": "different"}, {"train_start_tokens": True},
])
def test_incompatible_runs_or_objectives_reset_without_blending(change):
    metrics = dict(training_run_id="first", training_mode="action_only", loss_weighting="uniform",
                   loss_objective_checksum="original", loss_mask_policy="original", phase_id="original",
                   train_start_tokens=False)
    result = training_token_weighted_loss_trend([row(1, 9., 10, **metrics), row(2, 1., 5, **{**metrics, **change})])
    assert result[-1] == (2, 1., 5)


def test_invalid_telemetry_and_skipped_loss_do_not_poison_the_state():
    ema = TokenLossEma()
    assert ema.update(*row(1, 2., 10)) == (1, 2., 10)
    assert ema.update(*row(2, math.nan, 10)) is None
    assert ema.update(*row(3, 1000., 10, loss_skipped=True)) is None
    assert ema.update(*row(4, 2., 10)) == (4, 2., 20)


def test_ema_is_causal_and_does_not_mutate_the_raw_loss_records():
    rows = [row(1, 2., 10), row(2, 7., 100), row(3, 100., 1000)]
    original = deepcopy(rows)
    assert training_token_weighted_loss_trend(rows[:2]) == training_token_weighted_loss_trend(rows)[:2]
    assert rows == original


def test_very_long_token_interval_safely_forgets_old_values():
    result = training_token_weighted_loss_trend([row(1, 100., 1), row(2, 2.5, 1_000_000)])
    assert result[-1] == (2, 2.5, 1_000_001)


@pytest.mark.parametrize("invalid", [None, True, 0, -1, 1.5, math.nan, math.inf])
def test_half_life_must_be_a_positive_integer(invalid):
    with pytest.raises(ValueError, match="half life"):
        TokenLossEma(half_life_tokens=invalid)
