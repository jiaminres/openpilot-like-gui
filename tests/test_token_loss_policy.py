"""Strict, serializable global inverse-frequency objective metadata."""
from copy import deepcopy
import json
import os
import subprocess
import sys

import pytest

from guipilot.training.token_loss_policy import LOSS_MASK_POLICY, TokenLossPolicy


def _policy():
    return TokenLossPolicy.from_counts({1: 10_000, 2: 1, 3: 13},
        ordered_data_fingerprint="a" * 64, train_start_tokens=False)


def test_exact_inverse_frequency_without_smoothing_power_or_clipping():
    policy = _policy()
    assert policy.kind == "inverse_frequency"
    assert policy.reference == 10_014 / 3
    assert policy.weight_for_token(1) == policy.reference / 10_000
    assert policy.weight_for_token(2) == policy.reference
    assert policy.weight_for_token(2) / policy.weight_for_token(1) == 10_000
    assert sum(count * policy.weight_for_token(token) for token, count in policy.counts) == pytest.approx(10_014)
    assert policy.mask_policy == LOSS_MASK_POLICY
    with pytest.raises(ValueError, match="absent"):
        policy.weight_for_token(0)


def test_profile_round_trip_is_canonical_and_does_not_alias_mutable_metadata():
    policy = _policy()
    metadata = json.loads(json.dumps(policy.to_dict()))
    rebuilt = TokenLossPolicy.from_dict(metadata)
    assert rebuilt == policy and rebuilt.checksum == policy.checksum
    assert rebuilt.to_dict()["reference"] == {"numerator": 10_014, "denominator": 3}
    metadata["counts"][0][1] = 1
    assert policy.counts == ((1, 10_000), (2, 1), (3, 13))
    assert len(policy.checksum) == 64
    assert _policy().checksum == policy.checksum


@pytest.mark.parametrize("field,value", [
    ("kind", "smoothed"), ("version", True), ("mask_policy", "old"),
    ("train_start_tokens", 0), ("ordered_data_fingerprint", "bad"),
    ("reference", {"numerator": 10_015, "denominator": 3}),
    ("reference", {"numerator": 10_014, "denominator": True}),
    ("counts", [[1, 0], [2, 1]]), ("counts", [[True, 1]]),
    ("counts", [[1, True]]), ("counts", [[2, 1], [1, 2]]),
    ("counts", [[1, 1], [1, 2]]), ("counts", []), ("checksum", "0" * 64),
])
def test_profile_rejects_changed_invalid_or_noncanonical_metadata(field, value):
    payload = deepcopy(_policy().to_dict())
    payload[field] = value
    with pytest.raises(ValueError):
        TokenLossPolicy.from_dict(payload)


@pytest.mark.parametrize("counts", [{}, {1: 0}, {-1: 1}, {True: 1}, {1: 1.0}, {1: True}])
def test_profile_rejects_nonpositive_counts_and_bool_integer_coercion(counts):
    with pytest.raises(ValueError):
        TokenLossPolicy.from_counts(counts, ordered_data_fingerprint="a" * 64, train_start_tokens=False)


def test_metadata_rejects_unknown_fields():
    payload = _policy().to_dict()
    payload["smoothing"] = 0
    with pytest.raises(ValueError, match="fields"):
        TokenLossPolicy.from_dict(payload)


def test_policy_import_is_pure_no_torch_models_or_environment_mutation():
    code = """
import os, sys
before = dict(os.environ)
from guipilot.training.token_loss_policy import TokenLossPolicy
assert 'torch' not in sys.modules
assert not any(name.startswith('guipilot.models') for name in sys.modules)
assert dict(os.environ) == before
print('pure')
"""
    result = subprocess.run([sys.executable, "-c", code], env={**os.environ, "CUDA_VISIBLE_DEVICES": "-1"},
        capture_output=True, text=True, check=True)
    assert result.stdout.strip() == "pure"
