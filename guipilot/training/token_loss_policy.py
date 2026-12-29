"""Pure CPU metadata for strict global inverse-frequency target weighting."""
from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field
import hashlib
import json
import math
from types import MappingProxyType
from typing import Any
from guipilot.supervision_scope import (
    MOUSE_COORDINATES_ONLY, normalize_supervision_scope, resolve_supervision_scope, train_start_tokens_for_scope,
)

LOSS_MASK_POLICY = "program_provided_positions_v2"
NATIVE_LOSS_FORMULA = "cross_entropy_v1"
THINK_LOSS_FORMULA = "ce_think_open_pos4_neg1_dual_v1"


def native_loss_formula(window_ms, scope):
    return (THINK_LOSS_FORMULA if window_ms and scope != MOUSE_COORDINATES_ONLY
            else NATIVE_LOSS_FORMULA)


# Only for interpreting historical charts. New runs never add a Top-1 penalty.
LEGACY_TOP1_LOSS_FORMULA = "ce_wrong_top1_unlikelihood_v1"
LOSS_WEIGHTINGS = ("uniform", "inverse_frequency")
TOKEN_LOSS_POLICY_FORMAT = "guipilot.token_loss_policy"
COORDINATE_MASK_POLICY = "mouse_coordinate_positions_v1"


def loss_mask_policy_for_scope(scope: str) -> str:
    return COORDINATE_MASK_POLICY if normalize_supervision_scope(scope) == MOUSE_COORDINATES_ONLY else LOSS_MASK_POLICY


def _integer(value: Any, name: str, minimum: int = 0) -> int:
    if type(value) is not int or value < minimum:
        raise ValueError(f"{name} must be an integer >= {minimum}")
    return value


@dataclass(frozen=True, slots=True)
class TokenLossPolicy:
    counts: tuple[tuple[int, int], ...]
    ordered_data_fingerprint: str
    train_start_tokens: bool
    mask_policy: str = LOSS_MASK_POLICY
    supervision_scope: str | None = None
    _by_id: Mapping[int, int] = field(init=False, repr=False, compare=False)
    _checksum: str = field(init=False, repr=False)
    _total: int = field(init=False, repr=False)
    _reference: float = field(init=False, repr=False)

    def __post_init__(self) -> None:
        scope = resolve_supervision_scope(self.supervision_scope, train_start_tokens=self.train_start_tokens)
        object.__setattr__(self, "supervision_scope", scope)
        if (self.mask_policy != loss_mask_policy_for_scope(scope)
                or type(self.train_start_tokens) is not bool
                or self.train_start_tokens != train_start_tokens_for_scope(scope)):
            raise ValueError("token loss policy has an unsupported mask policy")
        fingerprint = self.ordered_data_fingerprint
        if (not isinstance(fingerprint, str) or len(fingerprint) != 64
                or any(char not in "0123456789abcdef" for char in fingerprint)):
            raise ValueError("ordered_data_fingerprint must be a SHA256 hex digest")
        if not isinstance(self.counts, tuple) or not self.counts:
            raise ValueError("inverse-frequency policy requires positive active-label counts")
        previous = -1
        for item in self.counts:
            if not isinstance(item, tuple) or len(item) != 2:
                raise ValueError("counts must contain sorted (token_id, positive_count) pairs")
            token, count = item
            _integer(token, "token_id")
            _integer(count, "count", 1)
            if token <= previous:
                raise ValueError("token counts must be unique and strictly sorted")
            previous = token
        object.__setattr__(self, "_by_id", MappingProxyType(dict(self.counts)))
        object.__setattr__(self, "_total", sum(count for _, count in self.counts))
        object.__setattr__(self, "_reference", self._total / len(self.counts))
        if not math.isfinite(self.reference) or self.reference <= 0:
            raise ValueError("reference must be finite and positive")
        raw = json.dumps(self._payload(), sort_keys=True, separators=(",", ":"), allow_nan=False).encode()
        object.__setattr__(self, "_checksum", hashlib.sha256(raw).hexdigest())

    @property
    def kind(self) -> str:
        return "inverse_frequency"

    @property
    def supervised_token_count(self) -> int:
        return self._total

    @property
    def distinct_token_count(self) -> int:
        return len(self.counts)

    @property
    def reference(self) -> float:
        return self._reference

    @property
    def checksum(self) -> str:
        return self._checksum

    def weight_for_token(self, token_id: int) -> float:
        _integer(token_id, "token_id")
        count = self._by_id.get(token_id)
        if count is None:
            raise ValueError(f"active loss label is absent from the frozen training policy: {token_id}")
        # Deliberately no smoothing, exponent, clipping or semantic grouping.
        return self.reference / count

    def _payload(self) -> dict[str, Any]:
        payload = dict(format=TOKEN_LOSS_POLICY_FORMAT, version=1, kind=self.kind,
            mask_policy=self.mask_policy, train_start_tokens=self.train_start_tokens,
            ordered_data_fingerprint=self.ordered_data_fingerprint,
            reference=dict(numerator=self.supervised_token_count, denominator=self.distinct_token_count),
            counts=[list(item) for item in self.counts])
        if self.supervision_scope == MOUSE_COORDINATES_ONLY:
            payload.update(version=2, supervision_scope=self.supervision_scope)
        return payload

    def to_dict(self) -> dict[str, Any]:
        return {**self._payload(), "checksum": self.checksum}

    @classmethod
    def from_counts(cls, counts: Mapping[int, int], *, ordered_data_fingerprint: str,
                    train_start_tokens: bool, supervision_scope: str | None = None) -> TokenLossPolicy:
        if not isinstance(counts, Mapping):
            raise ValueError("counts must be a mapping")
        for token, count in counts.items():
            _integer(token, "token_id")
            _integer(count, "count", 1)
        scope = resolve_supervision_scope(supervision_scope, train_start_tokens=train_start_tokens)
        return cls(tuple(sorted(counts.items())), ordered_data_fingerprint, train_start_tokens_for_scope(scope),
            loss_mask_policy_for_scope(scope), scope)

    @classmethod
    def from_dict(cls, value: Any) -> TokenLossPolicy:
        fields = {"format", "version", "kind", "mask_policy", "train_start_tokens",
                  "ordered_data_fingerprint", "reference", "counts", "checksum"}
        if not isinstance(value, Mapping):
            raise ValueError("token loss policy metadata fields are invalid")
        version = value.get("version")
        if version == 2:
            fields.add("supervision_scope")
        if set(value) != fields:
            raise ValueError("token loss policy metadata fields are invalid")
        if (value["format"] != TOKEN_LOSS_POLICY_FORMAT or type(value["version"]) is not int
                or value["version"] not in (1, 2) or value["kind"] != "inverse_frequency"):
            raise ValueError("unsupported token loss policy format/kind/version")
        if not isinstance(value["counts"], list):
            raise ValueError("token loss policy counts must be a list")
        counts = []
        for item in value["counts"]:
            if not isinstance(item, list) or len(item) != 2:
                raise ValueError("token loss policy count pair is invalid")
            counts.append(tuple(item))
        if version == 2 and value["supervision_scope"] != MOUSE_COORDINATES_ONLY:
            raise ValueError("version2 token loss policy requires mouse coordinate supervision")
        policy = cls(tuple(counts), value["ordered_data_fingerprint"], value["train_start_tokens"], value["mask_policy"],
            value.get("supervision_scope"))
        reference = value["reference"]
        if (not isinstance(reference, Mapping) or set(reference) != {"numerator", "denominator"}
                or _integer(reference["numerator"], "reference numerator", 1) != policy.supervised_token_count
                or _integer(reference["denominator"], "reference denominator", 1) != policy.distinct_token_count):
            raise ValueError("reference must be the exact active count N/K")
        if value["checksum"] != policy.checksum:
            raise ValueError("token loss policy checksum mismatch")
        return policy
