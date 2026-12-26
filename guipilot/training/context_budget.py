"""Separate the user's historical-prefix budget from the model's total limit.

These checks only read token counts/configuration, never pixels or weights.
They deliberately do not change model/recipe identity in old checkpoints.
"""
from __future__ import annotations

from collections.abc import Iterable, Mapping
import json
from pathlib import Path
from typing import Any


def declared_model_position_limit(config: Any) -> int | None:
    """Read the text model's declared total context, not the history budget."""
    if config is None:
        return None
    text = config.get("text_config", config) if isinstance(config, Mapping) else getattr(config, "text_config", config)
    value = text.get("max_position_embeddings") if isinstance(text, Mapping) else getattr(text, "max_position_embeddings", None)
    if value is None:
        return None
    if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
        raise ValueError("text_config.max_position_embeddings must be a positive integer")
    return value


def validate_planned_model_context(
    *, model_path: str | Path, samples: Iterable[Any],
) -> dict[str, int | None]:
    """Fail before model allocation when any full row exceeds declared support.

    Each sample's private suffix already includes the current observation and
    supervised target. Do not add suffixes across different batch rows, and do
    not expand the persistent history chain just to measure its length.
    """
    with (Path(model_path) / "config.json").open(encoding="utf-8") as stream:
        limit = declared_model_position_limit(json.load(stream))
    maximum = 0
    for index, sample in enumerate(samples):
        history = sample.continuous_prefix_token_count
        reserve = getattr(sample, "summary_reserve", 0)
        suffix = sample.continuous_suffix_token_count
        if any(isinstance(value, bool) or not isinstance(value, int) or value < 0
               for value in (history, reserve, suffix)):
            raise ValueError("planned history and suffix lengths must be nonnegative integers")
        history += reserve
        total = history + suffix
        maximum = max(maximum, total)
        if limit is not None and total > limit:
            raise ValueError(
                "planned full sample exceeds the model's declared total context: "
                f"sample={index} history={history} suffix={suffix} total={total} "
                f"model_max_position_embeddings={limit}; lower the history budget "
                "or current observation size; suffixes of separate rows are not summed"
            )
    return {"model_max_position_embeddings": limit, "planned_logical_input_tokens_max": maximum}
