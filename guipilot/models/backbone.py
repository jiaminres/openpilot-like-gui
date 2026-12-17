"""Configuration-driven Qwen architecture contracts and capability registry.

Marketing names are deliberately not used for architecture dispatch. For
example, Qwen3.8-27B identifies itself as qwen3_5 (dense hybrid attention).
"""
from __future__ import annotations

from dataclasses import dataclass
import json
from pathlib import Path
from typing import Any


@dataclass(frozen=True, slots=True)
class BackboneAdapter:
    adapter_id: str
    model_type: str
    feed_forward_kind: str
    version: int = 1

    def validate(self, payload: dict[str, Any]) -> None:
        text, vision = payload.get("text_config"), payload.get("vision_config")
        if not isinstance(text, dict) or not isinstance(vision, dict):
            raise ValueError("A multimodal backbone requires text_config and vision_config")
        required = ("hidden_size", "num_hidden_layers", "vocab_size", "num_attention_heads",
                    "num_key_value_heads")
        for name in required:
            value = text.get(name)
            # A zero-layer text container is useful to test the wrapper on CPU.
            # TrainingScheduleConfig separately rejects it for a runnable model.
            minimum = 0 if name == "num_hidden_layers" else 1
            if isinstance(value, bool) or not isinstance(value, int) or value < minimum:
                raise ValueError(f"text_config.{name} must be a positive integer")
        width = vision.get("out_hidden_size")
        if width != text["hidden_size"]:
            raise ValueError("Native vision output must equal text hidden_size")
        if self.feed_forward_kind == "dense":
            if not isinstance(text.get("intermediate_size"), int) or text["intermediate_size"] <= 0:
                raise ValueError("Dense backbone requires intermediate_size")
        else:
            for name in ("num_experts", "num_experts_per_tok", "moe_intermediate_size"):
                if not isinstance(text.get(name), int) or text[name] <= 0:
                    raise ValueError(f"MoE backbone requires {name}")
            if text["num_experts_per_tok"] > text["num_experts"]:
                raise ValueError("Active experts cannot exceed available experts")


BACKBONE_ADAPTERS = {
    "qwen3_5_moe": BackboneAdapter("qwen-hybrid-moe-v1", "qwen3_5_moe", "moe"),
    "qwen3_5": BackboneAdapter("qwen-hybrid-dense-v1", "qwen3_5", "dense"),
}

SUPPORTED_MODEL_PROFILES = (
    {"model_id": "Qwen/Qwen3.6-35B-A3B", "model_type": "qwen3_5_moe",
     "adapter_id": "qwen-hybrid-moe-v1", "hardware_validation": "gpu-verification-required"},
    {"model_id": "Qwen/Qwen3.8-27B", "model_type": "qwen3_5",
     "adapter_id": "qwen-hybrid-dense-v1", "hardware_validation": "gpu-verification-required"},
)


@dataclass(frozen=True, slots=True)
class ModelSpec:
    adapter: BackboneAdapter
    hidden_size: int
    num_layers: int
    layer_types: tuple[str, ...]
    vocab_size: int
    vision_output_size: int
    num_attention_heads: int
    num_key_value_heads: int
    head_dim: int
    linear_num_key_heads: int
    linear_num_value_heads: int
    linear_key_head_dim: int
    linear_value_head_dim: int

    @classmethod
    def from_payload(cls, payload: dict[str, Any]) -> "ModelSpec":
        model_type = payload.get("model_type")
        adapter = BACKBONE_ADAPTERS.get(model_type)
        if adapter is None:
            raise ValueError(f"Unsupported backbone architecture {model_type!r}; add and validate an adapter")
        adapter.validate(payload)
        text = payload["text_config"]
        layers = text.get("layer_types")
        if layers is None:
            interval = text.get("full_attention_interval")
            if not isinstance(interval, int) or interval <= 0:
                raise ValueError("Specify layer_types or a positive full_attention_interval")
            layers = ["full_attention" if (i+1) % interval == 0 else "linear_attention"
                      for i in range(text["num_hidden_layers"])]
        if len(layers) != text["num_hidden_layers"] or set(layers)-{"linear_attention", "full_attention"}:
            raise ValueError("layer_types does not match the implemented layer contract")
        head_dim = text.get("head_dim")
        if head_dim is None:
            if text["hidden_size"] % text["num_attention_heads"]:
                raise ValueError("An explicit attention head_dim is required")
            head_dim = text["hidden_size"] // text["num_attention_heads"]
        if not isinstance(head_dim, int) or head_dim <= 0:
            raise ValueError("head_dim must be positive")
        linear = tuple(int(text.get(name, 0)) for name in (
            "linear_num_key_heads", "linear_num_value_heads", "linear_key_head_dim", "linear_value_head_dim"))
        if "linear_attention" in layers and any(v <= 0 for v in linear):
            raise ValueError("Linear attention requires explicit head geometry")
        return cls(adapter, text["hidden_size"], len(layers), tuple(layers), text["vocab_size"],
                   payload["vision_config"]["out_hidden_size"], text["num_attention_heads"],
                   text["num_key_value_heads"], head_dim, *linear)

    @classmethod
    def from_model_path(cls, model_path: str | Path) -> "ModelSpec":
        with (Path(model_path)/"config.json").open(encoding="utf-8") as stream:
            return cls.from_payload(json.load(stream))

    @property
    def required_capabilities(self) -> tuple[str, ...]:
        result = ["native_vision", "full_attention"] if "full_attention" in self.layer_types else ["native_vision"]
        if "linear_attention" in self.layer_types:
            result.extend(("linear_attention", "causal_conv"))
        if self.adapter.feed_forward_kind == "moe":
            result.append("routed_experts")
        return tuple(result)

    def manifest(self) -> dict[str, Any]:
        return {"adapter_id": self.adapter.adapter_id, "adapter_version": self.adapter.version,
                "model_type": self.adapter.model_type, "feed_forward_kind": self.adapter.feed_forward_kind,
                "hidden_size": self.hidden_size, "num_layers": self.num_layers,
                "layer_types": list(self.layer_types), "capabilities": list(self.required_capabilities)}
