"""Metadata-only, fixed-home planning for complete frozen decoder layers.

Each checkpoint group is at most R consecutive layers. Within each group the
largest layer gets slot zero, the next largest slot one, and so on. A slot's
capacity is the maximum payload assigned to that rank across all groups.
This guarantees a whole current group can reside at once; a busy home slot
must delay prefetch rather than borrow another slot or allocate more storage.
"""
from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from numbers import Integral

from guipilot.training.parameter_store import CpuMasterParameterStore


@dataclass(frozen=True, slots=True)
class LayerResidencyLayout:
    max_resident_layers: int
    slot_capacities_bytes: tuple[int, ...]
    bucket_home_slots: dict[int, int]
    layer_to_bucket: dict[int, int]
    layer_bytes: dict[int, int]
    checkpoint_groups: tuple[tuple[int, ...], ...]

    @property
    def allocated_bytes(self) -> int:
        """Logical fixed GPU storage bytes, excluding allocator overhead."""
        return sum(self.slot_capacities_bytes)

    @property
    def slot_count(self) -> int:
        return len(self.slot_capacities_bytes)


def _integer(value: object, *, name: str, minimum: int) -> int:
    if isinstance(value, bool) or not isinstance(value, Integral) or value < minimum:
        raise ValueError(f"{name} must be an integer >= {minimum}: {value!r}")
    return int(value)


def _layer_metadata_from_store(
    store: CpuMasterParameterStore,
) -> tuple[dict[int, int], dict[int, int]]:
    """Validate one complete visible bucket per layer without reading tensors."""
    sizes: dict[int, int] = {}
    layer_to_bucket: dict[int, int] = {}
    visible_names = set(store.names)
    covered_names: set[str] = set()
    for bucket_index in store.visible_bucket_indices():
        bucket = store.bucket_layout.buckets[bucket_index]
        if bucket.index != bucket_index:
            raise ValueError("layer bucket index does not match its layout position")
        if len(bucket.layer_indices) != 1:
            raise ValueError(
                "layer residency requires one backbone layer per bucket; "
                f"bucket={bucket.index} layers={bucket.layer_indices}"
            )
        layer = _integer(bucket.layer_indices[0], name="layer index", minimum=0)
        if layer in layer_to_bucket:
            raise ValueError(
                f"layer {layer} spans multiple buckets; enable bucket_by_layer"
            )
        if not bucket.names or set(bucket.names) != {spec.name for spec in bucket.tensor_specs}:
            raise ValueError(f"layer bucket {bucket.index} has inconsistent tensor metadata")
        if not set(bucket.names).issubset(visible_names):
            raise ValueError("layer residency requires complete, not partial, layer buckets")
        for spec in bucket.tensor_specs:
            if (spec.layer_index != layer or store.spec(spec.name).layer_index != layer
                    or spec.bucket_index != bucket.index):
                raise ValueError(f"layer bucket {bucket.index} contains inconsistent layer metadata")
        covered_names.update(bucket.names)
        sizes[layer] = _integer(bucket.total_bytes, name="layer bytes", minimum=1)
        layer_to_bucket[layer] = bucket.index
    if covered_names != visible_names:
        raise ValueError("layer buckets do not cover all visible store parameters")
    return sizes, layer_to_bucket


def plan_layer_residency(
    store: CpuMasterParameterStore | Mapping[int, int],
    max_resident_layers: int,
) -> LayerResidencyLayout:
    """Plan fixed home slots from a layer-packed store or layer->bytes metadata.

    Layer indices must cover 0..N-1, matching checkpoint grouping from layer
    zero. Mapping-only inputs use layer indices as synthetic bucket indices.
    R>N yields only N useful slots, without zero-capacity dummy allocations.
    No tensor data, CUDA state, or parameter storage is created or inspected.
    """
    resident_layers = _integer(max_resident_layers, name="max_resident_layers", minimum=1)
    if isinstance(store, CpuMasterParameterStore):
        layer_bytes, layer_to_bucket = _layer_metadata_from_store(store)
    elif isinstance(store, Mapping):
        layer_bytes = {
            _integer(layer, name="layer index", minimum=0):
                _integer(size, name="layer bytes", minimum=1)
            for layer, size in store.items()
        }
        layer_to_bucket = {layer: layer for layer in layer_bytes}
    else:
        raise TypeError("store must be a CpuMasterParameterStore or layer->bytes mapping")
    layers = sorted(layer_bytes)
    if not layers:
        raise ValueError("layer residency requires at least one backbone layer")
    if layers != list(range(len(layers))):
        raise ValueError("layer indices must be consecutive from zero")
    groups = tuple(
        tuple(layers[start:start + resident_layers])
        for start in range(0, len(layers), resident_layers)
    )
    capacities = [0] * min(resident_layers, len(layers))
    homes: dict[int, int] = {}
    for group in groups:
        # The layer index is the stable tie breaker for equal byte sizes.
        ranked = sorted(group, key=lambda layer: (-layer_bytes[layer], layer))
        for slot, layer in enumerate(ranked):
            capacities[slot] = max(capacities[slot], layer_bytes[layer])
            homes[layer_to_bucket[layer]] = slot
    return LayerResidencyLayout(
        max_resident_layers=resident_layers,
        slot_capacities_bytes=tuple(capacities),
        bucket_home_slots=homes,
        layer_to_bucket={layer: layer_to_bucket[layer] for layer in layers},
        layer_bytes={layer: layer_bytes[layer] for layer in layers},
        checkpoint_groups=groups,
    )
