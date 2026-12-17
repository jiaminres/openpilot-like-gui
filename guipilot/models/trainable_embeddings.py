"""Frozen vocabulary lookup plus full-rank trainable GUI rows.

The full base remains available for inference/export, but old rows never own
gradients or Adam state. No full-table concatenation occurs during a lookup.
"""
from __future__ import annotations

import torch
from torch import nn
from torch.nn import functional as F


class PartitionedEmbedding(nn.Module):
    def __init__(self, weight: nn.Parameter, *, base_vocab_size: int,
                 padding_idx: int | None = None) -> None:
        super().__init__()
        if weight.ndim != 2 or not 0 < base_vocab_size < weight.shape[0]:
            raise ValueError("base_vocab_size must leave a non-empty trainable suffix")
        self.weight = weight
        self.weight.requires_grad_(False)
        self.base_vocab_size = int(base_vocab_size)
        self.num_embeddings, self.embedding_dim = map(int, weight.shape)
        self.padding_idx = padding_idx
        self.trainable_rows = nn.Parameter(weight.detach()[base_vocab_size:].clone())

    @classmethod
    def from_embedding(cls, embedding: nn.Embedding, *, base_vocab_size: int) -> "PartitionedEmbedding":
        return cls(embedding.weight, base_vocab_size=base_vocab_size,
                   padding_idx=embedding.padding_idx)

    def forward(self, input_ids: torch.Tensor) -> torch.Tensor:
        original = F.embedding(input_ids, self.weight, self.padding_idx)
        new_ids = (input_ids - self.base_vocab_size).clamp(0, self.trainable_rows.shape[0]-1)
        new = F.embedding(new_ids, self.trainable_rows)
        return torch.where((input_ids >= self.base_vocab_size).unsqueeze(-1), new, original)

    @torch.no_grad()
    def initialize_trainable_rows_from_base(self) -> None:
        if self.weight.is_meta or self.trainable_rows.is_meta:
            raise RuntimeError("Cannot initialize row values before materialization")
        self.trainable_rows.copy_(self.weight[self.base_vocab_size:])

    def merged_weight(self) -> torch.Tensor:
        """Explicit export-only materialization; never called by forward."""
        return torch.cat((self.weight[:self.base_vocab_size], self.trainable_rows), dim=0)


class PartitionedOutputHead(nn.Module):
    """Frozen native logits plus independent full-rank trainable GUI rows.

    ``weight`` retains the full checkpoint geometry, but its suffix is not
    consulted during forward. Loss implementations can stream the two matrices
    through ``partitioned_loss_components`` without materializing a merged W.
    """

    def __init__(self, weight: nn.Parameter, *, base_vocab_size: int) -> None:
        super().__init__()
        if not isinstance(weight, nn.Parameter):
            raise TypeError("Partitioned output weight must be a registered Parameter")
        if (weight.ndim != 2 or type(base_vocab_size) is not int
                or not 0 < base_vocab_size < weight.shape[0]):
            raise ValueError("base_vocab_size must leave a non-empty trainable suffix")
        self.weight = weight
        self.weight.requires_grad_(False)
        self.base_vocab_size = int(base_vocab_size)
        self.out_features, self.in_features = map(int, weight.shape)
        self.register_parameter("bias", None)
        self.trainable_rows = nn.Parameter(weight.detach()[base_vocab_size:].clone())

    @classmethod
    def from_linear(cls, linear: nn.Linear, *, base_vocab_size: int) -> "PartitionedOutputHead":
        if not isinstance(linear, nn.Linear) or linear.bias is not None:
            raise TypeError("Partitioned output head requires a bias-free nn.Linear")
        return cls(linear.weight, base_vocab_size=base_vocab_size)

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        native = F.linear(hidden_states, self.weight[:self.base_vocab_size])
        gui = F.linear(hidden_states.to(dtype=self.trainable_rows.dtype), self.trainable_rows)
        return torch.cat((native, gui.to(dtype=native.dtype)), dim=-1)

    def partitioned_loss_components(self) -> tuple[torch.Tensor, torch.Tensor, int]:
        return self.weight, self.trainable_rows, self.base_vocab_size

    @torch.no_grad()
    def initialize_trainable_rows_from_input(self, input_rows: torch.Tensor) -> None:
        """One-time fresh setup, never called from forward or a resume loader."""
        if input_rows.shape != self.trainable_rows.shape:
            raise ValueError("Input/output GUI row geometry differs")
        if input_rows.is_meta or self.trainable_rows.is_meta:
            raise RuntimeError("Cannot copy GUI row values before materialization")
        self.trainable_rows.copy_(input_rows)

    def merged_weight(self) -> torch.Tensor:
        """Explicit export-only materialization; never called by forward/loss."""
        return torch.cat((self.weight[:self.base_vocab_size], self.trainable_rows), dim=0)
