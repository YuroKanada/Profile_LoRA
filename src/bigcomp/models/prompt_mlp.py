"""Prompt-only regression head."""

from typing import Tuple

import torch
from torch import nn

from ..constants import TARGET_SHAPE
from ..features.clip_text import CLIP_HIDDEN_SIZE


class PromptOnlyMLP(nn.Module):
    """768 -> 256 -> 128 -> 5x4 with GELU and dropout."""

    def __init__(
        self,
        input_dim: int = CLIP_HIDDEN_SIZE,
        hidden_dims: Tuple[int, int] = (256, 128),
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        if len(hidden_dims) != 2:
            raise ValueError("PromptOnlyMLP expects exactly two hidden dimensions")
        self.input_dim = input_dim
        self.hidden_dims = hidden_dims
        self.dropout = dropout
        output_dim = TARGET_SHAPE[0] * TARGET_SHAPE[1]
        self.network = nn.Sequential(
            nn.Linear(input_dim, hidden_dims[0]),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dims[0], hidden_dims[1]),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dims[1], output_dim),
        )

    def forward(self, features: torch.Tensor) -> torch.Tensor:
        return self.network(features)

    @property
    def parameter_count(self) -> int:
        return sum(parameter.numel() for parameter in self.parameters())
