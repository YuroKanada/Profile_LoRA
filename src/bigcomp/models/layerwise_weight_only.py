"""Prompt-agnostic regression from PCA LoRA layer tokens."""

from dataclasses import dataclass
from typing import Optional, Tuple

import torch
from torch import nn

from ..constants import METRICS, SCALES
from .joint_transformer import ICMRLayerWiseEncoder, _valid_mask


@dataclass(frozen=True)
class LayerWiseWeightOnlyConfig:
    weight_input_dim: int = 512
    hidden_dim: int = 512
    num_weight_tokens: int = 264
    scales: Tuple[float, ...] = SCALES
    num_metrics: int = len(METRICS)
    weight_encoder_layers: int = 2
    num_attention_heads: int = 8
    feedforward_dim: int = 2048
    regression_hidden_dim: int = 512
    dropout: float = 0.1
    aggregator_hidden_dim: int = 64
    aggregator_dropout: float = 0.05
    aggregator_temperature: float = 1.0
    use_output_norm: bool = True
    magnitude_bypass_hidden_dim: int = 0

    def __post_init__(self) -> None:
        for name in (
            "weight_input_dim",
            "hidden_dim",
            "num_weight_tokens",
            "num_metrics",
            "weight_encoder_layers",
            "num_attention_heads",
            "feedforward_dim",
            "regression_hidden_dim",
            "aggregator_hidden_dim",
        ):
            if getattr(self, name) <= 0:
                raise ValueError("{} must be positive".format(name))
        if self.magnitude_bypass_hidden_dim != 0 or not self.use_output_norm:
            raise ValueError("The public weight encoder requires output normalization and no magnitude bypass")
        if self.weight_input_dim != self.hidden_dim:
            raise ValueError(
                "weight_input_dim must equal hidden_dim so PCA tokens are not projected"
            )
        if self.hidden_dim % self.num_attention_heads:
            raise ValueError("hidden_dim must be divisible by num_attention_heads")
        if not self.scales or len(set(self.scales)) != len(self.scales):
            raise ValueError("scales must be non-empty and unique")
        if not 0.0 <= self.dropout < 1.0:
            raise ValueError("dropout must be in [0, 1)")
        if not 0.0 <= self.aggregator_dropout < 1.0:
            raise ValueError("aggregator_dropout must be in [0, 1)")
        if self.aggregator_temperature <= 0:
            raise ValueError("aggregator_temperature must be positive")

    @property
    def num_scales(self) -> int:
        return len(self.scales)


class ICMRTokenAggregator(nn.Module):
    """ICMR token-wise MLP attention pooling with padding-mask support."""

    def __init__(
        self,
        input_dim: int,
        hidden_dim: int = 64,
        dropout: float = 0.05,
        temperature: float = 1.0,
    ) -> None:
        super().__init__()
        self.mlp = nn.Sequential(
            nn.Linear(input_dim, hidden_dim, bias=True),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, input_dim, bias=True),
        )
        self.register_buffer(
            "temperature",
            torch.tensor(float(temperature), dtype=torch.float32),
            persistent=True,
        )

    def forward(
        self, tokens: torch.Tensor, valid_mask: Optional[torch.Tensor] = None
    ) -> torch.Tensor:
        if tokens.ndim != 3:
            raise ValueError("tokens must be a [B,L,D] tensor")
        batch_size, token_count, _ = tokens.shape
        mask = _valid_mask(
            valid_mask,
            batch_size,
            token_count,
            tokens.device,
            "aggregator_valid_mask",
        )
        scores = self.mlp(tokens) / self.temperature.clamp_min(1e-6)
        scores = scores.masked_fill(~mask.unsqueeze(-1), float("-inf"))
        attention = torch.softmax(scores, dim=1)
        return torch.sum(attention * tokens, dim=1)


class LayerWiseWeightOnlyRegressor(nn.Module):
    """Predict one mean behavior curve per LoRA without prompt input."""

    def __init__(
        self, config: Optional[LayerWiseWeightOnlyConfig] = None
    ) -> None:
        super().__init__()
        self.config = config or LayerWiseWeightOnlyConfig()
        cfg = self.config
        # ICMRLayerWiseEncoder only reads the common weight-encoder fields.
        self.weight_encoder = ICMRLayerWiseEncoder(cfg)  # type: ignore[arg-type]
        self.aggregator = ICMRTokenAggregator(
            input_dim=cfg.hidden_dim,
            hidden_dim=cfg.aggregator_hidden_dim,
            dropout=cfg.aggregator_dropout,
            temperature=cfg.aggregator_temperature,
        )
        self.regression_head = nn.Sequential(
            nn.Linear(cfg.hidden_dim, cfg.regression_hidden_dim),
            nn.GELU(),
            nn.Dropout(cfg.dropout),
            nn.Linear(
                cfg.regression_hidden_dim,
                cfg.num_scales * cfg.num_metrics,
            ),
        )

    def forward(
        self,
        weight_features: torch.Tensor,
        weight_valid_mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        cfg = self.config
        if weight_features.ndim != 3:
            raise ValueError("weight_features must be a [B,L,D] tensor")
        batch_size = weight_features.shape[0]
        mask = _valid_mask(
            weight_valid_mask,
            batch_size,
            cfg.num_weight_tokens,
            weight_features.device,
            "weight_valid_mask",
        )
        encoded = self.weight_encoder(weight_features, mask)
        pooled = self.aggregator(encoded, mask)
        output = self.regression_head(pooled)
        return output.reshape(batch_size, cfg.num_scales, cfg.num_metrics)

    @property
    def parameter_count(self) -> int:
        return sum(parameter.numel() for parameter in self.parameters())
