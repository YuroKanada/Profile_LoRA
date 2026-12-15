"""Late-fusion prompt-conditioned extension of the Layer-wise LoRA Encoder."""

from dataclasses import dataclass
from typing import Optional, Tuple

import torch
from torch import nn

from ..constants import METRICS, SCALES
from .joint_transformer import _valid_mask
from .layerwise_weight_only import ICMRTokenAggregator, LayerWiseWeightOnlyConfig, LayerWiseWeightOnlyRegressor


@dataclass(frozen=True)
class LWLEConditionedConfig:
    """Configuration for pooled-LWLE + CLIP-EOS late fusion.

    ``weight_encoder`` is deliberately the complete configuration of the
    selected weight-only LWLE.  The checkpoint's mean-curve head is discarded;
    only its layer-wise encoder and ICMR attention aggregator initialize this
    model.
    """

    weight_encoder: LayerWiseWeightOnlyConfig
    text_input_dim: int = 768
    head_hidden_dims: Tuple[int, int] = (512, 256)
    scales: Tuple[float, ...] = SCALES
    num_metrics: int = len(METRICS)
    dropout: float = 0.1

    def __post_init__(self) -> None:
        if self.text_input_dim <= 0 or self.num_metrics <= 0:
            raise ValueError("text_input_dim and num_metrics must be positive")
        if len(self.head_hidden_dims) != 2 or any(x <= 0 for x in self.head_hidden_dims):
            raise ValueError("head_hidden_dims must contain two positive widths")
        if tuple(self.scales) != tuple(self.weight_encoder.scales):
            raise ValueError("Conditioned and LWLE scale definitions must match")
        if not 0.0 <= self.dropout < 1.0:
            raise ValueError("dropout must be in [0, 1)")

    @property
    def num_scales(self) -> int:
        return len(self.scales)


class LWLEConditionedRegressor(nn.Module):
    """Predict each prompt/scale cell from an aggregated LWLE representation.

    For each LoRA, the ICMR layer-wise Transformer and attention aggregator
    produce one pooled representation.  It is concatenated with one frozen
    DreamShaper-8 CLIP EOS vector and the queried normalized scale, then a
    shared MLP emits the four target metrics.  This is intentionally a direct
    late-fusion baseline: it has no prompt-to-layer cross-attention.
    """

    def __init__(self, config: LWLEConditionedConfig) -> None:
        super().__init__()
        self.config = config
        base = config.weight_encoder
        # Keep these modules at the same names/shapes as the source LWLE so
        # copying only the representation branch is explicit and auditable.
        source_shape = LayerWiseWeightOnlyRegressor(base)
        self.weight_encoder = source_shape.weight_encoder
        self.aggregator = source_shape.aggregator
        self.weight_rep_dim = base.hidden_dim

        first_hidden, second_hidden = config.head_hidden_dims
        input_dim = self.weight_rep_dim + config.text_input_dim + 1
        self.regression_head = nn.Sequential(
            nn.LayerNorm(input_dim),
            nn.Linear(input_dim, first_hidden),
            nn.GELU(),
            nn.Dropout(config.dropout),
            nn.Linear(first_hidden, second_hidden),
            nn.GELU(),
            nn.Dropout(config.dropout),
            nn.Linear(second_hidden, config.num_metrics),
        )
        scales = torch.tensor(config.scales, dtype=torch.float32)
        maximum = float(scales.abs().max())
        if maximum > 0.0:
            scales = scales / maximum
        self.register_buffer("normalized_scale_values", scales, persistent=True)

    def load_weight_encoder(self, pretrained: LayerWiseWeightOnlyRegressor) -> None:
        """Copy selected LWLE representation parameters, never its curve head."""

        if pretrained.config != self.config.weight_encoder:
            raise ValueError("LWLE checkpoint architecture does not match conditioned model")
        source = pretrained.state_dict()
        target = self.state_dict()
        prefixes = ("weight_encoder.", "aggregator.")
        for name in target:
            if name.startswith(prefixes):
                if name not in source:
                    raise ValueError("LWLE checkpoint lacks representation parameter {}".format(name))
                target[name].copy_(source[name])

    def encode_lora(
        self,
        weight_features: torch.Tensor,
        weight_valid_mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        cfg = self.config.weight_encoder
        if weight_features.ndim != 3:
            raise ValueError("weight_features must be [B,L,D]")
        batch_size, token_count, feature_dim = weight_features.shape
        if token_count != cfg.num_weight_tokens or feature_dim != cfg.weight_input_dim:
            raise ValueError("Unexpected weight feature shape {}".format(tuple(weight_features.shape)))
        mask = _valid_mask(
            weight_valid_mask, batch_size, cfg.num_weight_tokens,
            weight_features.device, "weight_valid_mask",
        )
        encoded = self.weight_encoder(weight_features, mask)
        return self.aggregator(encoded, mask)

    def forward(
        self,
        weight_features: torch.Tensor,
        prompt_features: torch.Tensor,
        weight_valid_mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """Return standardized predictions shaped ``[B, P, 5, 4]``."""

        if prompt_features.ndim != 3 or prompt_features.shape[2] != self.config.text_input_dim:
            raise ValueError(
                "Expected prompt_features [B,P,{}], got {}".format(
                    self.config.text_input_dim, tuple(prompt_features.shape)
                )
            )
        if prompt_features.shape[0] != weight_features.shape[0]:
            raise ValueError("Weight and prompt batch sizes differ")
        weights = self.encode_lora(weight_features, weight_valid_mask)
        batch_size, prompt_count, _ = prompt_features.shape
        scale_count = self.config.num_scales
        weight_values = weights[:, None, None, :].expand(-1, prompt_count, scale_count, -1)
        text_values = prompt_features[:, :, None, :].expand(-1, -1, scale_count, -1)
        scale_values = self.normalized_scale_values[None, None, :, None].expand(
            batch_size, prompt_count, -1, -1
        )
        return self.regression_head(torch.cat((weight_values, text_values, scale_values), dim=-1))

    @property
    def parameter_count(self) -> int:
        return sum(parameter.numel() for parameter in self.parameters())
