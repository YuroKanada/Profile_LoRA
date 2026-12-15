"""Weight-first two-stage residual curve predictor.

The frozen Phase-1 ICMR regressor predicts one prompt-average curve per LoRA.
Its pre-aggregator layer tokens are reused as the weight memory for a staged
query decoder that predicts only the true prompt deviation from that mean.
"""

from contextlib import nullcontext
from dataclasses import dataclass
from typing import Optional, Tuple

import torch
from torch import nn

from ..constants import METRICS, SCALES
from .joint_transformer import EMBEDDING_INIT_STD, _valid_mask
from .layerwise_weight_only import LayerWiseWeightOnlyRegressor


@dataclass(frozen=True)
class WeightFirstResidualConfig:
    weight_input_dim: int = 128
    weight_token_dim: int = 128
    text_input_dim: int = 768
    hidden_dim: int = 256
    num_weight_tokens: int = 264
    max_text_tokens: int = 77
    scales: Tuple[float, ...] = SCALES
    num_metrics: int = len(METRICS)
    decoder_blocks: int = 2
    num_attention_heads: int = 8
    feedforward_dim: int = 1024
    regression_hidden_dim: int = 128
    dropout: float = 0.1
    use_prompt_cross_attention: bool = True
    use_weight_cross_attention: bool = True
    use_weight_token_norm_side_channel: bool = False

    def __post_init__(self) -> None:
        for name in (
            "weight_input_dim",
            "weight_token_dim",
            "text_input_dim",
            "hidden_dim",
            "num_weight_tokens",
            "max_text_tokens",
            "num_metrics",
            "decoder_blocks",
            "num_attention_heads",
            "feedforward_dim",
            "regression_hidden_dim",
        ):
            if getattr(self, name) <= 0:
                raise ValueError("{} must be positive".format(name))
        if not self.scales or len(set(self.scales)) != len(self.scales):
            raise ValueError("scales must be non-empty and unique")
        if self.hidden_dim % self.num_attention_heads:
            raise ValueError("hidden_dim must be divisible by num_attention_heads")
        if not 0.0 <= self.dropout < 1.0:
            raise ValueError("dropout must be in [0, 1)")
        if self.use_weight_token_norm_side_channel:
            raise ValueError("The public decoder does not support the experimental norm side channel")

    @property
    def num_scales(self) -> int:
        return len(self.scales)


class _WeightFirstDecoderBlock(nn.Module):
    """Pre-LN scale self-attention, prompt cross-attention and weight cross-attention."""

    def __init__(self, config: WeightFirstResidualConfig) -> None:
        super().__init__()
        cfg = config
        self.self_query_norm = nn.LayerNorm(cfg.hidden_dim)
        self.self_attention = nn.MultiheadAttention(
            cfg.hidden_dim,
            cfg.num_attention_heads,
            dropout=cfg.dropout,
            batch_first=True,
        )
        self.self_dropout = nn.Dropout(cfg.dropout)

        self.prompt_query_norm = None
        self.prompt_memory_norm = None
        self.prompt_attention = None
        self.prompt_dropout = None
        if cfg.use_prompt_cross_attention:
            self.prompt_query_norm = nn.LayerNorm(cfg.hidden_dim)
            self.prompt_memory_norm = nn.LayerNorm(cfg.hidden_dim)
            self.prompt_attention = nn.MultiheadAttention(
                cfg.hidden_dim,
                cfg.num_attention_heads,
                dropout=cfg.dropout,
                batch_first=True,
            )
            self.prompt_dropout = nn.Dropout(cfg.dropout)

        self.weight_query_norm = None
        self.weight_memory_norm = None
        self.weight_attention = None
        self.weight_dropout = None
        if cfg.use_weight_cross_attention:
            self.weight_query_norm = nn.LayerNorm(cfg.hidden_dim)
            self.weight_memory_norm = nn.LayerNorm(cfg.hidden_dim)
            self.weight_attention = nn.MultiheadAttention(
                cfg.hidden_dim,
                cfg.num_attention_heads,
                dropout=cfg.dropout,
                batch_first=True,
            )
            self.weight_dropout = nn.Dropout(cfg.dropout)

        self.feedforward_norm = nn.LayerNorm(cfg.hidden_dim)
        self.feedforward = nn.Sequential(
            nn.Linear(cfg.hidden_dim, cfg.feedforward_dim),
            nn.GELU(),
            nn.Dropout(cfg.dropout),
            nn.Linear(cfg.feedforward_dim, cfg.hidden_dim),
            nn.Dropout(cfg.dropout),
        )

    def forward(
        self,
        queries: torch.Tensor,
        prompt_memory: torch.Tensor,
        prompt_valid_mask: torch.Tensor,
        weight_memory: torch.Tensor,
        weight_valid_mask: torch.Tensor,
    ) -> torch.Tensor:
        normalized = self.self_query_norm(queries)
        attended, _ = self.self_attention(
            normalized, normalized, normalized, need_weights=False
        )
        queries = queries + self.self_dropout(attended)

        if self.prompt_attention is not None:
            attended, _ = self.prompt_attention(
                self.prompt_query_norm(queries),
                self.prompt_memory_norm(prompt_memory),
                self.prompt_memory_norm(prompt_memory),
                key_padding_mask=~prompt_valid_mask,
                need_weights=False,
            )
            queries = queries + self.prompt_dropout(attended)

        if self.weight_attention is not None:
            normalized_memory = self.weight_memory_norm(weight_memory)
            attended, _ = self.weight_attention(
                self.weight_query_norm(queries),
                normalized_memory,
                normalized_memory,
                key_padding_mask=~weight_valid_mask,
                need_weights=False,
            )
            queries = queries + self.weight_dropout(attended)
        return queries + self.feedforward(self.feedforward_norm(queries))


class WeightFirstResidualRegressor(nn.Module):
    """Frozen ICMR mean curve plus a prompt-specific residual decoder."""

    def __init__(
        self,
        base_model: LayerWiseWeightOnlyRegressor,
        config: Optional[WeightFirstResidualConfig] = None,
    ) -> None:
        super().__init__()
        self.config = config or WeightFirstResidualConfig()
        cfg = self.config
        base_cfg = base_model.config
        expected = (
            cfg.weight_input_dim,
            cfg.weight_token_dim,
            cfg.num_weight_tokens,
            cfg.num_scales,
            cfg.num_metrics,
        )
        actual = (
            base_cfg.weight_input_dim,
            base_cfg.hidden_dim,
            base_cfg.num_weight_tokens,
            base_cfg.num_scales,
            base_cfg.num_metrics,
        )
        if actual != expected:
            raise ValueError(
                "Frozen base architecture mismatch: expected {}, got {}".format(
                    expected, actual
                )
            )
        self.base_model = base_model
        self._base_trainable = False
        self.set_base_trainable(False)

        self.weight_projection = (
            nn.Linear(cfg.weight_token_dim, cfg.hidden_dim)
            if cfg.use_weight_cross_attention
            else None
        )
        self.text_projection = (
            nn.Linear(cfg.text_input_dim, cfg.hidden_dim)
            if cfg.use_prompt_cross_attention
            else None
        )
        self.scale_queries = nn.Parameter(
            torch.empty(cfg.num_scales, cfg.hidden_dim)
        )
        nn.init.normal_(self.scale_queries, mean=0.0, std=EMBEDDING_INIT_STD)
        self.decoder = nn.ModuleList(
            _WeightFirstDecoderBlock(cfg) for _ in range(cfg.decoder_blocks)
        )
        self.output_norm = nn.LayerNorm(cfg.hidden_dim)
        self.residual_head = nn.Sequential(
            nn.Linear(cfg.hidden_dim, cfg.regression_hidden_dim),
            nn.GELU(),
            nn.Dropout(cfg.dropout),
            nn.Linear(cfg.regression_hidden_dim, cfg.num_metrics),
        )
        output_layer = self.residual_head[-1]
        if not isinstance(output_layer, nn.Linear):
            raise TypeError("Residual head must end in nn.Linear")
        nn.init.zeros_(output_layer.weight)
        nn.init.zeros_(output_layer.bias)
        structural_mask = torch.ones(
            cfg.num_scales, cfg.num_metrics, dtype=torch.float32
        )
        structural_mask[0, len(METRICS) - 1] = 0.0
        self.register_buffer("residual_structural_mask", structural_mask, persistent=True)

    def train(self, mode: bool = True):
        super().train(mode)
        # Keep dropout disabled in the frozen-base ablation.
        if not self._base_trainable:
            self.base_model.eval()
        return self

    def set_base_trainable(self, enabled: bool) -> None:
        """Freeze Phase 1 or enable its low-learning-rate Phase-3 updates."""

        self._base_trainable = bool(enabled)
        for parameter in self.base_model.parameters():
            parameter.requires_grad_(self._base_trainable)
        self.base_model.train(self.training if self._base_trainable else False)

    def _validate_inputs(
        self,
        weight_features: torch.Tensor,
        text_tokens: torch.Tensor,
        weight_valid_mask: Optional[torch.Tensor],
        text_attention_mask: Optional[torch.Tensor],
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        cfg = self.config
        if weight_features.ndim != 3 or tuple(weight_features.shape[1:]) != (
            cfg.num_weight_tokens,
            cfg.weight_input_dim,
        ):
            raise ValueError(
                "Expected weight_features [B,{},{}], got {}".format(
                    cfg.num_weight_tokens,
                    cfg.weight_input_dim,
                    tuple(weight_features.shape),
                )
            )
        if text_tokens.ndim != 3 or text_tokens.shape[2] != cfg.text_input_dim:
            raise ValueError(
                "Expected text_tokens [B,T,{}], got {}".format(
                    cfg.text_input_dim, tuple(text_tokens.shape)
                )
            )
        batch_size = weight_features.shape[0]
        if text_tokens.shape[0] != batch_size:
            raise ValueError("weight_features and text_tokens need the same batch size")
        if text_tokens.shape[1] <= 0 or text_tokens.shape[1] > cfg.max_text_tokens:
            raise ValueError("Invalid text token length")
        if weight_features.device != text_tokens.device:
            raise ValueError("weight_features and text_tokens must share a device")
        weight_mask = _valid_mask(
            weight_valid_mask,
            batch_size,
            cfg.num_weight_tokens,
            weight_features.device,
            "weight_valid_mask",
        )
        text_mask = _valid_mask(
            text_attention_mask,
            batch_size,
            text_tokens.shape[1],
            text_tokens.device,
            "text_attention_mask",
        )
        return weight_mask, text_mask

    def forward_components(
        self,
        weight_features: torch.Tensor,
        text_tokens: torch.Tensor,
        weight_valid_mask: Optional[torch.Tensor] = None,
        text_attention_mask: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        weight_mask, text_mask = self._validate_inputs(
            weight_features,
            text_tokens,
            weight_valid_mask,
            text_attention_mask,
        )
        base_context = nullcontext() if self._base_trainable else torch.no_grad()
        with base_context:
            weight_tokens = self.base_model.weight_encoder(
                weight_features, weight_mask
            )
            pooled = self.base_model.aggregator(weight_tokens, weight_mask)
            base_curve = self.base_model.regression_head(pooled).reshape(
                weight_features.shape[0],
                self.config.num_scales,
                self.config.num_metrics,
            )

        prompt_memory = (
            self.text_projection(text_tokens)
            if self.text_projection is not None
            else None
        )
        weight_memory = (
            self.weight_projection(weight_tokens)
            if self.weight_projection is not None
            else None
        )
        queries = self.scale_queries.unsqueeze(0).expand(
            weight_features.shape[0], -1, -1
        )
        for block in self.decoder:
            queries = block(
                queries,
                prompt_memory,
                text_mask,
                weight_memory,
                weight_mask,
            )
        residual = self.residual_head(self.output_norm(queries))
        residual = residual * self.residual_structural_mask
        return base_curve, residual

    def forward(
        self,
        weight_features: torch.Tensor,
        text_tokens: torch.Tensor,
        weight_valid_mask: Optional[torch.Tensor] = None,
        text_attention_mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        base_curve, residual = self.forward_components(
            weight_features,
            text_tokens,
            weight_valid_mask,
            text_attention_mask,
        )
        return base_curve + residual

    @property
    def parameter_count(self) -> int:
        return sum(parameter.numel() for parameter in self.parameters())

    @property
    def trainable_parameter_count(self) -> int:
        return sum(
            parameter.numel()
            for parameter in self.parameters()
            if parameter.requires_grad
        )
