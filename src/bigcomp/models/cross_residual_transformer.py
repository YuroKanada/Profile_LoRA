"""Staged cross-attention residual predictor for prompt and LoRA tokens.

The scale queries first read frozen-CLIP prompt tokens.  The resulting
prompt-conditioned queries then read the encoded LoRA layer tokens.  Unlike
the original Joint Transformer, prompt and weight tokens never attend to one
another and are never concatenated into one self-attention sequence.
"""

from dataclasses import dataclass
from typing import Optional, Tuple

import torch
from torch import nn

from ..constants import METRICS, SCALES
from .joint_transformer import EMBEDDING_INIT_STD, ICMRLayerWiseEncoder, _valid_mask


@dataclass(frozen=True)
class CrossResidualTransformerConfig:
    """Architecture contract for :class:`CrossResidualTransformerRegressor`."""

    weight_input_dim: int = 512
    text_input_dim: int = 768
    hidden_dim: int = 512
    num_weight_tokens: int = 264
    max_text_tokens: int = 77
    scales: Tuple[float, ...] = SCALES
    num_metrics: int = len(METRICS)
    weight_encoder_layers: int = 2
    prompt_cross_layers: int = 1
    weight_cross_layers: int = 1
    num_attention_heads: int = 8
    feedforward_dim: int = 2048
    regression_hidden_dim: int = 512
    dropout: float = 0.1

    def __post_init__(self) -> None:
        positive_fields = (
            "weight_input_dim",
            "text_input_dim",
            "hidden_dim",
            "num_weight_tokens",
            "max_text_tokens",
            "num_metrics",
            "weight_encoder_layers",
            "prompt_cross_layers",
            "weight_cross_layers",
            "num_attention_heads",
            "feedforward_dim",
            "regression_hidden_dim",
        )
        for name in positive_fields:
            if getattr(self, name) <= 0:
                raise ValueError("{} must be positive".format(name))
        if not self.scales:
            raise ValueError("scales must contain at least one value")
        if len(set(self.scales)) != len(self.scales):
            raise ValueError("scales must be unique")
        if self.hidden_dim % self.num_attention_heads:
            raise ValueError("hidden_dim must be divisible by num_attention_heads")
        if self.weight_input_dim != self.hidden_dim:
            raise ValueError(
                "weight_input_dim must equal hidden_dim because weight tokens are "
                "passed directly to the layer-wise Transformer"
            )
        if not 0.0 <= self.dropout < 1.0:
            raise ValueError("dropout must be in [0, 1)")

    @property
    def num_scales(self) -> int:
        return len(self.scales)


class _CrossAttentionBlock(nn.Module):
    """Pre-norm cross-attention followed by a query-only feed-forward block."""

    def __init__(self, config: CrossResidualTransformerConfig) -> None:
        super().__init__()
        cfg = config
        self.query_norm = nn.LayerNorm(cfg.hidden_dim)
        self.memory_norm = nn.LayerNorm(cfg.hidden_dim)
        self.attention = nn.MultiheadAttention(
            cfg.hidden_dim,
            cfg.num_attention_heads,
            dropout=cfg.dropout,
            batch_first=True,
        )
        self.attention_dropout = nn.Dropout(cfg.dropout)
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
        memory: torch.Tensor,
        memory_valid_mask: torch.Tensor,
    ) -> torch.Tensor:
        normalized_queries = self.query_norm(queries)
        normalized_memory = self.memory_norm(memory)
        attended, _ = self.attention(
            normalized_queries,
            normalized_memory,
            normalized_memory,
            key_padding_mask=~memory_valid_mask,
            need_weights=False,
        )
        queries = queries + self.attention_dropout(attended)
        return queries + self.feedforward(self.feedforward_norm(queries))


class CrossResidualTransformerRegressor(nn.Module):
    """Predict the standardized LoRA-specific correction for every scale.

    The frozen Prompt-only base prediction is deliberately kept outside this
    module and added by the training/evaluation CLI.  The final output layer is
    zero initialized, so the complete model starts exactly at that base.
    """

    QUERY_TYPE = 0
    TEXT_TYPE = 1
    WEIGHT_TYPE = 2

    def __init__(
        self, config: Optional[CrossResidualTransformerConfig] = None
    ) -> None:
        super().__init__()
        self.config = config or CrossResidualTransformerConfig()
        cfg = self.config

        # ICMRLayerWiseEncoder only relies on the common config attributes and
        # retains the full 512-dimensional PCA token at its input and output.
        self.weight_encoder = ICMRLayerWiseEncoder(cfg)  # type: ignore[arg-type]
        self.text_projection = nn.Linear(cfg.text_input_dim, cfg.hidden_dim)
        self.text_position_embedding = nn.Embedding(
            cfg.max_text_tokens, cfg.hidden_dim
        )
        self.type_embedding = nn.Embedding(3, cfg.hidden_dim)
        self.scale_queries = nn.Parameter(
            torch.empty(cfg.num_scales, cfg.hidden_dim)
        )
        nn.init.normal_(
            self.text_position_embedding.weight,
            mean=0.0,
            std=EMBEDDING_INIT_STD,
        )
        nn.init.normal_(
            self.type_embedding.weight,
            mean=0.0,
            std=EMBEDDING_INIT_STD,
        )
        nn.init.normal_(self.scale_queries, mean=0.0, std=EMBEDDING_INIT_STD)
        self.register_buffer(
            "scale_values",
            torch.tensor(cfg.scales, dtype=torch.float32),
            persistent=True,
        )

        self.prompt_cross_encoder = nn.ModuleList(
            _CrossAttentionBlock(cfg) for _ in range(cfg.prompt_cross_layers)
        )
        self.weight_cross_encoder = nn.ModuleList(
            _CrossAttentionBlock(cfg) for _ in range(cfg.weight_cross_layers)
        )
        self.output_norm = nn.LayerNorm(cfg.hidden_dim)
        self.regression_head = nn.Sequential(
            nn.Linear(cfg.hidden_dim, cfg.regression_hidden_dim),
            nn.GELU(),
            nn.Dropout(cfg.dropout),
            nn.Linear(cfg.regression_hidden_dim, cfg.num_metrics),
        )
        output_layer = self.regression_head[-1]
        if not isinstance(output_layer, nn.Linear):
            raise TypeError("Residual regression head must end in nn.Linear")
        nn.init.zeros_(output_layer.weight)
        nn.init.zeros_(output_layer.bias)

    def forward_features(
        self,
        weight_features: torch.Tensor,
        text_tokens: torch.Tensor,
        weight_valid_mask: Optional[torch.Tensor] = None,
        text_attention_mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        cfg = self.config
        if weight_features.ndim != 3:
            raise ValueError("weight_features must be a [B,L,D] tensor")
        if text_tokens.ndim != 3:
            raise ValueError("text_tokens must be a [B,T,D] tensor")
        batch_size = weight_features.shape[0]
        if tuple(weight_features.shape[1:]) != (
            cfg.num_weight_tokens,
            cfg.weight_input_dim,
        ):
            raise ValueError(
                "Expected weight features [B,{},{}], got {}".format(
                    cfg.num_weight_tokens,
                    cfg.weight_input_dim,
                    tuple(weight_features.shape),
                )
            )
        if text_tokens.shape[0] != batch_size:
            raise ValueError("weight_features and text_tokens need the same batch size")
        text_length = text_tokens.shape[1]
        if text_length <= 0 or text_length > cfg.max_text_tokens:
            raise ValueError(
                "Expected 1..{} text tokens, got {}".format(
                    cfg.max_text_tokens, text_length
                )
            )
        if text_tokens.shape[2] != cfg.text_input_dim:
            raise ValueError(
                "Expected text token dimension {}, got {}".format(
                    cfg.text_input_dim, text_tokens.shape[2]
                )
            )
        if weight_features.device != text_tokens.device:
            raise ValueError("weight_features and text_tokens must be on the same device")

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
            text_length,
            text_tokens.device,
            "text_attention_mask",
        )

        weight_memory = self.weight_encoder(weight_features, weight_mask)
        weight_memory = weight_memory + self.type_embedding.weight[self.WEIGHT_TYPE]

        text_positions = torch.arange(text_length, device=text_tokens.device)
        text_memory = self.text_projection(text_tokens)
        text_memory = text_memory + self.text_position_embedding(
            text_positions
        ).unsqueeze(0)
        text_memory = text_memory + self.type_embedding.weight[self.TEXT_TYPE]

        queries = self.scale_queries.unsqueeze(0).expand(batch_size, -1, -1)
        queries = queries + self.type_embedding.weight[self.QUERY_TYPE]
        for layer in self.prompt_cross_encoder:
            queries = layer(queries, text_memory, text_mask)
        for layer in self.weight_cross_encoder:
            queries = layer(queries, weight_memory, weight_mask)
        return self.output_norm(queries)

    def forward(
        self,
        weight_features: torch.Tensor,
        text_tokens: torch.Tensor,
        weight_valid_mask: Optional[torch.Tensor] = None,
        text_attention_mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        features = self.forward_features(
            weight_features,
            text_tokens,
            weight_valid_mask,
            text_attention_mask,
        )
        return self.regression_head(features)

    @property
    def parameter_count(self) -> int:
        return sum(parameter.numel() for parameter in self.parameters())
