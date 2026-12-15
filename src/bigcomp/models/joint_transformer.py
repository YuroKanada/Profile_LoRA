"""Joint text/LoRA Transformer for scale-conditioned curve regression.

The layer-wise weight encoder follows the no-aggregation design in the copied
``reference/Flux_base_i2L/model/lora_encoder.py``.  The downstream joint
encoder is task-specific: learned scale queries attend to frozen-CLIP tokens
and to every encoded LoRA layer token, then a single shared head predicts the
metrics for each scale.
"""

from dataclasses import dataclass
from typing import Optional, Tuple

import torch
from torch import nn

from ..constants import METRICS, SCALES


EMBEDDING_INIT_STD = 0.02


@dataclass(frozen=True)
class JointTransformerConfig:
    """Architecture settings for :class:`JointTransformerRegressor`."""

    weight_input_dim: int = 512
    text_input_dim: int = 768
    # The common Transformer width intentionally matches the PCA feature width.
    # Weight tokens are never projected before the layer-wise Transformer.
    hidden_dim: int = 512
    num_weight_tokens: int = 264
    max_text_tokens: int = 77
    scales: Tuple[float, ...] = SCALES
    num_metrics: int = len(METRICS)
    weight_encoder_layers: int = 4
    joint_encoder_layers: int = 3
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
            "joint_encoder_layers",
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
                "passed directly to the Transformer without projection"
            )
        if not 0.0 <= self.dropout < 1.0:
            raise ValueError("dropout must be in [0, 1)")

    @property
    def num_scales(self) -> int:
        return len(self.scales)


def _valid_mask(
    mask: Optional[torch.Tensor],
    batch_size: int,
    length: int,
    device: torch.device,
    name: str,
) -> torch.Tensor:
    """Return a boolean valid-token mask and reject ambiguous bad inputs."""

    if mask is None:
        return torch.ones(batch_size, length, dtype=torch.bool, device=device)
    if mask.ndim != 2 or tuple(mask.shape) != (batch_size, length):
        raise ValueError(
            "Expected {} [{},{}], got {}".format(
                name, batch_size, length, tuple(mask.shape)
            )
        )
    mask = mask.to(device=device, dtype=torch.bool)
    if not torch.all(mask.any(dim=1)):
        raise ValueError("Every sample needs at least one valid {} token".format(name))
    return mask


class ICMRLayerWiseEncoder(nn.Module):
    """Contextualize ordered LoRA layer features without aggregating them.

    Input and output retain both the layer axis and the 512-dimensional PCA
    representation.  For the default configuration the mapping is
    ``[B, 264, 512] -> [B, 264, 512]``.  There is deliberately no learned
    projection on the weight path.
    """

    def __init__(self, config: Optional[JointTransformerConfig] = None) -> None:
        super().__init__()
        self.config = config or JointTransformerConfig()
        cfg = self.config
        self.layer_position_embedding = nn.Embedding(
            cfg.num_weight_tokens, cfg.hidden_dim
        )
        # ``nn.Embedding`` defaults to N(0, 1).  The LoRA PCA scores are much
        # smaller than that, so the default would make layer identity dominate
        # the actual weight signal at initialization.
        nn.init.normal_(
            self.layer_position_embedding.weight,
            mean=0.0,
            std=EMBEDDING_INIT_STD,
        )
        layer = nn.TransformerEncoderLayer(
            d_model=cfg.hidden_dim,
            nhead=cfg.num_attention_heads,
            dim_feedforward=cfg.feedforward_dim,
            dropout=cfg.dropout,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.encoder = nn.TransformerEncoder(
            layer,
            num_layers=cfg.weight_encoder_layers,
            enable_nested_tensor=False,
        )
        self.output_norm = nn.LayerNorm(cfg.hidden_dim)

    def forward(
        self,
        weight_features: torch.Tensor,
        valid_mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        cfg = self.config
        if weight_features.ndim != 3:
            raise ValueError(
                "Expected weight features [B,{},{}], got {}".format(
                    cfg.num_weight_tokens,
                    cfg.weight_input_dim,
                    tuple(weight_features.shape),
                )
            )
        batch_size, token_count, input_dim = weight_features.shape
        if token_count != cfg.num_weight_tokens or input_dim != cfg.weight_input_dim:
            raise ValueError(
                "Expected weight features [B,{},{}], got {}".format(
                    cfg.num_weight_tokens,
                    cfg.weight_input_dim,
                    tuple(weight_features.shape),
                )
            )
        mask = _valid_mask(
            valid_mask,
            batch_size,
            cfg.num_weight_tokens,
            weight_features.device,
            "weight_valid_mask",
        )
        positions = torch.arange(
            cfg.num_weight_tokens, device=weight_features.device
        )
        tokens = weight_features + self.layer_position_embedding(positions).unsqueeze(0)
        encoded = self.encoder(tokens, src_key_padding_mask=~mask)
        return self.output_norm(encoded)


class JointTransformerRegressor(nn.Module):
    """Predict all metric curves with scale queries and one shared head.

    The joint sequence order is ``[scale queries, text tokens, weight tokens]``.
    Only the contextualized scale-query states are passed to the regression
    head, producing ``[batch, number of scales, number of metrics]``.
    """

    QUERY_TYPE = 0
    TEXT_TYPE = 1
    WEIGHT_TYPE = 2

    def __init__(self, config: Optional[JointTransformerConfig] = None) -> None:
        super().__init__()
        self.config = config or JointTransformerConfig()
        cfg = self.config

        self.weight_encoder = ICMRLayerWiseEncoder(cfg)
        self.text_projection = nn.Linear(cfg.text_input_dim, cfg.hidden_dim)
        self.text_position_embedding = nn.Embedding(
            cfg.max_text_tokens, cfg.hidden_dim
        )
        self.type_embedding = nn.Embedding(3, cfg.hidden_dim)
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
        self.scale_queries = nn.Parameter(
            torch.empty(cfg.num_scales, cfg.hidden_dim)
        )
        nn.init.normal_(self.scale_queries, std=EMBEDDING_INIT_STD)
        self.register_buffer(
            "scale_values",
            torch.tensor(cfg.scales, dtype=torch.float32),
            persistent=True,
        )

        joint_layer = nn.TransformerEncoderLayer(
            d_model=cfg.hidden_dim,
            nhead=cfg.num_attention_heads,
            dim_feedforward=cfg.feedforward_dim,
            dropout=cfg.dropout,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.joint_encoder = nn.TransformerEncoder(
            joint_layer,
            num_layers=cfg.joint_encoder_layers,
            enable_nested_tensor=False,
        )
        self.joint_output_norm = nn.LayerNorm(cfg.hidden_dim)
        # This one module is applied to every scale-query state.  There are no
        # scale-specific heads.
        self.regression_head = nn.Sequential(
            nn.Linear(cfg.hidden_dim, cfg.regression_hidden_dim),
            nn.GELU(),
            nn.Dropout(cfg.dropout),
            nn.Linear(cfg.regression_hidden_dim, cfg.num_metrics),
        )

    def forward_features(
        self,
        weight_features: torch.Tensor,
        text_tokens: torch.Tensor,
        weight_valid_mask: Optional[torch.Tensor] = None,
        text_attention_mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """Return the contextualized scale-query states before regression."""

        cfg = self.config
        if weight_features.ndim != 3:
            raise ValueError("weight_features must be a [B,L,D] tensor")
        if text_tokens.ndim != 3:
            raise ValueError("text_tokens must be a [B,T,D] tensor")
        batch_size = weight_features.shape[0]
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
        weight = self.weight_encoder(weight_features, weight_mask)
        weight = weight + self.type_embedding.weight[self.WEIGHT_TYPE]

        text_positions = torch.arange(text_length, device=text_tokens.device)
        text = self.text_projection(text_tokens)
        text = text + self.text_position_embedding(text_positions).unsqueeze(0)
        text = text + self.type_embedding.weight[self.TEXT_TYPE]

        queries = self.scale_queries.unsqueeze(0).expand(batch_size, -1, -1)
        queries = queries + self.type_embedding.weight[self.QUERY_TYPE]
        query_mask = torch.ones(
            batch_size,
            cfg.num_scales,
            dtype=torch.bool,
            device=weight_features.device,
        )
        joint_tokens = torch.cat((queries, text, weight), dim=1)
        joint_valid = torch.cat((query_mask, text_mask, weight_mask), dim=1)
        output = self.joint_encoder(
            joint_tokens,
            src_key_padding_mask=~joint_valid,
        )
        output = self.joint_output_norm(output)
        return output[:, : cfg.num_scales]

    def forward(
        self,
        weight_features: torch.Tensor,
        text_tokens: torch.Tensor,
        weight_valid_mask: Optional[torch.Tensor] = None,
        text_attention_mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        scale_features = self.forward_features(
            weight_features=weight_features,
            text_tokens=text_tokens,
            weight_valid_mask=weight_valid_mask,
            text_attention_mask=text_attention_mask,
        )
        return self.regression_head(scale_features)

    @property
    def parameter_count(self) -> int:
        return sum(parameter.numel() for parameter in self.parameters())
