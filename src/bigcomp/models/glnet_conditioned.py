"""GLNet-conditioned regression on raw LoRA factors.

This module adapts the CLIP-score GLNet configuration from *Learning on
LoRAs* to BigComp's prompt- and scale-conditioned curve prediction task.  The
paper's CLIP experiment takes the mean of each compressed invariant matrix.
With one equivariant layer it can be evaluated without materializing that
hidden-by-hidden matrix::

mean((Phi @ U) @ (Psi @ V).T)
      = mean(Phi @ U, dim=0) dot mean(Psi @ V, dim=0)

The factorized equality avoids materializing the hidden-by-hidden product, but
``Phi`` and ``Psi`` retain all 16 rows used by the official CLIP experiment so
its parameterization and optimization dynamics are not collapsed.  This is
GL(r)-invariant for every rank and preserves the exact ``alpha / rank`` scale.
"""

from dataclasses import dataclass
from collections import defaultdict
from typing import Dict, List, Optional, Sequence, Tuple, Union

import torch
from torch import nn

from ..constants import METRICS, SCALES


FactorPair = Tuple[torch.Tensor, torch.Tensor, float]


@dataclass(frozen=True)
class GLNetConditionedConfig:
    """Architecture configuration for :class:`GLNetConditionedRegressor`."""

    layer_names: Tuple[str, ...]
    output_dims: Tuple[int, ...]
    input_dims: Tuple[int, ...]
    text_input_dim: int = 768
    equivariant_hidden_dim: int = 16
    invariant_hidden_dim: int = 64
    conditioned_hidden_dims: Tuple[int, int] = (256, 128)
    scales: Tuple[float, ...] = SCALES
    num_metrics: int = len(METRICS)
    dropout: float = 0.1

    def __post_init__(self) -> None:
        layer_count = len(self.layer_names)
        if layer_count == 0:
            raise ValueError("GLNet needs at least one LoRA layer")
        if len(self.output_dims) != layer_count or len(self.input_dims) != layer_count:
            raise ValueError("layer_names, output_dims, and input_dims must align")
        if len(set(self.layer_names)) != layer_count:
            raise ValueError("layer_names must be unique")
        if any(value <= 0 for value in self.output_dims + self.input_dims):
            raise ValueError("All raw LoRA factor dimensions must be positive")
        if (
            self.text_input_dim <= 0
            or self.equivariant_hidden_dim <= 0
            or self.invariant_hidden_dim <= 0
        ):
            raise ValueError("Text and hidden dimensions must be positive")
        if len(self.conditioned_hidden_dims) != 2 or any(
            value <= 0 for value in self.conditioned_hidden_dims
        ):
            raise ValueError("conditioned_hidden_dims must contain two positive values")
        if not self.scales or len(set(self.scales)) != len(self.scales):
            raise ValueError("scales must be non-empty and unique")
        if self.num_metrics <= 0:
            raise ValueError("num_metrics must be positive")
        if not 0.0 <= self.dropout < 1.0:
            raise ValueError("dropout must be in [0, 1)")

    @property
    def num_layers(self) -> int:
        return len(self.layer_names)

    @property
    def num_scales(self) -> int:
        return len(self.scales)


@dataclass(frozen=True)
class GLNetWeightOnlyConfig:
    """Configuration matching the paper's one-layer CLIP-score GLNet."""

    layer_names: Tuple[str, ...]
    output_dims: Tuple[int, ...]
    input_dims: Tuple[int, ...]
    equivariant_hidden_dim: int = 16
    invariant_hidden_dim: int = 64
    scales: Tuple[float, ...] = SCALES
    num_metrics: int = len(METRICS)

    def __post_init__(self) -> None:
        layer_count = len(self.layer_names)
        if layer_count == 0:
            raise ValueError("GLNet needs at least one LoRA layer")
        if len(self.output_dims) != layer_count or len(self.input_dims) != layer_count:
            raise ValueError("layer_names, output_dims, and input_dims must align")
        if len(set(self.layer_names)) != layer_count:
            raise ValueError("layer_names must be unique")
        if any(value <= 0 for value in self.output_dims + self.input_dims):
            raise ValueError("All raw LoRA factor dimensions must be positive")
        if self.equivariant_hidden_dim <= 0 or self.invariant_hidden_dim <= 0:
            raise ValueError("GLNet hidden dimensions must be positive")
        if not self.scales or len(set(self.scales)) != len(self.scales):
            raise ValueError("scales must be non-empty and unique")
        if self.num_metrics <= 0:
            raise ValueError("num_metrics must be positive")

    @property
    def num_layers(self) -> int:
        return len(self.layer_names)

    @property
    def num_scales(self) -> int:
        return len(self.scales)


class GLInvariantLayerScalars(nn.Module):
    """Map raw variable-rank LoRA factors to one invariant scalar per layer.

    A factor entry is ``(U, V, alpha_over_rank)`` with shapes ``[n, r]`` and
    ``[m, r]``.  Each side is mapped to the official equivariant hidden width,
    then its invariant product is mean-pooled. Missing layers are represented
    by ``None`` and produce zero, identical to an absent update.
    """

    def __init__(
        self, config: Union[GLNetConditionedConfig, GLNetWeightOnlyConfig]
    ) -> None:
        super().__init__()
        self.config = config
        self.left_transforms = nn.ParameterList(
            [
                nn.Parameter(torch.empty(config.equivariant_hidden_dim, size))
                for size in config.output_dims
            ]
        )
        self.right_transforms = nn.ParameterList(
            [
                nn.Parameter(torch.empty(config.equivariant_hidden_dim, size))
                for size in config.input_dims
            ]
        )
        self.reset_parameters()

    def reset_parameters(self) -> None:
        for parameter in self.left_transforms:
            nn.init.normal_(parameter, mean=0.0, std=parameter.shape[1] ** -0.5)
        for parameter in self.right_transforms:
            nn.init.normal_(parameter, mean=0.0, std=parameter.shape[1] ** -0.5)

    def forward(self, factors: Sequence[Optional[FactorPair]]) -> torch.Tensor:
        if len(factors) != self.config.num_layers:
            raise ValueError(
                "Expected {} raw LoRA layers, got {}".format(
                    self.config.num_layers, len(factors)
                )
            )
        groups: Dict[Tuple[int, int, int], List[int]] = defaultdict(list)
        for index, factor in enumerate(factors):
            if factor is None:
                continue
            u, v, alpha_over_rank = factor
            if u.ndim != 2:
                raise ValueError(
                    "Layer {} expected a two-dimensional U, got {}".format(
                        self.config.layer_names[index],
                        tuple(u.shape),
                    )
                )
            rank = int(u.shape[1])
            expected_u = (self.config.output_dims[index], rank)
            expected_v = (self.config.input_dims[index], rank)
            if tuple(u.shape) != expected_u:
                raise ValueError(
                    "Layer {} expected U shape [{}, r], got {}".format(
                        self.config.layer_names[index],
                        self.config.output_dims[index],
                        tuple(u.shape),
                    )
                )
            if v.ndim != 2 or tuple(v.shape) != expected_v:
                raise ValueError(
                    "Layer {} expected V shape [{}, {}], got {}".format(
                        self.config.layer_names[index],
                        self.config.input_dims[index],
                        rank,
                        tuple(v.shape),
                    )
                )
            if rank <= 0 or not torch.isfinite(
                torch.as_tensor(alpha_over_rank, dtype=torch.float32)
            ):
                raise ValueError(
                    "Layer {} has an invalid rank or alpha/r".format(
                        self.config.layer_names[index]
                    )
                )
            groups[(u.shape[0], v.shape[0], rank)].append(index)

        # Most SD1.5 LoRA layers share only a handful of outer shapes.  Grouping
        # them makes this exactly the same calculation with a few batched
        # einsums instead of hundreds of tiny GPU kernels.
        computed: Dict[int, torch.Tensor] = {}
        device = self.left_transforms[0].device
        dtype = self.left_transforms[0].dtype
        for indices in groups.values():
            left = torch.stack([self.left_transforms[index] for index in indices])
            right = torch.stack([self.right_transforms[index] for index in indices])
            u_batch = torch.stack([factors[index][0] for index in indices]).to(  # type: ignore[index]
                device=device, dtype=dtype
            )
            v_batch = torch.stack([factors[index][1] for index in indices]).to(  # type: ignore[index]
                device=device, dtype=dtype
            )
            scales = torch.as_tensor(
                [float(factors[index][2]) for index in indices],  # type: ignore[index]
                device=device,
                dtype=dtype,
            )
            left_rank = torch.einsum("lhn,lnr->lhr", left, u_batch).mean(dim=1)
            right_rank = torch.einsum("lhm,lmr->lhr", right, v_batch).mean(dim=1)
            batch_values = (left_rank * right_rank).sum(dim=1) * scales
            for row, index in enumerate(indices):
                computed[index] = batch_values[row]

        zero = self.left_transforms[0].new_zeros(())
        return torch.stack(
            [computed.get(index, zero) for index in range(self.config.num_layers)]
        )


class GLNetConditionedRegressor(nn.Module):
    """Prompt/scale-conditioned GLNet baseline with a shared regression head."""

    def __init__(self, config: GLNetConditionedConfig) -> None:
        super().__init__()
        self.config = config
        self.invariant_scalars = GLInvariantLayerScalars(config)
        self.invariant_head = nn.Sequential(
            nn.Linear(config.num_layers, config.invariant_hidden_dim),
            nn.LayerNorm(config.invariant_hidden_dim),
            nn.ReLU(),
        )
        first_hidden, second_hidden = config.conditioned_hidden_dims
        conditioned_input_dim = (
            config.invariant_hidden_dim + config.text_input_dim + 1
        )
        self.regression_head = nn.Sequential(
            nn.Linear(conditioned_input_dim, first_hidden),
            nn.GELU(),
            nn.Dropout(config.dropout),
            nn.Linear(first_hidden, second_hidden),
            nn.GELU(),
            nn.Dropout(config.dropout),
            nn.Linear(second_hidden, config.num_metrics),
        )
        scale_values = torch.tensor(config.scales, dtype=torch.float32)
        maximum = float(scale_values.abs().max())
        if maximum > 0.0:
            scale_values = scale_values / maximum
        self.register_buffer("normalized_scale_values", scale_values, persistent=True)

    def encode_lora(self, factors: Sequence[Optional[FactorPair]]) -> torch.Tensor:
        """Return the task-specific GLNet embedding for one LoRA."""

        scalars = self.invariant_scalars(factors)
        return self.invariant_head(scalars.unsqueeze(0)).squeeze(0)

    def forward(
        self,
        factors: Sequence[Optional[FactorPair]],
        prompt_features: torch.Tensor,
    ) -> torch.Tensor:
        """Predict standardized curves with shape ``[prompt, scale, metric]``."""

        if prompt_features.ndim != 2:
            raise ValueError("prompt_features must have shape [P, text_input_dim]")
        if prompt_features.shape[1] != self.config.text_input_dim:
            raise ValueError(
                "Expected prompt dimension {}, got {}".format(
                    self.config.text_input_dim, prompt_features.shape[1]
                )
            )
        embedding = self.encode_lora(factors)
        prompt_count = prompt_features.shape[0]
        scale_count = self.config.num_scales
        weight_features = embedding.view(1, 1, -1).expand(
            prompt_count, scale_count, -1
        )
        text_features = prompt_features.unsqueeze(1).expand(-1, scale_count, -1)
        scale_features = self.normalized_scale_values.view(1, scale_count, 1).expand(
            prompt_count, -1, -1
        )
        conditioned = torch.cat(
            (weight_features, text_features, scale_features), dim=-1
        )
        return self.regression_head(conditioned)

    @property
    def parameter_count(self) -> int:
        return sum(parameter.numel() for parameter in self.parameters())


class GLNetWeightOnlyRegressor(nn.Module):
    """Paper-faithful GLNet head predicting one mean curve per LoRA.

    The original CLIP-score experiment uses one equivariant layer, mean-pools
    each invariant product to one scalar per input layer, and applies
    ``Linear -> LayerNorm -> ReLU -> Linear``.  Only the last output width is
    changed here, from one score to BigComp's 20 curve cells.
    """

    def __init__(self, config: GLNetWeightOnlyConfig) -> None:
        super().__init__()
        self.config = config
        self.invariant_scalars = GLInvariantLayerScalars(config)
        self.invariant_head = nn.Sequential(
            nn.Linear(config.num_layers, config.invariant_hidden_dim),
            nn.LayerNorm(config.invariant_hidden_dim),
            nn.ReLU(),
            nn.Linear(
                config.invariant_hidden_dim,
                config.num_scales * config.num_metrics,
            ),
        )

    def forward(
        self, factors: Sequence[Optional[FactorPair]]
    ) -> torch.Tensor:
        scalars = self.invariant_scalars(factors)
        output = self.invariant_head(scalars.unsqueeze(0)).squeeze(0)
        return output.reshape(self.config.num_scales, self.config.num_metrics)

    @property
    def parameter_count(self) -> int:
        return sum(parameter.numel() for parameter in self.parameters())
