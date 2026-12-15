"""Checkpoint helpers for the staged cross-attention residual model.

The generic minibatch/training loop in :mod:`bigcomp.joint_training` is also
used by this model because both expose the same token-input/curve-output
protocol.  Checkpoints remain separate and carry their own strict schema.
"""

import json
from dataclasses import asdict, fields
from pathlib import Path
from typing import Any, Dict, Optional, Tuple

import torch
from safetensors.torch import load_file, save_file

from .constants import METRICS, SCALES
from .io_utils import write_json
from .models.cross_residual_transformer import (
    CrossResidualTransformerConfig,
    CrossResidualTransformerRegressor,
)


CHECKPOINT_SCHEMA = "bigcomp-cross-residual-transformer-v1"


def _architecture_dict(config: CrossResidualTransformerConfig) -> Dict[str, Any]:
    value = asdict(config)
    value["scales"] = list(config.scales)
    return value


def save_cross_residual_model(
    output_dir: Path,
    model: CrossResidualTransformerRegressor,
    *,
    training_sample_count: int,
    training_model_count: int,
    seed: int,
    epochs: int,
) -> None:
    """Save a portable residual-branch checkpoint with its architecture."""

    if training_sample_count <= 0 or training_model_count <= 0 or epochs <= 0:
        raise ValueError("Training counts and epochs must be positive")
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    state = {
        name: tensor.detach().cpu().contiguous()
        for name, tensor in model.state_dict().items()
    }
    save_file(state, str(output_dir / "model.safetensors"))
    write_json(
        output_dir / "model_config.json",
        {
            "schema_version": CHECKPOINT_SCHEMA,
            "method": "cross_residual_transformer",
            "architecture": _architecture_dict(model.config),
            "target_scales": list(SCALES),
            "target_metrics": list(METRICS),
            "parameter_count": model.parameter_count,
            "training_sample_count": int(training_sample_count),
            "training_model_count": int(training_model_count),
            "seed": int(seed),
            "epochs": int(epochs),
            "loss": "19-cell masked standardized MSE on final prediction",
            "excluded_loss_cell": {
                "scale": 0.0,
                "metric": "dinov3_effect_to_scale0",
                "reason": "structural zero",
            },
        },
    )


def _config_from_architecture(value: Any) -> CrossResidualTransformerConfig:
    if not isinstance(value, dict):
        raise ValueError("Cross residual architecture must be a JSON object")
    expected_keys = {field.name for field in fields(CrossResidualTransformerConfig)}
    actual_keys = set(value)
    if actual_keys != expected_keys:
        raise ValueError(
            "Cross residual architecture keys differ: missing={}, unexpected={}".format(
                sorted(expected_keys - actual_keys), sorted(actual_keys - expected_keys)
            )
        )
    integer_fields = expected_keys - {"scales", "dropout"}
    for name in integer_fields:
        if isinstance(value[name], bool) or not isinstance(value[name], int):
            raise ValueError("Architecture field {} must be an integer".format(name))
    if isinstance(value["dropout"], bool) or not isinstance(
        value["dropout"], (int, float)
    ):
        raise ValueError("Architecture field dropout must be numeric")
    scales = value["scales"]
    if not isinstance(scales, list) or not all(
        not isinstance(item, bool) and isinstance(item, (int, float))
        for item in scales
    ):
        raise ValueError("Architecture field scales must be a numeric list")
    kwargs = dict(value)
    kwargs["scales"] = tuple(float(item) for item in scales)
    kwargs["dropout"] = float(kwargs["dropout"])
    try:
        config = CrossResidualTransformerConfig(**kwargs)
    except (TypeError, ValueError) as exc:
        raise ValueError("Invalid cross residual architecture: {}".format(exc)) from exc
    if _architecture_dict(config) != value:
        raise ValueError("Cross residual architecture was not serialized canonically")
    return config


def load_cross_residual_model(
    model_dir: Path,
    *,
    expected_config: Optional[CrossResidualTransformerConfig] = None,
) -> Tuple[CrossResidualTransformerRegressor, dict]:
    """Load a cross-residual checkpoint with strict schema/state validation."""

    model_dir = Path(model_dir)
    with (model_dir / "model_config.json").open("r", encoding="utf-8") as handle:
        metadata = json.load(handle)
    if not isinstance(metadata, dict):
        raise ValueError("Cross residual model_config.json must contain an object")
    if metadata.get("schema_version") != CHECKPOINT_SCHEMA:
        raise ValueError("Unsupported cross residual model schema in {}".format(model_dir))
    if metadata.get("method") != "cross_residual_transformer":
        raise ValueError("Unexpected method in cross residual checkpoint")
    if metadata.get("target_scales") != list(SCALES):
        raise ValueError("Checkpoint target scale ordering does not match this package")
    if metadata.get("target_metrics") != list(METRICS):
        raise ValueError("Checkpoint target metric ordering does not match this package")
    config = _config_from_architecture(metadata.get("architecture"))
    if tuple(config.scales) != SCALES or config.num_metrics != len(METRICS):
        raise ValueError("Checkpoint architecture does not implement the target grid")
    if expected_config is not None and config != expected_config:
        raise ValueError("Checkpoint architecture does not match expected_config")

    model = CrossResidualTransformerRegressor(config)
    if metadata.get("parameter_count") != model.parameter_count:
        raise ValueError("Checkpoint parameter_count does not match its architecture")
    state = load_file(str(model_dir / "model.safetensors"), device="cpu")
    try:
        model.load_state_dict(state, strict=True)
    except RuntimeError as exc:
        raise ValueError("Checkpoint state does not match its architecture") from exc
    if not torch.equal(
        model.scale_values,
        torch.tensor(config.scales, dtype=model.scale_values.dtype),
    ):
        raise ValueError("Checkpoint scale query ordering does not match architecture")
    model.eval()
    return model, metadata
