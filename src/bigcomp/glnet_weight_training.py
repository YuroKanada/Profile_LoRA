"""Training utilities for the paper-faithful, prompt-agnostic GLNet."""

import json
from dataclasses import asdict, dataclass, fields
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
from safetensors.torch import load_file, save_file

from .constants import METRICS, PROMPT_TYPES, SCALES, TARGET_SHAPE
from .data import CurveSample
from .features.lora_factors import RawLoraRepository
from .io_utils import write_json
from .models.glnet_conditioned import (
    GLNetWeightOnlyConfig,
    GLNetWeightOnlyRegressor,
)
from .prompt_training import resolve_device, seed_everything
from .targets import meaningful_target_mask
from .tracking import log_joint_curve_epoch


CHECKPOINT_SCHEMA = "bigcomp-glnet-weight-only-v1"


@dataclass(frozen=True)
class WeightOnlyGroup:
    """One LoRA and its four aligned prompt-sample positions."""

    model_id: str
    sample_indices: Tuple[int, ...]
    mean_target: Optional[np.ndarray]


@dataclass
class WeightOnlyTrainingResult:
    model: GLNetWeightOnlyRegressor
    history: List[Dict[str, float]]
    best_epoch: int
    best_validation_curve_nrmse: Optional[float]
    best_state_dict: Optional[Dict[str, torch.Tensor]]


def group_weight_only_targets(
    samples: Sequence[CurveSample], targets: Optional[np.ndarray]
) -> List[WeightOnlyGroup]:
    """Average four prompt curves into the single target used by GLNet."""

    target_array = None
    if targets is not None:
        target_array = np.asarray(targets, dtype=np.float32)
        expected = (len(samples),) + TARGET_SHAPE
        if target_array.shape != expected or not np.isfinite(target_array).all():
            raise ValueError("Expected finite targets with shape {}".format(expected))
    positions: Dict[str, Dict[str, int]] = {}
    for index, sample in enumerate(samples):
        prompt_positions = positions.setdefault(sample.model_id, {})
        if sample.prompt_type in prompt_positions:
            raise ValueError(
                "Duplicate prompt type {} for model {}".format(
                    sample.prompt_type, sample.model_id
                )
            )
        prompt_positions[sample.prompt_type] = index

    groups: List[WeightOnlyGroup] = []
    for model_id in sorted(positions):
        prompt_positions = positions[model_id]
        if set(prompt_positions) != set(PROMPT_TYPES):
            raise ValueError(
                "Model {} must have exactly prompt types {}; got {}".format(
                    model_id, PROMPT_TYPES, sorted(prompt_positions)
                )
            )
        indices = tuple(prompt_positions[name] for name in PROMPT_TYPES)
        mean_target = None
        if target_array is not None:
            mean_target = np.ascontiguousarray(
                target_array[np.asarray(indices, dtype=np.int64)].mean(axis=0),
                dtype=np.float32,
            )
        groups.append(
            WeightOnlyGroup(
                model_id=model_id,
                sample_indices=indices,
                mean_target=mean_target,
            )
        )
    if not groups:
        raise ValueError("At least one LoRA group is required")
    return groups


def mean_target_array(groups: Sequence[WeightOnlyGroup]) -> np.ndarray:
    if not groups or any(group.mean_target is None for group in groups):
        raise ValueError("Every group must contain a mean target")
    return np.stack([group.mean_target for group in groups]).astype(  # type: ignore[list-item]
        np.float64, copy=False
    )


def expand_mean_predictions(
    groups: Sequence[WeightOnlyGroup], predictions: np.ndarray, sample_count: int
) -> np.ndarray:
    """Repeat one LoRA-level prediction at its four prompt positions."""

    values = np.asarray(predictions, dtype=np.float64)
    expected = (len(groups),) + TARGET_SHAPE
    if values.shape != expected:
        raise ValueError("Expected LoRA predictions {}, got {}".format(expected, values.shape))
    expanded = np.empty((sample_count,) + TARGET_SHAPE, dtype=np.float64)
    covered = np.zeros(sample_count, dtype=bool)
    for group, prediction in zip(groups, values):
        for index in group.sample_indices:
            if index < 0 or index >= sample_count or covered[index]:
                raise ValueError("Invalid or duplicate sample index in weight-only groups")
            expanded[index] = prediction
            covered[index] = True
    if not covered.all():
        raise ValueError("Weight-only groups do not cover every prompt sample")
    return expanded


def _predict_one(
    model: GLNetWeightOnlyRegressor,
    repository: RawLoraRepository,
    model_id: str,
) -> torch.Tensor:
    return model(repository.load(model_id))


def _train_epoch(
    model: GLNetWeightOnlyRegressor,
    repository: RawLoraRepository,
    groups: Sequence[WeightOnlyGroup],
    optimizer: torch.optim.Optimizer,
    device: torch.device,
    target_mask: torch.Tensor,
    model_batch_size: int,
    gradient_clip_norm: Optional[float],
    seed: int,
) -> float:
    model.train()
    order = np.random.default_rng(seed).permutation(len(groups))
    total_loss = 0.0
    total_models = 0
    for start in range(0, len(order), model_batch_size):
        selected = order[start : start + model_batch_size]
        optimizer.zero_grad(set_to_none=True)
        losses = []
        for group_index in selected:
            group = groups[int(group_index)]
            if group.mean_target is None:
                raise ValueError("Training groups must contain targets")
            prediction = _predict_one(model, repository, group.model_id)
            target = torch.from_numpy(group.mean_target).to(device=device)
            losses.append(((prediction - target) ** 2)[target_mask].mean())
        loss = torch.stack(losses).mean()
        loss.backward()
        if gradient_clip_norm is not None:
            torch.nn.utils.clip_grad_norm_(model.parameters(), gradient_clip_norm)
        optimizer.step()
        count = len(selected)
        total_loss += float(loss.detach().cpu()) * count
        total_models += count
    return total_loss / total_models


def evaluate_weight_only_curve_nrmse(
    model: GLNetWeightOnlyRegressor,
    repository: RawLoraRepository,
    groups: Sequence[WeightOnlyGroup],
    *,
    device: str = "auto",
) -> float:
    """Evaluate against the LoRA-level four-prompt mean curves."""

    torch_device = resolve_device(device)
    model.to(torch_device)
    model.eval()
    mask = torch.from_numpy(meaningful_target_mask())
    squared_error_sum = torch.zeros(TARGET_SHAPE, dtype=torch.float64)
    with torch.inference_mode():
        for group in groups:
            if group.mean_target is None:
                raise ValueError("Evaluation groups must contain targets")
            prediction = _predict_one(model, repository, group.model_id)
            target = torch.from_numpy(group.mean_target).to(device=torch_device)
            squared_error_sum += (prediction.float() - target).square().double().cpu()
    if not groups:
        raise ValueError("Evaluation groups must not be empty")
    cell_nrmse = torch.sqrt(squared_error_sum / len(groups))
    return float(cell_nrmse[mask].mean())


def train_glnet_weight_only(
    train_groups: Sequence[WeightOnlyGroup],
    train_repository: RawLoraRepository,
    validation_groups: Optional[Sequence[WeightOnlyGroup]] = None,
    validation_repository: Optional[RawLoraRepository] = None,
    *,
    model_config: GLNetWeightOnlyConfig,
    seed: int = 42,
    model_batch_size: int = 8,
    learning_rate: float = 1e-3,
    weight_decay: float = 0.0,
    gradient_clip_norm: Optional[float] = 1.0,
    max_epochs: int = 20,
    patience: int = 5,
    early_stopping: bool = True,
    fixed_epochs: Optional[int] = None,
    device: str = "auto",
    wandb_run: Optional[Any] = None,
    best_checkpoint_callback: Optional[
        Callable[[int, GLNetWeightOnlyRegressor], None]
    ] = None,
) -> WeightOnlyTrainingResult:
    if not train_groups:
        raise ValueError("train_groups must not be empty")
    if fixed_epochs is None and validation_groups is None:
        raise ValueError("validation_groups are required unless fixed_epochs is set")
    if validation_groups is not None and validation_repository is None:
        raise ValueError("validation_repository is required with validation_groups")
    if fixed_epochs is not None and fixed_epochs <= 0:
        raise ValueError("fixed_epochs must be positive")
    if model_batch_size <= 0 or max_epochs <= 0 or patience <= 0:
        raise ValueError("batch size, max epochs, and patience must be positive")
    if learning_rate <= 0 or weight_decay < 0:
        raise ValueError("learning rate must be positive and weight decay non-negative")
    if gradient_clip_norm is not None and gradient_clip_norm <= 0:
        raise ValueError("gradient_clip_norm must be positive or None")

    seed_everything(seed)
    torch_device = resolve_device(device)
    model = GLNetWeightOnlyRegressor(model_config).to(torch_device)
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=learning_rate, weight_decay=weight_decay
    )
    target_mask = torch.from_numpy(meaningful_target_mask()).to(torch_device)
    epoch_limit = fixed_epochs if fixed_epochs is not None else max_epochs
    history: List[Dict[str, float]] = []
    best_state = None
    best_epoch = 0
    best_value = float("inf")
    epochs_without_improvement = 0

    for epoch in range(1, epoch_limit + 1):
        train_loss = _train_epoch(
            model,
            train_repository,
            train_groups,
            optimizer,
            torch_device,
            target_mask,
            model_batch_size,
            gradient_clip_norm,
            seed + epoch,
        )
        train_curve_nrmse = evaluate_weight_only_curve_nrmse(
            model, train_repository, train_groups, device=str(torch_device)
        )
        record: Dict[str, float] = {
            "epoch": float(epoch),
            "train_loss": train_loss,
            "train_curve_nrmse": train_curve_nrmse,
        }
        if validation_groups is not None:
            validation_curve_nrmse = evaluate_weight_only_curve_nrmse(
                model,
                validation_repository,  # type: ignore[arg-type]
                validation_groups,
                device=str(torch_device),
            )
            record["validation_curve_nrmse"] = validation_curve_nrmse
            if validation_curve_nrmse < best_value - 1e-10:
                best_value = validation_curve_nrmse
                best_epoch = epoch
                best_state = {
                    name: tensor.detach().cpu().clone()
                    for name, tensor in model.state_dict().items()
                }
                epochs_without_improvement = 0
                if best_checkpoint_callback is not None:
                    best_checkpoint_callback(epoch, model)
            else:
                epochs_without_improvement += 1
        else:
            best_epoch = epoch
        history.append(record)
        log_joint_curve_epoch(
            wandb_run,
            epoch=epoch,
            train_loss=train_loss,
            train_curve_nrmse=train_curve_nrmse,
            validation_curve_nrmse=record.get("validation_curve_nrmse"),
        )
        if (
            fixed_epochs is None
            and early_stopping
            and epochs_without_improvement >= patience
        ):
            break

    if fixed_epochs is None and best_state is not None:
        model.load_state_dict(best_state, strict=True)
    return WeightOnlyTrainingResult(
        model=model,
        history=history,
        best_epoch=best_epoch,
        best_validation_curve_nrmse=(
            None if best_value == float("inf") else best_value
        ),
        best_state_dict=best_state,
    )


def predict_glnet_weight_only(
    model: GLNetWeightOnlyRegressor,
    repository: RawLoraRepository,
    groups: Sequence[WeightOnlyGroup],
    *,
    device: str = "auto",
) -> np.ndarray:
    torch_device = resolve_device(device)
    model.to(torch_device)
    model.eval()
    outputs = []
    with torch.inference_mode():
        for group in groups:
            outputs.append(
                _predict_one(model, repository, group.model_id).float().cpu().numpy()
            )
    if not outputs:
        raise ValueError("Prediction groups must not be empty")
    return np.stack(outputs).reshape((len(groups),) + TARGET_SHAPE)


def _architecture_dict(config: GLNetWeightOnlyConfig) -> Dict[str, Any]:
    value = asdict(config)
    for key in ("layer_names", "output_dims", "input_dims", "scales"):
        value[key] = list(value[key])
    return value


def save_glnet_weight_only_model(
    output_dir: Path,
    model: GLNetWeightOnlyRegressor,
    *,
    training_model_count: int,
    seed: int,
    epochs: int,
) -> None:
    if min(training_model_count, epochs) <= 0:
        raise ValueError("Training model count and epochs must be positive")
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    state = {
        name: tensor.detach().cpu().contiguous()
        for name, tensor in model.state_dict().items()
    }
    temporary = output_dir / "model.safetensors.tmp"
    save_file(state, str(temporary))
    temporary.replace(output_dir / "model.safetensors")
    write_json(
        output_dir / "model_config.json",
        {
            "schema_version": CHECKPOINT_SCHEMA,
            "method": "glnet_weight_only",
            "architecture": _architecture_dict(model.config),
            "paper_architecture": "one equivariant layer; scalar/layer; Linear-LN-ReLU-Linear",
            "training_target": "four-prompt mean curve per LoRA",
            "factor_convention": "delta_W=(alpha/rank)*U@V.T",
            "missing_alpha_policy": "alpha_equals_rank",
            "target_scales": list(SCALES),
            "target_metrics": list(METRICS),
            "parameter_count": model.parameter_count,
            "training_model_count": int(training_model_count),
            "seed": int(seed),
            "epochs": int(epochs),
            "loss": "19-cell masked standardized MSE on LoRA mean curves",
        },
    )


def load_glnet_weight_only_model(
    model_dir: Path,
) -> Tuple[GLNetWeightOnlyRegressor, dict]:
    model_dir = Path(model_dir)
    with (model_dir / "model_config.json").open("r", encoding="utf-8") as handle:
        metadata = json.load(handle)
    if metadata.get("schema_version") != CHECKPOINT_SCHEMA:
        raise ValueError("Unsupported GLNet weight-only checkpoint schema")
    architecture = metadata.get("architecture")
    if not isinstance(architecture, dict):
        raise ValueError("GLNet weight-only architecture must be a JSON object")
    expected = {field.name for field in fields(GLNetWeightOnlyConfig)}
    if set(architecture) != expected:
        raise ValueError("GLNet weight-only architecture fields do not match")
    converted = dict(architecture)
    for name in ("layer_names", "output_dims", "input_dims", "scales"):
        converted[name] = tuple(converted[name])
    model = GLNetWeightOnlyRegressor(GLNetWeightOnlyConfig(**converted))
    model.load_state_dict(
        load_file(str(model_dir / "model.safetensors"), device="cpu"), strict=True
    )
    model.eval()
    return model, metadata
