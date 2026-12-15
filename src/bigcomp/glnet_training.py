"""Training and checkpoint utilities for the raw-factor GLNet baseline."""

import json
from collections import deque
from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import asdict, dataclass, fields
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
from safetensors.torch import load_file, save_file

from .constants import METRICS, PROMPT_TYPES, SCALES, TARGET_SHAPE
from .data import CurveSample
from .features.lora_factors import RawLoraRepository
from .io_utils import write_json
from .models.glnet_conditioned import (
    GLNetConditionedConfig,
    GLNetConditionedRegressor,
)
from .prompt_training import resolve_device, seed_everything
from .targets import meaningful_target_mask
from .tracking import log_joint_curve_epoch


CHECKPOINT_SCHEMA = "bigcomp-glnet-conditioned-v1"


@dataclass(frozen=True)
class LoraPromptGroup:
    """The prompt samples belonging to one LoRA, in original-array positions."""

    model_id: str
    sample_indices: Tuple[int, ...]
    prompt_features: np.ndarray
    targets: Optional[np.ndarray]


@dataclass
class GLNetTrainingResult:
    model: GLNetConditionedRegressor
    history: List[Dict[str, float]]
    best_epoch: int
    best_validation_curve_nrmse: Optional[float]
    best_state_dict: Optional[Dict[str, torch.Tensor]]


def group_lora_samples(
    samples: Sequence[CurveSample],
    prompt_features: np.ndarray,
    targets: Optional[np.ndarray],
) -> List[LoraPromptGroup]:
    """Group aligned sample arrays so each raw LoRA is loaded only once."""

    features = np.asarray(prompt_features)
    if features.ndim != 2 or features.shape != (len(samples), 768):
        raise ValueError(
            "Expected prompt_features shape ({}, 768), got {}".format(
                len(samples), tuple(features.shape)
            )
        )
    if features.dtype != np.float32:
        features = features.astype(np.float32)
    if not np.isfinite(features).all():
        raise ValueError("prompt_features must be finite")
    target_array = None
    if targets is not None:
        target_array = np.asarray(targets, dtype=np.float32)
        expected = (len(samples),) + TARGET_SHAPE
        if target_array.shape != expected or not np.isfinite(target_array).all():
            raise ValueError("Expected finite targets with shape {}".format(expected))

    positions: Dict[str, List[int]] = {}
    for index, sample in enumerate(samples):
        positions.setdefault(sample.model_id, []).append(index)

    groups: List[LoraPromptGroup] = []
    for model_id in sorted(positions):
        indices = positions[model_id]
        prompt_to_index: Dict[str, int] = {}
        for index in indices:
            prompt_type = samples[index].prompt_type
            if prompt_type in prompt_to_index:
                raise ValueError(
                    "Duplicate prompt type {} for model {}".format(prompt_type, model_id)
                )
            prompt_to_index[prompt_type] = index
        if set(prompt_to_index) != set(PROMPT_TYPES):
            raise ValueError(
                "Model {} must have exactly prompt types {}; got {}".format(
                    model_id, PROMPT_TYPES, sorted(prompt_to_index)
                )
            )
        ordered = tuple(prompt_to_index[name] for name in PROMPT_TYPES)
        index_array = np.asarray(ordered, dtype=np.int64)
        groups.append(
            LoraPromptGroup(
                model_id=model_id,
                sample_indices=ordered,
                prompt_features=np.ascontiguousarray(features[index_array]),
                targets=(
                    None
                    if target_array is None
                    else np.ascontiguousarray(target_array[index_array])
                ),
            )
        )
    if not groups:
        raise ValueError("At least one LoRA group is required")
    return groups


def _group_prediction(
    model: GLNetConditionedRegressor,
    repository: RawLoraRepository,
    group: LoraPromptGroup,
    device: torch.device,
) -> torch.Tensor:
    factors = repository.load(group.model_id)
    return _factors_prediction(model, factors, group, device)


def _factors_prediction(
    model: GLNetConditionedRegressor,
    factors,
    group: LoraPromptGroup,
    device: torch.device,
) -> torch.Tensor:
    features = torch.from_numpy(group.prompt_features).to(device=device)
    return model(factors, features)


def _prefetched_group_factors(
    repository: RawLoraRepository,
    groups: Sequence[LoraPromptGroup],
    prefetch: int,
):
    """Yield ordered groups while loading a small future window in parallel."""

    if prefetch <= 0:
        for group in groups:
            yield group, repository.load(group.model_id)
        return
    iterator = iter(groups)
    pending = deque()
    with ThreadPoolExecutor(max_workers=min(4, prefetch)) as executor:
        for _ in range(prefetch):
            try:
                group = next(iterator)
            except StopIteration:
                break
            pending.append((group, executor.submit(repository.load, group.model_id)))
        while pending:
            group, future = pending.popleft()
            yield group, future.result()
            try:
                next_group = next(iterator)
            except StopIteration:
                continue
            pending.append(
                (next_group, executor.submit(repository.load, next_group.model_id))
            )


def _masked_group_loss(
    prediction: torch.Tensor, target: torch.Tensor, mask: torch.Tensor
) -> torch.Tensor:
    return ((prediction - target) ** 2)[:, mask].mean()


def _train_epoch(
    model: GLNetConditionedRegressor,
    repository: RawLoraRepository,
    groups: Sequence[LoraPromptGroup],
    optimizer: torch.optim.Optimizer,
    device: torch.device,
    target_mask: torch.Tensor,
    model_batch_size: int,
    gradient_clip_norm: Optional[float],
    seed: int,
    factor_prefetch: int,
) -> float:
    model.train()
    order = np.random.default_rng(seed).permutation(len(groups))
    total_loss = 0.0
    total_samples = 0
    ordered_groups = [groups[int(index)] for index in order]
    stream = iter(_prefetched_group_factors(repository, ordered_groups, factor_prefetch))
    for start in range(0, len(order), model_batch_size):
        selected = []
        for _ in range(min(model_batch_size, len(order) - start)):
            selected.append(next(stream))
        optimizer.zero_grad(set_to_none=True)
        loss_sums = []
        sample_counts = []
        for group, factors in selected:
            if group.targets is None:
                raise ValueError("Training groups must contain targets")
            prediction = _factors_prediction(model, factors, group, device)
            target = torch.from_numpy(group.targets).to(device=device)
            loss = _masked_group_loss(prediction, target, target_mask)
            loss_sums.append(loss * len(group.sample_indices))
            sample_counts.append(len(group.sample_indices))
        batch_samples = sum(sample_counts)
        batch_loss = torch.stack(loss_sums).sum() / batch_samples
        batch_loss.backward()
        if gradient_clip_norm is not None:
            torch.nn.utils.clip_grad_norm_(model.parameters(), gradient_clip_norm)
        optimizer.step()
        total_loss += float(batch_loss.detach().cpu()) * batch_samples
        total_samples += batch_samples
    return total_loss / total_samples


def evaluate_curve_nrmse(
    model: GLNetConditionedRegressor,
    repository: RawLoraRepository,
    groups: Sequence[LoraPromptGroup],
    *,
    device: str = "auto",
) -> float:
    """Compute meaningful macro-cell NRMSE in standardized target space."""

    torch_device = resolve_device(device)
    model.to(torch_device)
    model.eval()
    mask = torch.from_numpy(meaningful_target_mask())
    squared_error_sum = torch.zeros(TARGET_SHAPE, dtype=torch.float64)
    sample_count = 0
    with torch.inference_mode():
        for group in groups:
            if group.targets is None:
                raise ValueError("Curve evaluation groups must contain targets")
            prediction = _group_prediction(model, repository, group, torch_device)
            target = torch.from_numpy(group.targets).to(device=torch_device)
            squared_error_sum += (
                (prediction.float() - target).square().sum(dim=0).double().cpu()
            )
            sample_count += len(group.sample_indices)
    if sample_count == 0:
        raise ValueError("Evaluation groups must not be empty")
    cell_nrmse = torch.sqrt(squared_error_sum / sample_count)
    return float(cell_nrmse[mask].mean())


def train_glnet_conditioned(
    train_groups: Sequence[LoraPromptGroup],
    train_repository: RawLoraRepository,
    validation_groups: Optional[Sequence[LoraPromptGroup]] = None,
    validation_repository: Optional[RawLoraRepository] = None,
    *,
    model_config: GLNetConditionedConfig,
    seed: int = 42,
    model_batch_size: int = 4,
    learning_rate: float = 1e-3,
    weight_decay: float = 0.0,
    gradient_clip_norm: Optional[float] = 1.0,
    max_epochs: int = 100,
    patience: int = 20,
    early_stopping: bool = True,
    fixed_epochs: Optional[int] = None,
    device: str = "auto",
    wandb_run: Optional[Any] = None,
    evaluate_train_curve_every_epoch: bool = True,
    factor_prefetch: int = 0,
) -> GLNetTrainingResult:
    """Train GLNet with LoRA-level batching and validation checkpointing."""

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
    if factor_prefetch < 0:
        raise ValueError("factor_prefetch must be non-negative")

    seed_everything(seed)
    torch_device = resolve_device(device)
    model = GLNetConditionedRegressor(model_config).to(torch_device)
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
            factor_prefetch,
        )
        train_curve_nrmse = (
            evaluate_curve_nrmse(
                model, train_repository, train_groups, device=str(torch_device)
            )
            if evaluate_train_curve_every_epoch or epoch == epoch_limit
            else None
        )
        record: Dict[str, float] = {
            "epoch": float(epoch),
            "train_loss": train_loss,
        }
        if train_curve_nrmse is not None:
            record["train_curve_nrmse"] = train_curve_nrmse
        if validation_groups is not None:
            validation_curve_nrmse = evaluate_curve_nrmse(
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

    if fixed_epochs is None and early_stopping and best_state is not None:
        model.load_state_dict(best_state, strict=True)
    return GLNetTrainingResult(
        model=model,
        history=history,
        best_epoch=best_epoch,
        best_validation_curve_nrmse=(
            None if best_value == float("inf") else best_value
        ),
        best_state_dict=best_state,
    )


def predict_glnet_conditioned(
    model: GLNetConditionedRegressor,
    repository: RawLoraRepository,
    groups: Sequence[LoraPromptGroup],
    *,
    sample_count: int,
    device: str = "auto",
) -> np.ndarray:
    """Predict standardized curves and restore the original sample order."""

    torch_device = resolve_device(device)
    model.to(torch_device)
    model.eval()
    output = np.empty((sample_count,) + TARGET_SHAPE, dtype=np.float32)
    covered = np.zeros(sample_count, dtype=bool)
    with torch.inference_mode():
        for group in groups:
            prediction = _group_prediction(model, repository, group, torch_device)
            values = prediction.float().cpu().numpy()
            for row, sample_index in enumerate(group.sample_indices):
                if sample_index < 0 or sample_index >= sample_count or covered[sample_index]:
                    raise ValueError("Invalid or duplicate grouped sample index")
                output[sample_index] = values[row]
                covered[sample_index] = True
    if not covered.all():
        raise ValueError("Grouped samples do not cover every requested sample")
    return output


def _architecture_dict(config: GLNetConditionedConfig) -> Dict[str, Any]:
    value = asdict(config)
    for key in (
        "layer_names",
        "output_dims",
        "input_dims",
        "conditioned_hidden_dims",
        "scales",
    ):
        value[key] = list(value[key])
    return value


def save_glnet_model(
    output_dir: Path,
    model: GLNetConditionedRegressor,
    *,
    training_sample_count: int,
    training_model_count: int,
    seed: int,
    epochs: int,
) -> None:
    if min(training_sample_count, training_model_count, epochs) <= 0:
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
            "method": "glnet_conditioned",
            "architecture": _architecture_dict(model.config),
            "factor_convention": "delta_W=(alpha/rank)*U@V.T",
            "missing_alpha_policy": "alpha_equals_rank",
            "raw_factor_input": True,
            "target_scales": list(SCALES),
            "target_metrics": list(METRICS),
            "parameter_count": model.parameter_count,
            "training_sample_count": int(training_sample_count),
            "training_model_count": int(training_model_count),
            "seed": int(seed),
            "epochs": int(epochs),
            "loss": "19-cell masked standardized MSE",
            "excluded_loss_cell": {
                "scale": 0.0,
                "metric": "dinov3_effect_to_scale0",
                "reason": "structural zero",
            },
        },
    )


def load_glnet_model(model_dir: Path) -> Tuple[GLNetConditionedRegressor, dict]:
    model_dir = Path(model_dir)
    with (model_dir / "model_config.json").open("r", encoding="utf-8") as handle:
        metadata = json.load(handle)
    if metadata.get("schema_version") != CHECKPOINT_SCHEMA:
        raise ValueError("Unsupported GLNet checkpoint schema")
    architecture = metadata.get("architecture")
    if not isinstance(architecture, dict):
        raise ValueError("GLNet architecture must be a JSON object")
    expected = {field.name for field in fields(GLNetConditionedConfig)}
    if set(architecture) != expected:
        raise ValueError("GLNet architecture fields do not match the checkpoint schema")
    converted = dict(architecture)
    for name in (
        "layer_names",
        "output_dims",
        "input_dims",
        "conditioned_hidden_dims",
        "scales",
    ):
        converted[name] = tuple(converted[name])
    config = GLNetConditionedConfig(**converted)
    model = GLNetConditionedRegressor(config)
    state = load_file(str(model_dir / "model.safetensors"), device="cpu")
    model.load_state_dict(state, strict=True)
    model.eval()
    return model, metadata
