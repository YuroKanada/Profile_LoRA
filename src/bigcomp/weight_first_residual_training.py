"""Training and checkpoint utilities for the weight-first residual model."""

import json
from contextlib import nullcontext
from dataclasses import MISSING, asdict, dataclass, fields
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch
from safetensors.torch import load_file, save_file
from torch.utils.data import DataLoader

from .constants import METRICS, SCALES, TARGET_SHAPE
from .io_utils import write_json
from .joint_training import AMP_MODES, IndexedJointDataset, resolve_amp_mode
from .models.layerwise_weight_only import (
    LayerWiseWeightOnlyConfig,
    LayerWiseWeightOnlyRegressor,
)
from .models.weight_first_residual import (
    WeightFirstResidualConfig,
    WeightFirstResidualRegressor,
)
from .prompt_training import resolve_device, seed_everything
from .targets import meaningful_target_mask
from .tracking import log_joint_curve_epoch


CHECKPOINT_SCHEMA = "bigcomp-weight-first-residual-v1"



class WeightFirstResidualDataset(IndexedJointDataset):
    """Prompt samples with both true-residual and final standardized targets."""

    def __init__(self, *args, final_targets: np.ndarray, **kwargs) -> None:
        super().__init__(*args, **kwargs)
        values = np.asarray(final_targets)
        expected = (len(self),) + TARGET_SHAPE
        if values.shape != expected or not np.isfinite(values).all():
            raise ValueError("Expected finite final_targets {}".format(expected))
        self.final_targets = torch.from_numpy(
            np.asarray(values, dtype=np.float32)
        )

    def __getitem__(self, index: int) -> Dict[str, torch.Tensor]:
        item = super().__getitem__(index)
        item["final_targets"] = self.final_targets[index]
        return item


@dataclass
class WeightFirstTrainingResult:
    model: WeightFirstResidualRegressor
    history: List[Dict[str, float]]
    best_epoch: int
    best_validation_curve_nrmse: Optional[float]
    best_state_dict: Optional[Dict[str, torch.Tensor]]
    amp_mode: str


def _autocast_context(mode: str):
    if mode == "none":
        return nullcontext()
    dtype = torch.float16 if mode == "float16" else torch.bfloat16
    return torch.autocast(device_type="cuda", dtype=dtype)


def _loader(
    data: WeightFirstResidualDataset,
    batch_size: int,
    shuffle: bool,
    seed: int,
    pin_memory: bool,
) -> DataLoader:
    generator = torch.Generator()
    generator.manual_seed(seed)
    return DataLoader(
        data,
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=0,
        generator=generator,
        pin_memory=pin_memory,
        drop_last=False,
    )


def _batch_to_device(batch, device: torch.device):
    weights = batch["weight_features"].to(
        device=device, dtype=torch.float32, non_blocking=True
    )
    text = batch["text_tokens"].to(
        device=device, dtype=torch.float32, non_blocking=True
    )
    weight_mask = batch["weight_valid_mask"].to(
        device=device, dtype=torch.bool, non_blocking=True
    )
    text_mask = batch["text_attention_mask"].to(
        device=device, dtype=torch.bool, non_blocking=True
    )
    last_valid = int(text_mask.any(dim=0).nonzero()[-1].item()) + 1
    return weights, text[:, :last_valid], weight_mask, text_mask[:, :last_valid]


def _joint_loss_components(
    base: torch.Tensor,
    residual: torch.Tensor,
    final_targets: torch.Tensor,
    residual_targets: torch.Tensor,
    target_mask: torch.Tensor,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Return final, base, and semantic-residual standardized MSE losses."""

    base_targets = final_targets - residual_targets
    final_loss = (((base + residual) - final_targets) ** 2)[:, target_mask].mean()
    base_loss = ((base - base_targets) ** 2)[:, target_mask].mean()
    residual_loss = ((residual - residual_targets) ** 2)[:, target_mask].mean()
    return final_loss, base_loss, residual_loss


def _run_joint_epoch(
    model: WeightFirstResidualRegressor,
    loader: DataLoader,
    device: torch.device,
    target_mask: torch.Tensor,
    amp_mode: str,
    optimizer: Optional[torch.optim.Optimizer],
    gradient_clip_norm: Optional[float],
    gradient_accumulation_steps: int,
    lambda_final: float,
    lambda_base: float,
    lambda_residual: float,
) -> Dict[str, float]:
    training = optimizer is not None
    model.train(training)
    totals = {"total": 0.0, "final": 0.0, "base": 0.0, "residual": 0.0}
    total_examples = 0
    accumulated_batches = 0
    accumulated_examples = 0
    context = torch.enable_grad() if training else torch.inference_mode()
    if training:
        optimizer.zero_grad(set_to_none=True)
    with context:
        for batch_index, batch in enumerate(loader):
            weights, text, weight_mask, text_mask = _batch_to_device(batch, device)
            residual_targets = batch["targets"].to(
                device=device, dtype=torch.float32, non_blocking=True
            )
            final_targets = batch["final_targets"].to(
                device=device, dtype=torch.float32, non_blocking=True
            )
            with _autocast_context(amp_mode):
                base, residual = model.forward_components(
                    weights, text, weight_mask, text_mask
                )
                final_loss, base_loss, residual_loss = _joint_loss_components(
                    base,
                    residual,
                    final_targets,
                    residual_targets,
                    target_mask,
                )
                total_loss = (
                    lambda_final * final_loss
                    + lambda_base * base_loss
                    + lambda_residual * residual_loss
                )
            count = int(weights.shape[0])
            if training:
                (total_loss * count).backward()
                accumulated_batches += 1
                accumulated_examples += count
                is_last = batch_index + 1 == len(loader)
                if accumulated_batches == gradient_accumulation_steps or is_last:
                    for parameter in model.parameters():
                        if parameter.grad is not None:
                            parameter.grad.div_(accumulated_examples)
                    if gradient_clip_norm is not None:
                        torch.nn.utils.clip_grad_norm_(
                            [
                                parameter
                                for parameter in model.parameters()
                                if parameter.requires_grad
                            ],
                            gradient_clip_norm,
                        )
                    optimizer.step()
                    optimizer.zero_grad(set_to_none=True)
                    accumulated_batches = 0
                    accumulated_examples = 0
            for name, value in (
                ("total", total_loss),
                ("final", final_loss),
                ("base", base_loss),
                ("residual", residual_loss),
            ):
                totals[name] += float(value.detach().cpu()) * count
            total_examples += count
    if total_examples == 0:
        raise ValueError("Dataset must not be empty")
    return {name: value / total_examples for name, value in totals.items()}


def _final_curve_nrmse(
    model: WeightFirstResidualRegressor,
    loader: DataLoader,
    device: torch.device,
    target_mask: torch.Tensor,
    amp_mode: str,
) -> float:
    model.eval()
    squared_error = torch.zeros(TARGET_SHAPE, dtype=torch.float64)
    total = 0
    with torch.inference_mode():
        for batch in loader:
            weights, text, weight_mask, text_mask = _batch_to_device(batch, device)
            targets = batch["final_targets"].to(
                device=device, dtype=torch.float32, non_blocking=True
            )
            with _autocast_context(amp_mode):
                predictions = model(weights, text, weight_mask, text_mask)
            squared_error += (
                (predictions.float() - targets).square().sum(dim=0).double().cpu()
            )
            total += int(weights.shape[0])
    if total == 0:
        raise ValueError("Dataset must not be empty")
    return float(torch.sqrt(squared_error / total)[target_mask.cpu()].mean())


def train_weight_first_joint_finetune(
    model: WeightFirstResidualRegressor,
    train_data: WeightFirstResidualDataset,
    validation_data: Optional[WeightFirstResidualDataset] = None,
    *,
    seed: int = 42,
    batch_size: int = 8,
    residual_learning_rate: float = 3e-5,
    base_learning_rate: float = 3e-6,
    weight_decay: float = 1e-4,
    gradient_clip_norm: Optional[float] = 1.0,
    gradient_accumulation_steps: int = 4,
    lambda_final: float = 1.0,
    lambda_base: float = 1.0,
    lambda_residual: float = 1.0,
    freeze_base_branch: bool = False,
    max_epochs: int = 30,
    patience: int = 5,
    fixed_epochs: Optional[int] = None,
    device: str = "auto",
    amp_mode: str = "auto",
    wandb_run: Optional[Any] = None,
) -> WeightFirstTrainingResult:
    """Jointly optimize the pretrained base and the residual branch with three losses."""

    if train_data.model_config != model.config:
        raise ValueError("Training dataset/model configs differ")
    if validation_data is not None and validation_data.model_config != model.config:
        raise ValueError("Validation dataset/model configs differ")
    if fixed_epochs is None and validation_data is None:
        raise ValueError("validation_data is required without fixed_epochs")
    if fixed_epochs is not None and fixed_epochs <= 0:
        raise ValueError("fixed_epochs must be positive")
    if min(batch_size, gradient_accumulation_steps, max_epochs, patience) <= 0:
        raise ValueError("Training sizes must be positive")
    if residual_learning_rate <= 0 or base_learning_rate <= 0 or weight_decay < 0:
        raise ValueError("Invalid optimizer settings")
    loss_weights = (lambda_final, lambda_base, lambda_residual)
    if any(value < 0 for value in loss_weights) or not any(
        value > 0 for value in loss_weights
    ):
        raise ValueError("Loss weights must be non-negative and not all zero")
    if amp_mode not in AMP_MODES:
        raise ValueError("Invalid AMP mode")

    seed_everything(seed)
    torch_device = resolve_device(device)
    actual_amp = resolve_amp_mode(amp_mode, torch_device)
    model.set_base_trainable(not freeze_base_branch)
    model.to(torch_device)
    base_parameters = [
        parameter for parameter in model.base_model.parameters() if parameter.requires_grad
    ]
    residual_parameters = [
        parameter
        for name, parameter in model.named_parameters()
        if not name.startswith("base_model.")
    ]
    if not residual_parameters:
        raise ValueError("Joint fine-tuning needs residual-branch parameters")
    parameter_groups = [{"params": residual_parameters, "lr": residual_learning_rate}]
    if not freeze_base_branch:
        if not base_parameters:
            raise ValueError("Joint fine-tuning needs base-branch parameters")
        parameter_groups.insert(0, {"params": base_parameters, "lr": base_learning_rate})
    optimizer = torch.optim.AdamW(parameter_groups, weight_decay=weight_decay)
    target_mask = torch.from_numpy(meaningful_target_mask()).to(torch_device)
    pin = torch_device.type == "cuda"
    train_loader = _loader(train_data, batch_size, True, seed, pin)
    train_eval_loader = _loader(train_data, batch_size, False, seed, pin)
    validation_loader = (
        None
        if validation_data is None
        else _loader(validation_data, batch_size, False, seed, pin)
    )
    limit = fixed_epochs if fixed_epochs is not None else max_epochs
    history: List[Dict[str, float]] = []
    best_value = float("inf")
    best_epoch = 0
    best_state = None
    stale = 0
    for epoch in range(1, limit + 1):
        losses = _run_joint_epoch(
            model,
            train_loader,
            torch_device,
            target_mask,
            actual_amp,
            optimizer,
            gradient_clip_norm,
            gradient_accumulation_steps,
            lambda_final,
            lambda_base,
            lambda_residual,
        )
        train_curve = _final_curve_nrmse(
            model, train_eval_loader, torch_device, target_mask, actual_amp
        )
        record = {
            "epoch": float(epoch),
            "train_loss": losses["total"],
            "train_final_loss": losses["final"],
            "train_base_loss": losses["base"],
            "train_residual_loss": losses["residual"],
            "train_curve_nrmse": train_curve,
        }
        validation_curve = None
        if validation_loader is not None:
            validation_curve = _final_curve_nrmse(
                model, validation_loader, torch_device, target_mask, actual_amp
            )
            record["validation_curve_nrmse"] = validation_curve
            if validation_curve < best_value - 1e-10:
                best_value = validation_curve
                best_epoch = epoch
                best_state = {
                    name: tensor.detach().cpu().clone()
                    for name, tensor in model.state_dict().items()
                }
                stale = 0
            else:
                stale += 1
        else:
            best_epoch = epoch
        if freeze_base_branch:
            record["base_learning_rate"] = 0.0
            record["residual_learning_rate"] = float(optimizer.param_groups[0]["lr"])
        else:
            record["base_learning_rate"] = float(optimizer.param_groups[0]["lr"])
            record["residual_learning_rate"] = float(optimizer.param_groups[1]["lr"])
        history.append(record)
        log_joint_curve_epoch(
            wandb_run,
            epoch=epoch,
            train_loss=losses["total"],
            train_curve_nrmse=train_curve,
            validation_curve_nrmse=validation_curve,
        )
        if fixed_epochs is None and stale >= patience:
            break
    if fixed_epochs is None and best_state is not None:
        model.load_state_dict(best_state, strict=True)
    return WeightFirstTrainingResult(
        model=model,
        history=history,
        best_epoch=best_epoch,
        best_validation_curve_nrmse=(
            None if best_value == float("inf") else best_value
        ),
        best_state_dict=best_state,
        amp_mode=actual_amp,
    )


def predict_weight_first_residual(
    model: WeightFirstResidualRegressor,
    data: WeightFirstResidualDataset,
    *,
    batch_size: int = 16,
    device: str = "auto",
    amp_mode: str = "auto",
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    torch_device = resolve_device(device)
    actual_amp = resolve_amp_mode(amp_mode, torch_device)
    model.to(torch_device).eval()
    loader = _loader(data, batch_size, False, 0, torch_device.type == "cuda")
    bases, residuals = [], []
    with torch.inference_mode():
        for batch in loader:
            weights, text, weight_mask, text_mask = _batch_to_device(batch, torch_device)
            with _autocast_context(actual_amp):
                base, residual = model.forward_components(
                    weights, text, weight_mask, text_mask
                )
            bases.append(base.float().cpu().numpy())
            residuals.append(residual.float().cpu().numpy())
    base_array = np.concatenate(bases, axis=0)
    residual_array = np.concatenate(residuals, axis=0)
    return base_array, residual_array, base_array + residual_array


def _config_dict(config) -> dict:
    value = asdict(config)
    if "scales" in value:
        value["scales"] = list(config.scales)
    return value


def save_weight_first_residual_model(
    output_dir: Path,
    model: WeightFirstResidualRegressor,
    *,
    training_sample_count: int,
    training_model_count: int,
    seed: int,
    epochs: int,
    base_checkpoint: Path,
    base_checkpoint_sha256: str,
    training_scheme: str = "phase1_then_joint_from_fresh_phase2",
    loss_weights: Optional[Dict[str, float]] = None,
) -> None:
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
            "method": "weight_first_residual",
            "architecture": _config_dict(model.config),
            "base_architecture": _config_dict(model.base_model.config),
            "base_checkpoint": Path(base_checkpoint).name,
            "base_checkpoint_sha256": base_checkpoint_sha256,
            "target_scales": list(SCALES),
            "target_metrics": list(METRICS),
            "parameter_count": model.parameter_count,
            "trainable_parameter_count": model.trainable_parameter_count,
            "training_sample_count": int(training_sample_count),
            "training_model_count": int(training_model_count),
            "seed": int(seed),
            "epochs": int(epochs),
            "training_scheme": training_scheme,
            "loss_weights": loss_weights,
            "residual_teacher": (
                "Y_prompt - exact_prompt_mean_Y"
                if loss_weights is None or loss_weights.get("residual", 0.0) > 0
                else "none (residual branch receives final-loss gradients only)"
            ),
            "selection_metric": "final individual-prompt curve NRMSE",
        },
    )


def _load_dataclass(value, cls):
    if not isinstance(value, dict):
        raise ValueError("Checkpoint architecture must be an object")
    field_map = {field.name: field for field in fields(cls)}
    expected = set(field_map)
    unknown = set(value) - expected
    missing_required = {
        field.name
        for field in fields(cls)
        if field.name not in value
        and field.default is MISSING
        and field.default_factory is MISSING
    }
    if unknown or missing_required:
        raise ValueError("Checkpoint architecture keys do not match {}".format(cls.__name__))
    kwargs = dict(value)
    if "scales" in kwargs:
        kwargs["scales"] = tuple(kwargs["scales"])
    return cls(**kwargs)


def load_weight_first_residual_model(
    model_dir: Path,
) -> Tuple[WeightFirstResidualRegressor, dict]:
    model_dir = Path(model_dir)
    with (model_dir / "model_config.json").open("r", encoding="utf-8") as handle:
        metadata = json.load(handle)
    if metadata.get("schema_version") != CHECKPOINT_SCHEMA:
        raise ValueError("Unsupported weight-first residual checkpoint")
    config = _load_dataclass(metadata.get("architecture"), WeightFirstResidualConfig)
    base_config = _load_dataclass(
        metadata.get("base_architecture"), LayerWiseWeightOnlyConfig
    )
    model = WeightFirstResidualRegressor(
        LayerWiseWeightOnlyRegressor(base_config), config
    )
    if metadata.get("parameter_count") != model.parameter_count:
        raise ValueError("Checkpoint parameter count mismatch")
    model.load_state_dict(
        load_file(str(model_dir / "model.safetensors"), device="cpu"), strict=True
    )
    model.eval()
    return model, metadata
