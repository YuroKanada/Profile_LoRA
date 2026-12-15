"""Training utilities for PCA Layer-wise LoRA Encoder weight-only baseline."""

import json
from contextlib import nullcontext
from dataclasses import asdict, dataclass, fields
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
from safetensors.torch import load_file, save_file
from torch.utils.data import DataLoader, Dataset

from .constants import METRICS, SCALES, TARGET_SHAPE
from .glnet_weight_training import WeightOnlyGroup
from .io_utils import write_json
from .joint_training import AMP_MODES, resolve_amp_mode
from .models.layerwise_weight_only import (
    LayerWiseWeightOnlyConfig,
    LayerWiseWeightOnlyRegressor,
)
from .prompt_training import resolve_device, seed_everything
from .targets import meaningful_target_mask
from .tracking import log_joint_curve_epoch


CHECKPOINT_SCHEMA = "bigcomp-layerwise-weight-only-v2"


class LayerWiseWeightDataset(Dataset):
    def __init__(
        self,
        weight_features: np.ndarray,
        weight_model_ids: Sequence[str],
        groups: Sequence[WeightOnlyGroup],
        *,
        model_config: LayerWiseWeightOnlyConfig,
        weight_valid_mask: Optional[np.ndarray] = None,
    ) -> None:
        super().__init__()
        cfg = model_config
        weights = np.asarray(weight_features)
        expected = (len(weight_model_ids), cfg.num_weight_tokens, cfg.weight_input_dim)
        if weights.dtype != np.float32 or weights.shape != expected:
            raise ValueError(
                "Expected float32 weight_features {}, got {} {}".format(
                    expected, weights.shape, weights.dtype
                )
            )
        index = {str(model_id): row for row, model_id in enumerate(weight_model_ids)}
        if len(index) != len(weight_model_ids):
            raise ValueError("weight_model_ids must be unique")
        missing = sorted({group.model_id for group in groups} - set(index))
        if missing:
            raise ValueError("Missing PCA weights for model IDs: {}".format(missing))
        indices = np.asarray([index[group.model_id] for group in groups], dtype=np.int64)
        if any(group.mean_target is None for group in groups):
            raise ValueError("Every weight-only group must contain a mean target")
        targets = np.stack([group.mean_target for group in groups]).astype(  # type: ignore[list-item]
            np.float32, copy=False
        )
        if targets.shape != (len(groups),) + TARGET_SHAPE:
            raise ValueError("Invalid weight-only targets shape {}".format(targets.shape))
        if weight_valid_mask is None:
            mask = np.ones(
                (len(weight_model_ids), cfg.num_weight_tokens), dtype=np.bool_
            )
        else:
            mask = np.asarray(weight_valid_mask)
            if mask.dtype != np.bool_ or mask.shape != expected[:2]:
                raise ValueError("Invalid weight_valid_mask")
        if not np.isfinite(weights).all() or not np.isfinite(targets).all():
            raise ValueError("Weights and targets must be finite")
        self.model_config = model_config
        self.weight_features = torch.from_numpy(weights)
        self.weight_valid_mask = torch.from_numpy(mask)
        self.weight_indices = torch.from_numpy(indices)
        self.targets = torch.from_numpy(targets)

    def __len__(self) -> int:
        return int(self.weight_indices.shape[0])

    def __getitem__(self, index: int) -> Dict[str, torch.Tensor]:
        weight_index = self.weight_indices[index]
        return {
            "weight_features": self.weight_features[weight_index],
            "weight_valid_mask": self.weight_valid_mask[weight_index],
            "targets": self.targets[index],
        }


@dataclass
class LayerWiseWeightTrainingResult:
    model: LayerWiseWeightOnlyRegressor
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
    data: LayerWiseWeightDataset,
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


def _run_epoch(
    model: LayerWiseWeightOnlyRegressor,
    loader: DataLoader,
    device: torch.device,
    target_mask: torch.Tensor,
    amp_mode: str,
    optimizer: Optional[torch.optim.Optimizer],
    gradient_clip_norm: Optional[float],
) -> float:
    training = optimizer is not None
    model.train(training)
    total_loss = 0.0
    total_examples = 0
    context = torch.enable_grad() if training else torch.inference_mode()
    with context:
        for batch in loader:
            weights = batch["weight_features"].to(
                device=device, dtype=torch.float32, non_blocking=True
            )
            masks = batch["weight_valid_mask"].to(
                device=device, dtype=torch.bool, non_blocking=True
            )
            targets = batch["targets"].to(
                device=device, dtype=torch.float32, non_blocking=True
            )
            if training:
                optimizer.zero_grad(set_to_none=True)
            with _autocast_context(amp_mode):
                predictions = model(weights, masks)
                loss = ((predictions - targets) ** 2)[:, target_mask].mean()
            if training:
                loss.backward()
                if gradient_clip_norm is not None:
                    torch.nn.utils.clip_grad_norm_(
                        model.parameters(), gradient_clip_norm
                    )
                optimizer.step()
            count = int(weights.shape[0])
            total_loss += float(loss.detach().cpu()) * count
            total_examples += count
    if total_examples == 0:
        raise ValueError("Dataset must not be empty")
    return total_loss / total_examples


def _curve_nrmse(
    model: LayerWiseWeightOnlyRegressor,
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
            weights = batch["weight_features"].to(
                device=device, dtype=torch.float32, non_blocking=True
            )
            masks = batch["weight_valid_mask"].to(
                device=device, dtype=torch.bool, non_blocking=True
            )
            targets = batch["targets"].to(
                device=device, dtype=torch.float32, non_blocking=True
            )
            with _autocast_context(amp_mode):
                predictions = model(weights, masks)
            squared_error += (
                (predictions.float() - targets).square().sum(dim=0).double().cpu()
            )
            total += int(weights.shape[0])
    return float(torch.sqrt(squared_error / total)[target_mask.cpu()].mean())


def train_layerwise_weight_only(
    train_data: LayerWiseWeightDataset,
    validation_data: Optional[LayerWiseWeightDataset] = None,
    *,
    seed: int = 42,
    batch_size: int = 8,
    learning_rate: float = 1e-4,
    weight_decay: float = 1e-4,
    gradient_clip_norm: Optional[float] = 1.0,
    max_epochs: int = 50,
    patience: int = 10,
    early_stopping: bool = True,
    fixed_epochs: Optional[int] = None,
    device: str = "auto",
    amp_mode: str = "auto",
    wandb_run: Optional[Any] = None,
    best_checkpoint_callback: Optional[
        Callable[[int, LayerWiseWeightOnlyRegressor], None]
    ] = None,
) -> LayerWiseWeightTrainingResult:
    if fixed_epochs is None and validation_data is None:
        raise ValueError("validation_data is required unless fixed_epochs is set")
    if fixed_epochs is not None and fixed_epochs <= 0:
        raise ValueError("fixed_epochs must be positive")
    if min(batch_size, max_epochs, patience) <= 0 or learning_rate <= 0:
        raise ValueError("Training sizes and learning rate must be positive")
    if weight_decay < 0:
        raise ValueError("weight_decay must be non-negative")
    if amp_mode not in AMP_MODES:
        raise ValueError("Invalid AMP mode")
    cfg = train_data.model_config
    if validation_data is not None and validation_data.model_config != cfg:
        raise ValueError("Training and validation configs differ")

    seed_everything(seed)
    torch_device = resolve_device(device)
    actual_amp = resolve_amp_mode(amp_mode, torch_device)
    model = LayerWiseWeightOnlyRegressor(cfg).to(torch_device)
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=learning_rate, weight_decay=weight_decay
    )
    mask = torch.from_numpy(meaningful_target_mask()).to(torch_device)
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
        train_loss = _run_epoch(
            model,
            train_loader,
            torch_device,
            mask,
            actual_amp,
            optimizer,
            gradient_clip_norm,
        )
        record = {
            "epoch": float(epoch),
            "train_loss": train_loss,
            "train_curve_nrmse": _curve_nrmse(
                model, train_eval_loader, torch_device, mask, actual_amp
            ),
        }
        if validation_loader is not None:
            value = _curve_nrmse(
                model, validation_loader, torch_device, mask, actual_amp
            )
            record["validation_curve_nrmse"] = value
            if value < best_value - 1e-10:
                best_value = value
                best_epoch = epoch
                best_state = {
                    name: tensor.detach().cpu().clone()
                    for name, tensor in model.state_dict().items()
                }
                stale = 0
                if best_checkpoint_callback is not None:
                    best_checkpoint_callback(epoch, model)
            else:
                stale += 1
        else:
            best_epoch = epoch
        history.append(record)
        log_joint_curve_epoch(
            wandb_run,
            epoch=epoch,
            train_loss=train_loss,
            train_curve_nrmse=record["train_curve_nrmse"],
            validation_curve_nrmse=record.get("validation_curve_nrmse"),
        )
        if (
            fixed_epochs is None
            and early_stopping
            and stale >= patience
        ):
            break
    if fixed_epochs is None and best_state is not None:
        model.load_state_dict(best_state, strict=True)
    return LayerWiseWeightTrainingResult(
        model=model,
        history=history,
        best_epoch=best_epoch,
        best_validation_curve_nrmse=(None if best_value == float("inf") else best_value),
        best_state_dict=best_state,
        amp_mode=actual_amp,
    )


def predict_layerwise_weight_only(
    model: LayerWiseWeightOnlyRegressor,
    data: LayerWiseWeightDataset,
    *,
    batch_size: int = 16,
    device: str = "auto",
    amp_mode: str = "auto",
) -> np.ndarray:
    torch_device = resolve_device(device)
    actual_amp = resolve_amp_mode(amp_mode, torch_device)
    model.to(torch_device).eval()
    loader = _loader(data, batch_size, False, 0, torch_device.type == "cuda")
    output = []
    with torch.inference_mode():
        for batch in loader:
            weights = batch["weight_features"].to(
                device=torch_device, dtype=torch.float32, non_blocking=True
            )
            masks = batch["weight_valid_mask"].to(
                device=torch_device, dtype=torch.bool, non_blocking=True
            )
            with _autocast_context(actual_amp):
                prediction = model(weights, masks)
            output.append(prediction.float().cpu().numpy())
    return np.concatenate(output, axis=0).reshape((len(data),) + TARGET_SHAPE)


def _architecture_dict(config: LayerWiseWeightOnlyConfig) -> dict:
    value = asdict(config)
    value["scales"] = list(config.scales)
    return value


def save_layerwise_weight_only_model(
    output_dir: Path,
    model: LayerWiseWeightOnlyRegressor,
    *,
    training_model_count: int,
    seed: int,
    epochs: int,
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
            "method": "layerwise_weight_only",
            "architecture": _architecture_dict(model.config),
            "aggregation": "ICMR token-wise MLP attention pooling",
            "training_target": "four-prompt mean curve per LoRA",
            "target_scales": list(SCALES),
            "target_metrics": list(METRICS),
            "parameter_count": model.parameter_count,
            "training_model_count": int(training_model_count),
            "seed": int(seed),
            "epochs": int(epochs),
        },
    )


def load_layerwise_weight_only_model(
    model_dir: Path,
) -> Tuple[LayerWiseWeightOnlyRegressor, dict]:
    model_dir = Path(model_dir)
    with (model_dir / "model_config.json").open("r", encoding="utf-8") as handle:
        metadata = json.load(handle)
    if metadata.get("schema_version") != CHECKPOINT_SCHEMA:
        raise ValueError("Unsupported Layer-wise weight-only checkpoint")
    architecture = metadata.get("architecture")
    expected = {field.name for field in fields(LayerWiseWeightOnlyConfig)}
    legacy_optional = {"use_output_norm", "magnitude_bypass_hidden_dim"}
    if (
        not isinstance(architecture, dict)
        or not set(architecture).issubset(expected)
        or expected - set(architecture) - legacy_optional
    ):
        raise ValueError("Invalid Layer-wise weight-only architecture")
    architecture = dict(architecture)
    architecture["scales"] = tuple(architecture["scales"])
    model = LayerWiseWeightOnlyRegressor(
        LayerWiseWeightOnlyConfig(**architecture)
    )
    model.load_state_dict(
        load_file(str(model_dir / "model.safetensors"), device="cpu"), strict=True
    )
    model.eval()
    return model, metadata
