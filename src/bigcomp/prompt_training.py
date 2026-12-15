"""Deterministic training loop for the Prompt-only baseline."""

import copy
import random
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple

import numpy as np
import torch
from safetensors.torch import load_file, save_file
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from .constants import TARGET_SHAPE
from .io_utils import write_json
from .models.prompt_mlp import PromptOnlyMLP
from .targets import meaningful_target_mask
from .tracking import log_training_epoch


@dataclass
class TrainingResult:
    model: PromptOnlyMLP
    history: List[Dict[str, float]]
    best_epoch: int
    best_validation_loss: Optional[float]


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def resolve_device(device: str) -> torch.device:
    if device == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"
    if device.startswith("cuda") and not torch.cuda.is_available():
        raise ValueError("CUDA was requested but is not available")
    return torch.device(device)


def _masked_mse(prediction: torch.Tensor, target: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    squared_error = (prediction - target) ** 2
    return squared_error[:, mask].mean()


def _loader(
    features: np.ndarray,
    targets: np.ndarray,
    batch_size: int,
    shuffle: bool,
    seed: int,
) -> DataLoader:
    feature_tensor = torch.from_numpy(np.asarray(features, dtype=np.float32))
    target_tensor = torch.from_numpy(np.asarray(targets, dtype=np.float32).reshape(len(features), -1))
    generator = torch.Generator()
    generator.manual_seed(seed)
    return DataLoader(
        TensorDataset(feature_tensor, target_tensor),
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=0,
        generator=generator,
        drop_last=False,
    )


def _run_epoch(
    model: PromptOnlyMLP,
    loader: DataLoader,
    device: torch.device,
    mask: torch.Tensor,
    optimizer: Optional[torch.optim.Optimizer],
) -> float:
    training = optimizer is not None
    model.train(training)
    total_loss = 0.0
    total_examples = 0
    context = torch.enable_grad() if training else torch.inference_mode()
    with context:
        for features, targets in loader:
            features = features.to(device)
            targets = targets.to(device)
            if training:
                optimizer.zero_grad(set_to_none=True)
            prediction = model(features)
            loss = _masked_mse(prediction, targets, mask)
            if training:
                loss.backward()
                optimizer.step()
            count = features.shape[0]
            total_loss += float(loss.detach().cpu()) * count
            total_examples += count
    return total_loss / total_examples


def train_prompt_mlp(
    train_features: np.ndarray,
    train_targets: np.ndarray,
    validation_features: Optional[np.ndarray],
    validation_targets: Optional[np.ndarray],
    *,
    seed: int = 42,
    batch_size: int = 64,
    learning_rate: float = 1e-3,
    weight_decay: float = 1e-4,
    dropout: float = 0.1,
    max_epochs: int = 300,
    patience: int = 25,
    fixed_epochs: Optional[int] = None,
    device: str = "auto",
    wandb_run: Optional[Any] = None,
    checkpoint_callback: Optional[Callable[[int, PromptOnlyMLP], None]] = None,
) -> TrainingResult:
    if fixed_epochs is None and (validation_features is None or validation_targets is None):
        raise ValueError("Validation data is required when fixed_epochs is not set")
    if fixed_epochs is not None and fixed_epochs <= 0:
        raise ValueError("fixed_epochs must be positive")
    seed_everything(seed)
    torch_device = resolve_device(device)
    model = PromptOnlyMLP(dropout=dropout).to(torch_device)
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=learning_rate, weight_decay=weight_decay
    )
    mask = torch.from_numpy(meaningful_target_mask().reshape(-1)).to(torch_device)
    train_loader = _loader(train_features, train_targets, batch_size, True, seed)
    validation_loader = None
    if validation_features is not None and validation_targets is not None:
        validation_loader = _loader(
            validation_features, validation_targets, batch_size, False, seed
        )

    epoch_limit = fixed_epochs if fixed_epochs is not None else max_epochs
    history: List[Dict[str, float]] = []
    best_state = None
    best_epoch = 0
    best_validation_loss = float("inf")
    epochs_without_improvement = 0

    for epoch in range(1, epoch_limit + 1):
        train_loss = _run_epoch(model, train_loader, torch_device, mask, optimizer)
        record: Dict[str, float] = {
            "epoch": float(epoch),
            "train_loss": train_loss,
            "learning_rate": float(optimizer.param_groups[0]["lr"]),
        }
        if validation_loader is not None:
            validation_loss = _run_epoch(
                model, validation_loader, torch_device, mask, optimizer=None
            )
            record["validation_loss"] = validation_loss
            if validation_loss < best_validation_loss - 1e-10:
                best_validation_loss = validation_loss
                best_epoch = epoch
                best_state = copy.deepcopy(model.state_dict())
                epochs_without_improvement = 0
            else:
                epochs_without_improvement += 1
        else:
            best_epoch = epoch
        history.append(record)
        log_training_epoch(
            wandb_run,
            epoch=epoch,
            train_masked_standardized_mse=train_loss,
            validation_masked_standardized_mse=record.get("validation_loss"),
        )
        if checkpoint_callback is not None:
            checkpoint_callback(epoch, model)
        if fixed_epochs is None and epochs_without_improvement >= patience:
            break

    if best_state is not None:
        model.load_state_dict(best_state)
    final_best_loss = None if best_validation_loss == float("inf") else best_validation_loss
    return TrainingResult(
        model=model,
        history=history,
        best_epoch=best_epoch,
        best_validation_loss=final_best_loss,
    )


def predict_standardized(
    model: PromptOnlyMLP,
    features: np.ndarray,
    batch_size: int = 256,
    device: str = "auto",
) -> np.ndarray:
    torch_device = resolve_device(device)
    model.to(torch_device)
    model.eval()
    feature_tensor = torch.from_numpy(np.asarray(features, dtype=np.float32))
    loader = DataLoader(feature_tensor, batch_size=batch_size, shuffle=False, num_workers=0)
    outputs = []
    with torch.inference_mode():
        for batch in loader:
            outputs.append(model(batch.to(torch_device)).float().cpu().numpy())
    prediction = np.concatenate(outputs, axis=0)
    return prediction.reshape((len(features),) + TARGET_SHAPE)


def save_prompt_model(
    output_dir: Path,
    model: PromptOnlyMLP,
    *,
    training_sample_count: int,
    training_model_count: int,
    seed: int,
    epochs: int,
) -> None:
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    state = {name: tensor.detach().cpu().contiguous() for name, tensor in model.state_dict().items()}
    save_file(state, str(output_dir / "model.safetensors"))
    write_json(
        output_dir / "model_config.json",
        {
            "schema_version": "bigcomp-prompt-only-mlp-v1",
            "method": "prompt_only",
            "architecture": [768, 256, 128, 20],
            "activation": "GELU",
            "dropout": model.dropout,
            "parameter_count": model.parameter_count,
            "training_sample_count": training_sample_count,
            "training_model_count": training_model_count,
            "seed": seed,
            "epochs": epochs,
            "loss": "masked standardized MSE",
            "excluded_loss_cell": {
                "scale": 0.0,
                "metric": "dinov3_effect_to_scale0",
                "reason": "structural zero",
            },
        },
    )


def load_prompt_model(model_dir: Path) -> Tuple[PromptOnlyMLP, dict]:
    """Load a Prompt-only safetensors checkpoint and validate its architecture."""

    import json

    model_dir = Path(model_dir)
    with (model_dir / "model_config.json").open("r", encoding="utf-8") as handle:
        config = json.load(handle)
    if config.get("schema_version") != "bigcomp-prompt-only-mlp-v1":
        raise ValueError("Unsupported Prompt-only model schema in {}".format(model_dir))
    if config.get("architecture") != [768, 256, 128, 20]:
        raise ValueError("Unexpected Prompt-only architecture in {}".format(model_dir))
    model = PromptOnlyMLP(dropout=float(config["dropout"]))
    state = load_file(str(model_dir / "model.safetensors"), device="cpu")
    model.load_state_dict(state, strict=True)
    model.eval()
    return model, config
