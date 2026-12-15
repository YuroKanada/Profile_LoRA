"""Data, training, and checkpoint utilities for LWLE-conditioned."""

from contextlib import nullcontext
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

import numpy as np
import torch
from safetensors.torch import save_file
from torch.utils.data import DataLoader, Dataset

from .constants import TARGET_SHAPE
from .glnet_training import LoraPromptGroup
from .io_utils import write_json
from .joint_training import AMP_MODES, resolve_amp_mode
from .models.lwle_conditioned import LWLEConditionedConfig, LWLEConditionedRegressor
from .prompt_training import resolve_device, seed_everything
from .targets import meaningful_target_mask
from .tracking import log_joint_curve_epoch


CHECKPOINT_SCHEMA = "bigcomp-lwle-conditioned-v1"


class LWLEConditionedDataset(Dataset):
    """One item per LoRA, containing its four prompt examples together."""

    def __init__(
        self,
        weight_features: np.ndarray,
        weight_model_ids: Sequence[str],
        groups: Sequence[LoraPromptGroup],
        *,
        model_config: LWLEConditionedConfig,
    ) -> None:
        weights = np.asarray(weight_features)
        base = model_config.weight_encoder
        expected = (len(weight_model_ids), base.num_weight_tokens, base.weight_input_dim)
        if weights.dtype != np.float32 or weights.shape != expected or not np.isfinite(weights).all():
            raise ValueError("Expected finite float32 weight_features {}, got {} {}".format(expected, weights.shape, weights.dtype))
        index = {str(model_id): row for row, model_id in enumerate(weight_model_ids)}
        if len(index) != len(weight_model_ids):
            raise ValueError("weight_model_ids must be unique")
        missing = sorted({group.model_id for group in groups} - set(index))
        if missing:
            raise ValueError("Missing PCA weights for model IDs: {}".format(missing[:3]))
        if any(group.targets is None for group in groups):
            raise ValueError("Every group must contain targets")
        prompts = np.stack([group.prompt_features for group in groups]).astype(np.float32, copy=False)
        targets = np.stack([group.targets for group in groups]).astype(np.float32, copy=False)  # type: ignore[list-item]
        if prompts.shape != (len(groups), 4, model_config.text_input_dim):
            raise ValueError("Invalid grouped prompt feature shape {}".format(prompts.shape))
        if targets.shape != (len(groups), 4) + TARGET_SHAPE:
            raise ValueError("Invalid grouped target shape {}".format(targets.shape))
        if not np.isfinite(prompts).all() or not np.isfinite(targets).all():
            raise ValueError("Prompt features and targets must be finite")
        self.model_config = model_config
        self.groups = tuple(groups)
        self.weight_features = torch.from_numpy(weights)
        self.weight_indices = torch.as_tensor([index[group.model_id] for group in groups], dtype=torch.long)
        self.weight_valid_mask = torch.ones((len(weights), base.num_weight_tokens), dtype=torch.bool)
        self.prompt_features = torch.from_numpy(prompts)
        self.targets = torch.from_numpy(targets)

    def __len__(self) -> int:
        return len(self.groups)

    def __getitem__(self, index: int) -> Dict[str, torch.Tensor]:
        weight_index = self.weight_indices[index]
        return {
            "weight_features": self.weight_features[weight_index],
            "weight_valid_mask": self.weight_valid_mask[weight_index],
            "prompt_features": self.prompt_features[index],
            "targets": self.targets[index],
        }


@dataclass
class LWLEConditionedTrainingResult:
    model: LWLEConditionedRegressor
    history: List[Dict[str, float]]
    best_epoch: int
    best_validation_curve_nrmse: Optional[float]
    amp_mode: str


def _autocast(mode: str):
    if mode == "none":
        return nullcontext()
    return torch.autocast(device_type="cuda", dtype=torch.float16 if mode == "float16" else torch.bfloat16)


def _loader(data: LWLEConditionedDataset, batch_size: int, shuffle: bool, seed: int, pin: bool) -> DataLoader:
    generator = torch.Generator(); generator.manual_seed(seed)
    return DataLoader(data, batch_size=batch_size, shuffle=shuffle, num_workers=0, generator=generator, pin_memory=pin)


def _batch(batch: Dict[str, torch.Tensor], device: torch.device):
    return (
        batch["weight_features"].to(device=device, dtype=torch.float32, non_blocking=True),
        batch["prompt_features"].to(device=device, dtype=torch.float32, non_blocking=True),
        batch["weight_valid_mask"].to(device=device, dtype=torch.bool, non_blocking=True),
        batch["targets"].to(device=device, dtype=torch.float32, non_blocking=True),
    )


def _run_epoch(model, loader, device, target_mask, amp_mode, optimizer, gradient_clip_norm):
    training = optimizer is not None
    model.train(training)
    total_loss, total_models = 0.0, 0
    context = torch.enable_grad() if training else torch.inference_mode()
    with context:
        for batch in loader:
            weights, prompts, masks, targets = _batch(batch, device)
            if training:
                optimizer.zero_grad(set_to_none=True)
            with _autocast(amp_mode):
                prediction = model(weights, prompts, masks)
                loss = (prediction - targets)[:, :, target_mask].square().mean()
            if training:
                loss.backward()
                if gradient_clip_norm is not None:
                    torch.nn.utils.clip_grad_norm_(model.parameters(), gradient_clip_norm)
                optimizer.step()
            count = int(weights.shape[0])
            total_loss += float(loss.detach().cpu()) * count
            total_models += count
    if total_models == 0:
        raise ValueError("Dataset must not be empty")
    return total_loss / total_models


def _curve_nrmse(model, loader, device, target_mask, amp_mode):
    model.eval()
    squared = torch.zeros(TARGET_SHAPE, dtype=torch.float64)
    count = 0
    with torch.inference_mode():
        for batch in loader:
            weights, prompts, masks, targets = _batch(batch, device)
            with _autocast(amp_mode):
                prediction = model(weights, prompts, masks)
            squared += (prediction.float() - targets).square().sum(dim=(0, 1)).double().cpu()
            count += int(weights.shape[0]) * int(prompts.shape[1])
    return float(torch.sqrt(squared / count)[target_mask.cpu()].mean())


def train_lwle_conditioned(
    model: LWLEConditionedRegressor,
    train_data: LWLEConditionedDataset,
    validation_data: Optional[LWLEConditionedDataset] = None,
    *, seed: int = 42, batch_size: int = 4, encoder_learning_rate: float = 1e-4,
    head_learning_rate: float = 1e-3, weight_decay: float = 0.0,
    gradient_clip_norm: Optional[float] = 1.0, max_epochs: int = 50, patience: int = 10,
    fixed_epochs: Optional[int] = None, device: str = "auto", amp_mode: str = "auto", wandb_run: Optional[Any] = None,
) -> LWLEConditionedTrainingResult:
    if validation_data is None and fixed_epochs is None:
        raise ValueError("validation_data is required unless fixed_epochs is set")
    if min(batch_size, max_epochs, patience) <= 0 or min(encoder_learning_rate, head_learning_rate) <= 0 or weight_decay < 0:
        raise ValueError("Invalid training parameters")
    if amp_mode not in AMP_MODES:
        raise ValueError("Invalid AMP mode")
    seed_everything(seed)
    torch_device = resolve_device(device)
    actual_amp = resolve_amp_mode(amp_mode, torch_device)
    model = model.to(torch_device)
    representation_parameters = list(model.weight_encoder.parameters()) + list(model.aggregator.parameters())
    optimizer = torch.optim.AdamW([
        {"params": representation_parameters, "lr": encoder_learning_rate},
        {"params": model.regression_head.parameters(), "lr": head_learning_rate},
    ], weight_decay=weight_decay)
    mask = torch.from_numpy(meaningful_target_mask()).to(torch_device)
    pin = torch_device.type == "cuda"
    train_loader = _loader(train_data, batch_size, True, seed, pin)
    train_eval_loader = _loader(train_data, batch_size, False, seed, pin)
    validation_loader = None if validation_data is None else _loader(validation_data, batch_size, False, seed, pin)
    limit = fixed_epochs if fixed_epochs is not None else max_epochs
    history: List[Dict[str, float]] = []
    best, best_epoch, best_state, stale = float("inf"), 0, None, 0
    for epoch in range(1, limit + 1):
        train_loss = _run_epoch(model, train_loader, torch_device, mask, actual_amp, optimizer, gradient_clip_norm)
        record = {"epoch": float(epoch), "train_loss": train_loss, "train_curve_nrmse": _curve_nrmse(model, train_eval_loader, torch_device, mask, actual_amp)}
        if validation_loader is not None:
            value = _curve_nrmse(model, validation_loader, torch_device, mask, actual_amp)
            record["validation_curve_nrmse"] = value
            if value < best - 1e-10:
                best, best_epoch, stale = value, epoch, 0
                best_state = {name: value.detach().cpu().clone() for name, value in model.state_dict().items()}
            else:
                stale += 1
        else:
            best_epoch = epoch
        history.append(record)
        log_joint_curve_epoch(wandb_run, epoch=epoch, train_loss=train_loss, train_curve_nrmse=record["train_curve_nrmse"], validation_curve_nrmse=record.get("validation_curve_nrmse"))
        if fixed_epochs is None and stale >= patience:
            break
    if fixed_epochs is None and best_state is not None:
        model.load_state_dict(best_state, strict=True)
    return LWLEConditionedTrainingResult(model, history, best_epoch, None if best == float("inf") else best, actual_amp)


def predict_lwle_conditioned(model, data: LWLEConditionedDataset, *, batch_size: int = 8, device: str = "auto", amp_mode: str = "auto") -> np.ndarray:
    torch_device = resolve_device(device); actual_amp = resolve_amp_mode(amp_mode, torch_device)
    model.to(torch_device).eval(); loader = _loader(data, batch_size, False, 0, torch_device.type == "cuda")
    chunks = []
    with torch.inference_mode():
        for batch in loader:
            weights, prompts, masks, _ = _batch(batch, torch_device)
            with _autocast(actual_amp):
                chunks.append(model(weights, prompts, masks).float().cpu().numpy())
    return np.concatenate(chunks, axis=0)


def save_lwle_conditioned_model(directory: Path, model: LWLEConditionedRegressor, *, training_model_count: int, seed: int, epochs: int) -> None:
    directory = Path(directory); directory.mkdir(parents=True, exist_ok=True)
    save_file({name: value.detach().cpu().contiguous() for name, value in model.state_dict().items()}, str(directory / "model.safetensors"))
    architecture = asdict(model.config)
    architecture["scales"] = list(model.config.scales)
    architecture["weight_encoder"]["scales"] = list(model.config.weight_encoder.scales)
    write_json(directory / "model_config.json", {
        "schema_version": CHECKPOINT_SCHEMA, "method": "lwle_conditioned", "architecture": architecture,
        "weight_initialization": "selected LWLE encoder and ICMR aggregator; weight-only curve head discarded",
        "fusion": "concat(LWLE pooled representation, frozen CLIP EOS, normalized scale) -> shared MLP",
        "training_model_count": int(training_model_count), "seed": int(seed), "epochs": int(epochs),
        "parameter_count": model.parameter_count,
    })
