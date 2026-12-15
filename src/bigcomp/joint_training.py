"""Training and checkpoint utilities for the proposed Joint Transformer."""

import json
from contextlib import nullcontext
from dataclasses import asdict, dataclass, fields
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple

import numpy as np
import torch
from safetensors.torch import load_file, save_file
from torch.utils.data import DataLoader, Dataset

from .constants import METRICS, SCALES, TARGET_SHAPE
from .io_utils import write_json
from .models.joint_transformer import (
    JointTransformerConfig,
    JointTransformerRegressor,
)
from .prompt_training import resolve_device, seed_everything
from .targets import meaningful_target_mask
from .tracking import log_joint_curve_epoch


CHECKPOINT_SCHEMA = "bigcomp-joint-transformer-v2"
AMP_MODES = ("none", "float16", "bfloat16", "auto")


def _finite_by_chunk(values: np.ndarray, name: str) -> None:
    """Check large arrays without allocating an equally large boolean array."""

    for start in range(0, len(values), 64):
        if not np.isfinite(values[start : start + 64]).all():
            raise ValueError("{} must contain only finite values".format(name))


class IndexedJointDataset(Dataset):
    """Prompt samples that index one shared tensor of per-LoRA weight tokens.

    ``weight_features`` and ``weight_valid_mask`` are stored at model level.
    Consequently, four prompt samples belonging to one LoRA only store four
    integer indices; they do not permanently duplicate its weight features.
    """

    def __init__(
        self,
        weight_features: np.ndarray,
        sample_weight_indices: np.ndarray,
        text_tokens: np.ndarray,
        text_attention_mask: np.ndarray,
        targets: Optional[np.ndarray],
        *,
        model_config: Optional[JointTransformerConfig] = None,
        weight_valid_mask: Optional[np.ndarray] = None,
        sample_text_indices: Optional[np.ndarray] = None,
    ) -> None:
        super().__init__()
        self.model_config = model_config or JointTransformerConfig()
        cfg = self.model_config
        if tuple(cfg.scales) != SCALES or cfg.num_metrics != len(METRICS):
            raise ValueError(
                "Training data requires the canonical five scales and four metrics"
            )

        weights = np.asarray(weight_features)
        if weights.dtype != np.float32:
            raise ValueError("weight_features must have dtype float32")
        expected_weight_tail = (cfg.num_weight_tokens, cfg.weight_input_dim)
        if weights.ndim != 3 or tuple(weights.shape[1:]) != expected_weight_tail:
            raise ValueError(
                "Expected weight_features [N_model,{},{}], got {}".format(
                    cfg.num_weight_tokens,
                    cfg.weight_input_dim,
                    tuple(weights.shape),
                )
            )
        if len(weights) == 0:
            raise ValueError("weight_features must contain at least one LoRA")
        _finite_by_chunk(weights, "weight_features")

        indices = np.asarray(sample_weight_indices)
        if indices.ndim != 1 or not np.issubdtype(indices.dtype, np.integer):
            raise ValueError("sample_weight_indices must be a one-dimensional integer array")
        if len(indices) == 0:
            raise ValueError("sample_weight_indices must not be empty")
        indices = indices.astype(np.int64, copy=False)
        if int(indices.min()) < 0 or int(indices.max()) >= len(weights):
            raise ValueError(
                "sample_weight_indices must be in [0, {})".format(len(weights))
            )

        tokens = np.asarray(text_tokens)
        if tokens.dtype != np.float16:
            raise ValueError("text_tokens must have dtype float16")
        if (
            tokens.ndim != 3
            or tokens.shape[2] != cfg.text_input_dim
            or tokens.shape[1] <= 0
            or tokens.shape[1] > cfg.max_text_tokens
        ):
            raise ValueError(
                "Expected text_tokens [N_sample,T,{}] with 1 <= T <= {}, got {}".format(
                    cfg.text_input_dim,
                    cfg.max_text_tokens,
                    tuple(tokens.shape),
                )
            )
        _finite_by_chunk(tokens, "text_tokens")

        if sample_text_indices is None:
            if tokens.shape[0] != len(indices):
                raise ValueError(
                    "text_tokens and sample_weight_indices must have equal length "
                    "when sample_text_indices is omitted"
                )
            text_indices = np.arange(len(indices), dtype=np.int64)
        else:
            text_indices = np.asarray(sample_text_indices)
            if text_indices.ndim != 1 or not np.issubdtype(
                text_indices.dtype, np.integer
            ):
                raise ValueError(
                    "sample_text_indices must be a one-dimensional integer array"
                )
            if len(text_indices) != len(indices):
                raise ValueError(
                    "sample_text_indices and sample_weight_indices must have equal length"
                )
            text_indices = text_indices.astype(np.int64, copy=False)
            if int(text_indices.min()) < 0 or int(text_indices.max()) >= len(tokens):
                raise ValueError(
                    "sample_text_indices must be in [0, {})".format(len(tokens))
                )

        text_mask = np.asarray(text_attention_mask)
        if text_mask.dtype != np.bool_:
            raise ValueError("text_attention_mask must have dtype bool")
        if text_mask.ndim != 2 or tuple(text_mask.shape) != tuple(tokens.shape[:2]):
            raise ValueError(
                "Expected text_attention_mask {}, got {}".format(
                    tuple(tokens.shape[:2]), tuple(text_mask.shape)
                )
            )
        if not text_mask[text_indices].any(axis=1).all():
            raise ValueError("Every sample needs at least one valid text token")

        if weight_valid_mask is None:
            weights_mask = np.ones(
                (len(weights), cfg.num_weight_tokens), dtype=np.bool_
            )
        else:
            weights_mask = np.asarray(weight_valid_mask)
            if weights_mask.dtype != np.bool_:
                raise ValueError("weight_valid_mask must have dtype bool")
            expected_mask_shape = (len(weights), cfg.num_weight_tokens)
            if weights_mask.ndim != 2 or tuple(weights_mask.shape) != expected_mask_shape:
                raise ValueError(
                    "Expected weight_valid_mask {}, got {}".format(
                        expected_mask_shape, tuple(weights_mask.shape)
                    )
                )
            if not weights_mask.any(axis=1).all():
                raise ValueError("Every LoRA needs at least one valid weight token")

        target_array = None
        if targets is not None:
            raw_targets = np.asarray(targets)
            expected_target_shape = (len(indices),) + TARGET_SHAPE
            if raw_targets.ndim != 3 or tuple(raw_targets.shape) != expected_target_shape:
                raise ValueError(
                    "Expected targets {}, got {}".format(
                        expected_target_shape, tuple(raw_targets.shape)
                    )
                )
            _finite_by_chunk(raw_targets, "targets")
            target_array = np.asarray(raw_targets, dtype=np.float32)

        # torch.from_numpy keeps the supplied arrays as shared backing storage.
        # In particular, no [N_sample,L,D] weight tensor is materialized here.
        self.weight_features = torch.from_numpy(weights)
        self.sample_weight_indices = torch.from_numpy(indices)
        self.sample_text_indices = torch.from_numpy(text_indices)
        self.text_tokens = torch.from_numpy(tokens)
        self.text_attention_mask = torch.from_numpy(text_mask)
        self.weight_valid_mask = torch.from_numpy(weights_mask)
        self.targets = (
            None if target_array is None else torch.from_numpy(target_array)
        )

    def __len__(self) -> int:
        return int(self.sample_weight_indices.shape[0])

    def __getitem__(self, index: int) -> Dict[str, torch.Tensor]:
        weight_index = self.sample_weight_indices[index]
        text_index = self.sample_text_indices[index]
        item = {
            "weight_features": self.weight_features[weight_index],
            "weight_valid_mask": self.weight_valid_mask[weight_index],
            "text_tokens": self.text_tokens[text_index],
            "text_attention_mask": self.text_attention_mask[text_index],
        }
        if self.targets is not None:
            item["targets"] = self.targets[index]
        return item


@dataclass
class JointTrainingResult:
    model: JointTransformerRegressor
    history: List[Dict[str, float]]
    best_epoch: int
    best_validation_curve_nrmse: Optional[float]
    best_state_dict: Optional[Dict[str, torch.Tensor]]
    amp_mode: str


def resolve_amp_mode(requested: str, device: torch.device) -> str:
    """Resolve AMP conservatively; non-CUDA devices always use full precision."""

    if requested not in AMP_MODES:
        raise ValueError(
            "amp_mode must be one of {}, got {!r}".format(AMP_MODES, requested)
        )
    if device.type != "cuda":
        return "none"
    if requested == "none":
        return "none"
    bf16_supported = bool(
        hasattr(torch.cuda, "is_bf16_supported") and torch.cuda.is_bf16_supported()
    )
    if requested == "auto":
        return "bfloat16" if bf16_supported else "float16"
    if requested == "bfloat16" and not bf16_supported:
        raise ValueError("bfloat16 AMP was requested but this CUDA device does not support it")
    return requested


def _autocast_context(amp_mode: str):
    if amp_mode == "none":
        return nullcontext()
    dtype = torch.float16 if amp_mode == "float16" else torch.bfloat16
    return torch.autocast(device_type="cuda", dtype=dtype)


def _data_loader(
    dataset: IndexedJointDataset,
    batch_size: int,
    shuffle: bool,
    seed: int,
    pin_memory: bool,
) -> DataLoader:
    generator = torch.Generator()
    generator.manual_seed(seed)
    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=0,
        generator=generator,
        drop_last=False,
        pin_memory=pin_memory,
    )


def _model_dataset_compatible(
    model: JointTransformerRegressor, dataset: IndexedJointDataset
) -> None:
    if model.config != dataset.model_config:
        raise ValueError("Dataset model_config does not match the Joint Transformer")


def _masked_mse(
    prediction: torch.Tensor, target: torch.Tensor, mask: torch.Tensor
) -> torch.Tensor:
    return ((prediction - target) ** 2)[:, mask].mean()


def _run_epoch(
    model: JointTransformerRegressor,
    loader: DataLoader,
    device: torch.device,
    target_mask: torch.Tensor,
    amp_mode: str,
    optimizer: Optional[torch.optim.Optimizer],
    scaler: Optional[Any],
    gradient_clip_norm: Optional[float],
    gradient_accumulation_steps: int,
) -> float:
    training = optimizer is not None
    model.train(training)
    total_loss = 0.0
    total_examples = 0
    accumulated_batches = 0
    accumulated_examples = 0
    context = torch.enable_grad() if training else torch.inference_mode()
    if training:
        optimizer.zero_grad(set_to_none=True)
    with context:
        for batch_index, batch in enumerate(loader):
            if "targets" not in batch:
                raise ValueError("Training and validation datasets must contain targets")
            weights = batch["weight_features"].to(
                device=device, dtype=torch.float32, non_blocking=True
            )
            # Cached CLIP states remain float16 in host memory, but full-precision
            # CPU execution and CUDA autocast both accept a float32 batch safely.
            text = batch["text_tokens"].to(
                device=device, dtype=torch.float32, non_blocking=True
            )
            weight_mask = batch["weight_valid_mask"].to(
                device=device, dtype=torch.bool, non_blocking=True
            )
            text_mask = batch["text_attention_mask"].to(
                device=device, dtype=torch.bool, non_blocking=True
            )
            # Tokenizer masks are right padded. Trimming to the last valid
            # position reduces joint-attention memory without changing outputs.
            last_valid = int(text_mask.any(dim=0).nonzero()[-1].item()) + 1
            text = text[:, :last_valid]
            text_mask = text_mask[:, :last_valid]
            targets = batch["targets"].to(
                device=device, dtype=torch.float32, non_blocking=True
            )
            with _autocast_context(amp_mode):
                prediction = model(weights, text, weight_mask, text_mask)
                loss = _masked_mse(prediction, targets, target_mask)
            count = weights.shape[0]
            if training:
                # Accumulate sums, then normalize gradients by the exact number
                # of examples in the group. This also handles the final short
                # batch without underweighting it.
                backward_loss = loss * count
                if scaler is not None:
                    scaler.scale(backward_loss).backward()
                else:
                    backward_loss.backward()
                accumulated_batches += 1
                accumulated_examples += count
                is_last_batch = batch_index + 1 == len(loader)
                if (
                    accumulated_batches == gradient_accumulation_steps
                    or is_last_batch
                ):
                    if scaler is not None:
                        scaler.unscale_(optimizer)
                    for parameter in model.parameters():
                        if parameter.grad is not None:
                            parameter.grad.div_(accumulated_examples)
                    if gradient_clip_norm is not None:
                        torch.nn.utils.clip_grad_norm_(
                            model.parameters(), gradient_clip_norm
                        )
                    if scaler is not None:
                        scaler.step(optimizer)
                        scaler.update()
                    else:
                        optimizer.step()
                    optimizer.zero_grad(set_to_none=True)
                    accumulated_batches = 0
                    accumulated_examples = 0
            total_loss += float(loss.detach().cpu()) * count
            total_examples += count
    if total_examples == 0:
        raise ValueError("Dataset must not be empty")
    return total_loss / total_examples


def _evaluate_curve_nrmse(
    model: JointTransformerRegressor,
    loader: DataLoader,
    device: torch.device,
    target_mask: torch.Tensor,
    amp_mode: str,
) -> float:
    """Compute meaningful macro-cell NRMSE from standardized predictions."""

    model.eval()
    squared_error_sum = torch.zeros(TARGET_SHAPE, dtype=torch.float64)
    total_examples = 0
    with torch.inference_mode():
        for batch in loader:
            if "targets" not in batch:
                raise ValueError("Curve evaluation datasets must contain targets")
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
            text = text[:, :last_valid]
            text_mask = text_mask[:, :last_valid]
            targets = batch["targets"].to(
                device=device, dtype=torch.float32, non_blocking=True
            )
            with _autocast_context(amp_mode):
                predictions = model(weights, text, weight_mask, text_mask)
            squared_error_sum += (
                (predictions.float() - targets).square().sum(dim=0).double().cpu()
            )
            total_examples += int(weights.shape[0])
    if total_examples == 0:
        raise ValueError("Dataset must not be empty")
    cell_nrmse = torch.sqrt(squared_error_sum / total_examples)
    return float(cell_nrmse[target_mask.cpu()].mean())


def train_joint_transformer(
    train_data: IndexedJointDataset,
    validation_data: Optional[IndexedJointDataset] = None,
    *,
    model_config: Optional[JointTransformerConfig] = None,
    initial_model: Optional[JointTransformerRegressor] = None,
    seed: int = 42,
    batch_size: int = 16,
    learning_rate: float = 3e-4,
    weight_decay: float = 1e-4,
    gradient_clip_norm: Optional[float] = 1.0,
    gradient_accumulation_steps: int = 1,
    max_epochs: int = 300,
    patience: int = 25,
    early_stopping: bool = True,
    fixed_epochs: Optional[int] = None,
    device: str = "auto",
    amp_mode: str = "auto",
    wandb_run: Optional[Any] = None,
    checkpoint_callback: Optional[
        Callable[[int, JointTransformerRegressor], None]
    ] = None,
) -> JointTrainingResult:
    """Train with optional validation curve-NRMSE early stopping."""

    config = model_config or train_data.model_config
    if config != train_data.model_config:
        raise ValueError("model_config does not match train_data.model_config")
    if train_data.targets is None:
        raise ValueError("train_data must contain standardized targets")
    if validation_data is not None:
        if validation_data.targets is None:
            raise ValueError("validation_data must contain standardized targets")
        if validation_data.model_config != config:
            raise ValueError("validation_data model_config does not match model_config")
    if fixed_epochs is None and validation_data is None:
        raise ValueError("validation_data is required when fixed_epochs is not set")
    if fixed_epochs is not None and fixed_epochs <= 0:
        raise ValueError("fixed_epochs must be positive")
    if max_epochs <= 0:
        raise ValueError("max_epochs must be positive")
    if patience <= 0:
        raise ValueError("patience must be positive")
    if batch_size <= 0:
        raise ValueError("batch_size must be positive")
    if learning_rate <= 0:
        raise ValueError("learning_rate must be positive")
    if weight_decay < 0:
        raise ValueError("weight_decay must be non-negative")
    if gradient_clip_norm is not None and gradient_clip_norm <= 0:
        raise ValueError("gradient_clip_norm must be positive or None")
    if gradient_accumulation_steps <= 0:
        raise ValueError("gradient_accumulation_steps must be positive")

    seed_everything(seed)
    torch_device = resolve_device(device)
    actual_amp_mode = resolve_amp_mode(amp_mode, torch_device)
    if initial_model is None:
        model = JointTransformerRegressor(config)
    else:
        if initial_model.config != config:
            raise ValueError("initial_model config does not match model_config")
        model = initial_model
    model = model.to(torch_device)
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=learning_rate, weight_decay=weight_decay
    )
    scaler = None
    if actual_amp_mode == "float16":
        scaler = torch.amp.GradScaler("cuda")
    target_mask = torch.from_numpy(meaningful_target_mask()).to(torch_device)
    pin_memory = torch_device.type == "cuda"
    train_loader = _data_loader(
        train_data, batch_size, True, seed, pin_memory
    )
    train_evaluation_loader = _data_loader(
        train_data, batch_size, False, seed, pin_memory
    )
    validation_loader = None
    if validation_data is not None:
        validation_loader = _data_loader(
            validation_data, batch_size, False, seed, pin_memory
        )

    epoch_limit = fixed_epochs if fixed_epochs is not None else max_epochs
    history: List[Dict[str, float]] = []
    best_state = None
    best_epoch = 0
    best_validation_curve_nrmse = float("inf")
    epochs_without_improvement = 0

    for epoch in range(1, epoch_limit + 1):
        train_loss = _run_epoch(
            model,
            train_loader,
            torch_device,
            target_mask,
            actual_amp_mode,
            optimizer,
            scaler,
            gradient_clip_norm,
            gradient_accumulation_steps,
        )
        record: Dict[str, float] = {
            "epoch": float(epoch),
            "train_loss": train_loss,
            "train_curve_nrmse": _evaluate_curve_nrmse(
                model,
                train_evaluation_loader,
                torch_device,
                target_mask,
                actual_amp_mode,
            ),
        }
        if validation_loader is not None:
            validation_curve_nrmse = _evaluate_curve_nrmse(
                model,
                validation_loader,
                torch_device,
                target_mask,
                actual_amp_mode,
            )
            record["validation_curve_nrmse"] = validation_curve_nrmse
            if validation_curve_nrmse < best_validation_curve_nrmse - 1e-10:
                best_validation_curve_nrmse = validation_curve_nrmse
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
            train_curve_nrmse=record["train_curve_nrmse"],
            validation_curve_nrmse=record.get("validation_curve_nrmse"),
        )
        if checkpoint_callback is not None:
            checkpoint_callback(epoch, model)
        if (
            fixed_epochs is None
            and early_stopping
            and epochs_without_improvement >= patience
        ):
            break

    # Fixed-epoch mode intentionally returns the final epoch.  Early-stopping
    # mode returns the best validation checkpoint.
    if fixed_epochs is None and early_stopping and best_state is not None:
        model.load_state_dict(best_state, strict=True)
    final_best_validation_curve_nrmse = (
        None
        if best_validation_curve_nrmse == float("inf")
        else best_validation_curve_nrmse
    )
    return JointTrainingResult(
        model=model,
        history=history,
        best_epoch=best_epoch,
        best_validation_curve_nrmse=final_best_validation_curve_nrmse,
        best_state_dict=best_state,
        amp_mode=actual_amp_mode,
    )


def predict_joint_transformer(
    model: JointTransformerRegressor,
    data: IndexedJointDataset,
    *,
    batch_size: int = 64,
    device: str = "auto",
    amp_mode: str = "auto",
) -> np.ndarray:
    """Predict standardized curves in dataset sample order."""

    if batch_size <= 0:
        raise ValueError("batch_size must be positive")
    _model_dataset_compatible(model, data)
    torch_device = resolve_device(device)
    actual_amp_mode = resolve_amp_mode(amp_mode, torch_device)
    model.to(torch_device)
    model.eval()
    loader = _data_loader(
        data,
        batch_size=batch_size,
        shuffle=False,
        seed=0,
        pin_memory=torch_device.type == "cuda",
    )
    outputs = []
    with torch.inference_mode():
        for batch in loader:
            weights = batch["weight_features"].to(
                device=torch_device, dtype=torch.float32, non_blocking=True
            )
            text = batch["text_tokens"].to(
                device=torch_device, dtype=torch.float32, non_blocking=True
            )
            weight_mask = batch["weight_valid_mask"].to(
                device=torch_device, dtype=torch.bool, non_blocking=True
            )
            text_mask = batch["text_attention_mask"].to(
                device=torch_device, dtype=torch.bool, non_blocking=True
            )
            last_valid = int(text_mask.any(dim=0).nonzero()[-1].item()) + 1
            text = text[:, :last_valid]
            text_mask = text_mask[:, :last_valid]
            with _autocast_context(actual_amp_mode):
                prediction = model(weights, text, weight_mask, text_mask)
            outputs.append(prediction.float().cpu().numpy())
    return np.concatenate(outputs, axis=0).reshape((len(data),) + TARGET_SHAPE)


def _architecture_dict(config: JointTransformerConfig) -> Dict[str, Any]:
    value = asdict(config)
    value["scales"] = list(config.scales)
    return value


def save_joint_model(
    output_dir: Path,
    model: JointTransformerRegressor,
    *,
    training_sample_count: int,
    training_model_count: int,
    seed: int,
    epochs: int,
) -> None:
    """Save a portable model state and its complete architecture contract."""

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
            "method": "joint_transformer",
            "architecture": _architecture_dict(model.config),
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


def _config_from_architecture(value: Any) -> JointTransformerConfig:
    if not isinstance(value, dict):
        raise ValueError("Joint Transformer architecture must be a JSON object")
    expected_keys = {field.name for field in fields(JointTransformerConfig)}
    actual_keys = set(value)
    if actual_keys != expected_keys:
        raise ValueError(
            "Joint Transformer architecture keys differ: missing={}, unexpected={}".format(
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
        config = JointTransformerConfig(**kwargs)
    except (TypeError, ValueError) as exc:
        raise ValueError("Invalid Joint Transformer architecture: {}".format(exc)) from exc
    if _architecture_dict(config) != value:
        raise ValueError("Joint Transformer architecture was not serialized canonically")
    return config


def load_joint_model(
    model_dir: Path,
    *,
    expected_config: Optional[JointTransformerConfig] = None,
) -> Tuple[JointTransformerRegressor, dict]:
    """Load a checkpoint after strict schema, architecture and state validation."""

    model_dir = Path(model_dir)
    with (model_dir / "model_config.json").open("r", encoding="utf-8") as handle:
        metadata = json.load(handle)
    if not isinstance(metadata, dict):
        raise ValueError("Joint Transformer model_config.json must contain an object")
    if metadata.get("schema_version") != CHECKPOINT_SCHEMA:
        raise ValueError("Unsupported Joint Transformer model schema in {}".format(model_dir))
    if metadata.get("method") != "joint_transformer":
        raise ValueError("Unexpected method in Joint Transformer checkpoint")
    if metadata.get("target_scales") != list(SCALES):
        raise ValueError("Checkpoint target scale ordering does not match this package")
    if metadata.get("target_metrics") != list(METRICS):
        raise ValueError("Checkpoint target metric ordering does not match this package")
    config = _config_from_architecture(metadata.get("architecture"))
    if tuple(config.scales) != SCALES or config.num_metrics != len(METRICS):
        raise ValueError("Checkpoint architecture does not implement the canonical target grid")
    if expected_config is not None and config != expected_config:
        raise ValueError("Checkpoint architecture does not match expected_config")

    model = JointTransformerRegressor(config)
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
        raise ValueError("Checkpoint scale query ordering does not match its architecture")
    model.eval()
    return model, metadata
