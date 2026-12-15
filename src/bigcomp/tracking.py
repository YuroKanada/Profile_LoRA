"""Optional Weights & Biases integration."""

from pathlib import Path
from typing import Any, Dict, Optional, Sequence


def init_wandb_run(
    *,
    project: str,
    entity: Optional[str],
    mode: str,
    name: str,
    group: Optional[str],
    job_type: str,
    config: Dict[str, Any],
    output_dir: Path,
    tags: Optional[Sequence[str]] = None,
) -> Optional[Any]:
    if mode == "disabled":
        return None
    import wandb

    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    kwargs = {
        "project": project,
        "mode": mode,
        "name": name,
        "group": group,
        "job_type": job_type,
        "config": config,
        "dir": str(output_dir),
        "settings": wandb.Settings(init_timeout=60),
        "reinit": "finish_previous",
        "tags": (
            list(tags)
            if tags is not None
            else ["prompt-only", "dreamshaper-8", job_type]
        ),
    }
    if entity:
        kwargs["entity"] = entity
    run = wandb.init(**kwargs)
    # Epoch curves are useful as charts but their last values should not create
    # extra result columns. Final comparable values are written explicitly by
    # ``update_regression_summary``.
    run.define_metric("epoch", hidden=True, summary="none")
    for metric_pattern in ("train/*", "val/*", "validation/*", "diagnostics/*"):
        run.define_metric(
            metric_pattern,
            step_metric="epoch",
            summary="none",
        )
    run.define_metric("checkpoint/epoch", hidden=True, summary="none")
    run.define_metric(
        "checkpoint_eval/*",
        step_metric="checkpoint/epoch",
        summary="none",
    )
    return run


def log_training_epoch(
    run: Optional[Any],
    *,
    epoch: int,
    train_masked_standardized_mse: float,
    validation_masked_standardized_mse: Optional[float] = None,
    gradient_norm_before_clip: Optional[float] = None,
    peak_gpu_memory_mb: Optional[float] = None,
) -> None:
    """Log the small, shared set of training curves used by every method."""

    if run is None:
        return
    payload = {
        "epoch": int(epoch),
        "train/masked_standardized_mse": float(train_masked_standardized_mse),
    }
    if validation_masked_standardized_mse is not None:
        payload["validation/masked_standardized_mse"] = float(
            validation_masked_standardized_mse
        )
    if gradient_norm_before_clip is not None:
        payload["diagnostics/gradient_norm_before_clip"] = float(
            gradient_norm_before_clip
        )
    if peak_gpu_memory_mb is not None:
        payload["diagnostics/peak_gpu_memory_gib"] = float(
            peak_gpu_memory_mb / 1024.0
        )
    run.log(payload, step=epoch)


def log_joint_curve_epoch(
    run: Optional[Any],
    *,
    epoch: int,
    train_loss: float,
    train_curve_nrmse: Optional[float],
    validation_curve_nrmse: Optional[float] = None,
) -> None:
    """Log exactly the three quantities used to monitor the proposed method."""

    if run is None:
        return
    payload = {"epoch": int(epoch), "train/loss": float(train_loss)}
    if train_curve_nrmse is not None:
        payload["train/curve_nrmse"] = float(train_curve_nrmse)
    if validation_curve_nrmse is not None:
        payload["val/curve_nrmse"] = float(validation_curve_nrmse)
    run.log(payload, step=epoch)


def update_regression_summary(
    run: Optional[Any],
    *,
    report: Dict[str, Any],
    best_epoch: int,
    best_validation_loss: Optional[float],
    artifact_dir: Path,
    amp_mode: Optional[str] = None,
) -> None:
    """Write final comparable results as summary values, not chart points."""

    if run is None:
        return
    primary_section, primary_name = report["primary_metric"].split(".", 1)
    run.summary["result/primary_macro_cell_nrmse"] = float(
        report[primary_section][primary_name]
    )
    for metric, values in report["per_metric"].items():
        run.summary[
            "result/per_metric/{}/macro_cell_nrmse".format(metric)
        ] = float(values["meaningful_macro_cell_nrmse"])
    run.summary["selection/best_epoch"] = int(best_epoch)
    if best_validation_loss is not None:
        run.summary["selection/best_validation_masked_standardized_mse"] = float(
            best_validation_loss
        )
    if amp_mode is not None:
        run.summary["run/amp_mode"] = amp_mode
    run.summary["run/artifact_dir"] = str(Path(artifact_dir).resolve())
