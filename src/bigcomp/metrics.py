"""Shared regression metrics for all baseline methods."""

from typing import Any, Dict, Optional

import numpy as np

from .constants import METRICS, SCALES, TARGET_SHAPE
from .targets import meaningful_target_mask


def _finite_or_none(value: float) -> Optional[float]:
    return float(value) if np.isfinite(value) else None


def _pearson(target: np.ndarray, prediction: np.ndarray) -> Optional[float]:
    target = np.asarray(target, dtype=np.float64).reshape(-1)
    prediction = np.asarray(prediction, dtype=np.float64).reshape(-1)
    if target.size < 2 or np.std(target) == 0.0 or np.std(prediction) == 0.0:
        return None
    return _finite_or_none(float(np.corrcoef(target, prediction)[0, 1]))


def _r2(target: np.ndarray, prediction: np.ndarray) -> Optional[float]:
    target = np.asarray(target, dtype=np.float64).reshape(-1)
    prediction = np.asarray(prediction, dtype=np.float64).reshape(-1)
    denominator = float(np.sum((target - target.mean()) ** 2))
    if denominator == 0.0:
        return None
    return _finite_or_none(1.0 - float(np.sum((target - prediction) ** 2)) / denominator)


def _basic_metrics(target: np.ndarray, prediction: np.ndarray) -> Dict[str, Any]:
    error = np.asarray(prediction, dtype=np.float64) - np.asarray(target, dtype=np.float64)
    return {
        "mae": float(np.mean(np.abs(error))),
        "rmse": float(np.sqrt(np.mean(error ** 2))),
        "r2": _r2(target, prediction),
        "pearson": _pearson(target, prediction),
    }


def _macro_cell_r2(
    targets: np.ndarray, predictions: np.ndarray, target_mask: np.ndarray
) -> Optional[float]:
    """Mean cell-wise R², excluding structural/non-variable target cells.

    Unlike flattening all target values before computing R², this gives every
    (scale, metric) prediction task equal weight.  It is therefore the R²
    counterpart of meaningful macro-cell NRMSE used for model selection.
    """

    values = []
    for scale_index in range(targets.shape[1]):
        for metric_index in range(targets.shape[2]):
            if not target_mask[scale_index, metric_index]:
                continue
            value = _r2(
                targets[:, scale_index, metric_index],
                predictions[:, scale_index, metric_index],
            )
            if value is not None:
                values.append(value)
    return _finite_or_none(float(np.mean(values))) if values else None


def evaluate_arrays(
    targets: np.ndarray, predictions: np.ndarray, train_scale: np.ndarray
) -> Dict[str, Any]:
    """Evaluate [sample, scale, metric] arrays using train-only target scales."""

    targets = np.asarray(targets, dtype=np.float64)
    predictions = np.asarray(predictions, dtype=np.float64)
    train_scale = np.asarray(train_scale, dtype=np.float64)
    if targets.shape != predictions.shape:
        raise ValueError(
            "Target/prediction shape mismatch: {} vs {}".format(targets.shape, predictions.shape)
        )
    if targets.ndim != 3 or targets.shape[1:] != TARGET_SHAPE:
        raise ValueError("Expected arrays with shape [N, {}, {}]".format(*TARGET_SHAPE))
    if train_scale.shape != TARGET_SHAPE or np.any(train_scale <= 0.0):
        raise ValueError("train_scale must be positive with shape {}".format(TARGET_SHAPE))
    if not np.isfinite(targets).all() or not np.isfinite(predictions).all():
        raise ValueError("Targets and predictions must be finite")

    normalized_error = (predictions - targets) / train_scale[None, :, :]
    cell_nrmse = np.sqrt(np.mean(normalized_error ** 2, axis=0))
    target_mask = meaningful_target_mask()
    per_cell: Dict[str, Dict[str, Any]] = {}
    for scale_index, scale in enumerate(SCALES):
        scale_key = str(scale)
        per_cell[scale_key] = {}
        for metric_index, metric in enumerate(METRICS):
            values = _basic_metrics(
                targets[:, scale_index, metric_index],
                predictions[:, scale_index, metric_index],
            )
            values["nrmse"] = float(cell_nrmse[scale_index, metric_index])
            per_cell[scale_key][metric] = values

    per_metric: Dict[str, Dict[str, Any]] = {}
    for metric_index, metric in enumerate(METRICS):
        values = _basic_metrics(targets[:, :, metric_index], predictions[:, :, metric_index])
        metric_error = normalized_error[:, :, metric_index]
        meaningful_scales = target_mask[:, metric_index]
        values["normalized_rmse"] = float(np.sqrt(np.mean(metric_error ** 2)))
        values["macro_cell_nrmse"] = float(np.mean(cell_nrmse[:, metric_index]))
        values["meaningful_normalized_rmse"] = float(
            np.sqrt(np.mean(metric_error[:, meaningful_scales] ** 2))
        )
        values["meaningful_macro_cell_nrmse"] = float(
            np.mean(cell_nrmse[meaningful_scales, metric_index])
        )
        values["meaningful_macro_cell_r2"] = _macro_cell_r2(
            targets[:, :, metric_index : metric_index + 1],
            predictions[:, :, metric_index : metric_index + 1],
            target_mask[:, metric_index : metric_index + 1],
        )
        per_metric[metric] = values

    aggregate = _basic_metrics(targets, predictions)
    aggregate.update(
        {
            "normalized_rmse": float(np.sqrt(np.mean(normalized_error ** 2))),
            "macro_cell_nrmse": float(np.mean(cell_nrmse)),
            "meaningful_normalized_rmse": float(
                np.sqrt(np.mean(normalized_error[:, target_mask] ** 2))
            ),
            "meaningful_macro_cell_nrmse": float(np.mean(cell_nrmse[target_mask])),
            "meaningful_macro_cell_r2": _macro_cell_r2(
                targets, predictions, target_mask
            ),
        }
    )
    return {
        "schema_version": "bigcomp-regression-metrics-v1",
        "sample_count": int(targets.shape[0]),
        "scales": list(SCALES),
        "metrics": list(METRICS),
        "primary_metric": "aggregate.meaningful_macro_cell_nrmse",
        "excluded_from_primary": [
            {"scale": 0.0, "metric": "dinov3_effect_to_scale0", "reason": "structural zero"}
        ],
        "aggregate": aggregate,
        "per_metric": per_metric,
        "per_scale_metric": per_cell,
    }
