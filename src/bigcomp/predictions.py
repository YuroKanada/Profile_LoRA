"""Portable prediction JSONL format shared by all methods."""

from pathlib import Path
from typing import List, Sequence, Tuple

import numpy as np

from .constants import METRICS, SCALES, TARGET_SHAPE
from .data import CurveSample
from .io_utils import iter_jsonl, write_jsonl


def write_predictions(
    path: Path,
    samples: Sequence[CurveSample],
    predictions: np.ndarray,
    method: str,
) -> None:
    predictions = np.asarray(predictions, dtype=np.float64)
    expected_shape = (len(samples),) + TARGET_SHAPE
    if predictions.shape != expected_shape:
        raise ValueError("Expected prediction shape {}, got {}".format(expected_shape, predictions.shape))

    rows = []
    for sample, prediction in zip(samples, predictions):
        rows.append(
            {
                "schema_version": "bigcomp-prediction-v1",
                "method": method,
                "model_id": sample.model_id,
                "prompt_type": sample.prompt_type,
                "scales": list(SCALES),
                "metrics": list(METRICS),
                "target": sample.target.tolist(),
                "prediction": prediction.tolist(),
            }
        )
    write_jsonl(Path(path), rows)


def read_prediction_arrays(path: Path) -> Tuple[np.ndarray, np.ndarray]:
    targets: List[np.ndarray] = []
    predictions: List[np.ndarray] = []
    for row in iter_jsonl(Path(path)):
        if row.get("schema_version") != "bigcomp-prediction-v1":
            raise ValueError("Unsupported prediction schema in {}".format(path))
        if tuple(row.get("scales", ())) != SCALES or tuple(row.get("metrics", ())) != METRICS:
            raise ValueError("Prediction target ordering does not match this package")
        target = np.asarray(row["target"], dtype=np.float64)
        prediction = np.asarray(row["prediction"], dtype=np.float64)
        if target.shape != TARGET_SHAPE or prediction.shape != TARGET_SHAPE:
            raise ValueError("Invalid target or prediction shape in {}".format(path))
        targets.append(target)
        predictions.append(prediction)
    if not targets:
        raise ValueError("No predictions found in {}".format(path))
    return np.stack(targets, axis=0), np.stack(predictions, axis=0)
