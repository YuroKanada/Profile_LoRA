"""Input-free mean response-curve baseline."""

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Sequence

import numpy as np

from ..constants import METRICS, SCALES, TARGET_SHAPE
from ..data import CurveSample, stack_targets
from ..io_utils import write_json


@dataclass(frozen=True)
class GlobalMeanModel:
    mean_curve: np.ndarray
    training_sample_count: int
    training_model_count: int

    @classmethod
    def fit(cls, samples: Sequence[CurveSample]) -> "GlobalMeanModel":
        targets = stack_targets(samples)
        return cls(
            mean_curve=targets.mean(axis=0),
            training_sample_count=len(samples),
            training_model_count=len({sample.model_id for sample in samples}),
        )

    def predict(self, sample_count: int) -> np.ndarray:
        if sample_count < 0:
            raise ValueError("sample_count cannot be negative")
        return np.repeat(self.mean_curve[None, :, :], sample_count, axis=0)

    def to_dict(self) -> dict:
        return {
            "schema_version": "bigcomp-global-mean-v1",
            "method": "global_mean",
            "scales": list(SCALES),
            "metrics": list(METRICS),
            "training_sample_count": self.training_sample_count,
            "training_model_count": self.training_model_count,
            "mean_curve": self.mean_curve.tolist(),
        }

    def save(self, path: Path) -> None:
        write_json(Path(path), self.to_dict())

    @classmethod
    def load(cls, path: Path) -> "GlobalMeanModel":
        with Path(path).open("r", encoding="utf-8") as handle:
            value = json.load(handle)
        if value.get("schema_version") != "bigcomp-global-mean-v1":
            raise ValueError("Unsupported global mean schema in {}".format(path))
        if tuple(value.get("scales", ())) != SCALES or tuple(value.get("metrics", ())) != METRICS:
            raise ValueError("Global mean target ordering does not match this package")
        mean_curve = np.asarray(value["mean_curve"], dtype=np.float64)
        if mean_curve.shape != TARGET_SHAPE:
            raise ValueError("Invalid mean curve shape: {}".format(mean_curve.shape))
        return cls(
            mean_curve=mean_curve,
            training_sample_count=int(value["training_sample_count"]),
            training_model_count=int(value["training_model_count"]),
        )
