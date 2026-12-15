"""Train-only target standardization."""

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from .constants import METRICS, SCALES, TARGET_SHAPE
from .io_utils import write_json


@dataclass(frozen=True)
class TargetStandardizer:
    mean: np.ndarray
    std: np.ndarray
    scale: np.ndarray
    epsilon: float = 1e-8

    @classmethod
    def fit(cls, targets: np.ndarray, epsilon: float = 1e-8) -> "TargetStandardizer":
        targets = np.asarray(targets, dtype=np.float64)
        if targets.ndim != 3 or targets.shape[1:] != TARGET_SHAPE:
            raise ValueError("Expected targets with shape [N, {}, {}]".format(*TARGET_SHAPE))
        if targets.shape[0] == 0 or not np.isfinite(targets).all():
            raise ValueError("Targets must be non-empty and finite")
        mean = targets.mean(axis=0)
        std = targets.std(axis=0, ddof=0)
        scale = np.where(std > epsilon, std, 1.0)
        return cls(mean=mean, std=std, scale=scale, epsilon=epsilon)

    def transform(self, targets: np.ndarray) -> np.ndarray:
        return (np.asarray(targets, dtype=np.float64) - self.mean) / self.scale

    def inverse_transform(self, targets: np.ndarray) -> np.ndarray:
        return np.asarray(targets, dtype=np.float64) * self.scale + self.mean

    def to_dict(self) -> dict:
        return {
            "schema_version": "bigcomp-target-standardizer-v1",
            "scales": list(SCALES),
            "metrics": list(METRICS),
            "epsilon": self.epsilon,
            "mean": self.mean.tolist(),
            "std": self.std.tolist(),
            "scale": self.scale.tolist(),
        }

    def save(self, path: Path) -> None:
        write_json(Path(path), self.to_dict())

    @classmethod
    def load(cls, path: Path) -> "TargetStandardizer":
        with Path(path).open("r", encoding="utf-8") as handle:
            value = json.load(handle)
        if value.get("schema_version") != "bigcomp-target-standardizer-v1":
            raise ValueError("Unsupported standardizer schema in {}".format(path))
        if tuple(value.get("scales", ())) != SCALES or tuple(value.get("metrics", ())) != METRICS:
            raise ValueError("Standardizer target ordering does not match this package")
        return cls(
            mean=np.asarray(value["mean"], dtype=np.float64),
            std=np.asarray(value["std"], dtype=np.float64),
            scale=np.asarray(value["scale"], dtype=np.float64),
            epsilon=float(value["epsilon"]),
        )
