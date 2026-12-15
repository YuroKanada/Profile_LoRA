"""Data loading and leakage-safe LoRA-level splitting."""

import hashlib
import random
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Iterable, List, Mapping, Optional, Sequence, Set, Tuple

import numpy as np

from .constants import METRICS, PROMPT_TYPES, SCALES, TARGET_FIELDS, TARGET_SHAPE
from .io_utils import iter_jsonl, write_json


@dataclass(frozen=True)
class CurveSample:
    """One (LoRA, prompt) example with a [scale, metric] target."""

    model_id: str
    prompt_type: str
    prompt: str
    target: np.ndarray

    @property
    def key(self) -> Tuple[str, str]:
        return self.model_id, self.prompt_type


@dataclass(frozen=True)
class LoraSplit:
    seed: int
    validation_fraction: float
    train_model_ids: Tuple[str, ...]
    validation_model_ids: Tuple[str, ...]

    def to_dict(self) -> dict:
        all_ids = sorted(self.train_model_ids + self.validation_model_ids)
        return {
            "schema_version": "bigcomp-lora-split-v1",
            "seed": self.seed,
            "validation_fraction": self.validation_fraction,
            "model_count": len(all_ids),
            "model_ids_sha256": _ids_sha256(all_ids),
            "train_model_count": len(self.train_model_ids),
            "validation_model_count": len(self.validation_model_ids),
            "train_model_ids": list(self.train_model_ids),
            "validation_model_ids": list(self.validation_model_ids),
        }


def _ids_sha256(model_ids: Sequence[str]) -> str:
    payload = "\n".join(sorted(str(value) for value in model_ids)).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def load_prompt_lookup(path: Path) -> Dict[Tuple[str, str], str]:
    """Load prompt text keyed by (model_id, prompt_type)."""

    lookup: Dict[Tuple[str, str], str] = {}
    for row in iter_jsonl(Path(path)):
        if "model_id" not in row or "prompts" not in row:
            raise ValueError("Prompt row must contain model_id and prompts")
        model_id = str(row["model_id"])
        prompts = row["prompts"]
        if not isinstance(prompts, dict):
            raise ValueError("prompts must be an object for model_id {}".format(model_id))
        for prompt_type in PROMPT_TYPES:
            if prompt_type not in prompts:
                raise ValueError(
                    "Missing prompt type {} for model_id {}".format(prompt_type, model_id)
                )
            prompt = prompts[prompt_type]
            if not isinstance(prompt, str) or not prompt.strip():
                raise ValueError(
                    "Prompt {} for model_id {} must be non-empty text".format(
                        prompt_type, model_id
                    )
                )
            key = (model_id, prompt_type)
            if key in lookup:
                raise ValueError("Duplicate prompt key: {}".format(key))
            lookup[key] = prompt
    return lookup


def _target_from_row(row: Mapping[str, object], source: Path) -> np.ndarray:
    row_scales = row.get("scales")
    if row_scales is None or len(row_scales) != len(SCALES):  # type: ignore[arg-type]
        raise ValueError("Invalid scales in {}".format(source))
    if not np.allclose(np.asarray(row_scales, dtype=np.float64), SCALES):
        raise ValueError("Unexpected scale values in {}: {}".format(source, row_scales))

    columns = []
    for metric in METRICS:
        field = TARGET_FIELDS[metric]
        if field not in row:
            raise ValueError("Missing target field {} in {}".format(field, source))
        values = np.asarray(row[field], dtype=np.float64)
        if values.shape != (len(SCALES),):
            raise ValueError(
                "{} must have shape ({},), got {}".format(field, len(SCALES), values.shape)
            )
        columns.append(values)
    target = np.stack(columns, axis=1)
    if target.shape != TARGET_SHAPE or not np.isfinite(target).all():
        raise ValueError("Target contains invalid shape or non-finite values in {}".format(source))
    return target


def load_curve_dataset(curves_path: Path, prompts_path: Path) -> List[CurveSample]:
    """Join teacher curves with prompt text and validate the complete schema."""

    curves_path = Path(curves_path)
    prompt_lookup = load_prompt_lookup(Path(prompts_path))
    samples: List[CurveSample] = []
    seen: Set[Tuple[str, str]] = set()

    for row in iter_jsonl(curves_path):
        if "model_id" not in row or "prompt_type" not in row:
            raise ValueError("Curve row must contain model_id and prompt_type")
        model_id = str(row["model_id"])
        prompt_type = str(row["prompt_type"])
        if prompt_type not in PROMPT_TYPES:
            raise ValueError("Unexpected prompt_type: {}".format(prompt_type))
        key = (model_id, prompt_type)
        if key in seen:
            raise ValueError("Duplicate curve key: {}".format(key))
        if key not in prompt_lookup:
            raise ValueError("No prompt text found for curve key {}".format(key))
        seen.add(key)
        samples.append(
            CurveSample(
                model_id=model_id,
                prompt_type=prompt_type,
                prompt=prompt_lookup[key],
                target=_target_from_row(row, curves_path),
            )
        )

    if not samples:
        raise ValueError("No curve samples found in {}".format(curves_path))
    return samples


def create_lora_split(
    samples: Sequence[CurveSample], validation_fraction: float = 0.2, seed: int = 42
) -> LoraSplit:
    """Split model IDs, never individual prompts, into train and validation."""

    if not 0.0 < validation_fraction < 1.0:
        raise ValueError("validation_fraction must be strictly between 0 and 1")
    model_ids = sorted({sample.model_id for sample in samples})
    if len(model_ids) < 2:
        raise ValueError("At least two model IDs are required to create a split")
    shuffled = list(model_ids)
    random.Random(seed).shuffle(shuffled)
    validation_count = max(1, min(len(shuffled) - 1, round(len(shuffled) * validation_fraction)))
    validation_ids = tuple(sorted(shuffled[:validation_count]))
    train_ids = tuple(sorted(shuffled[validation_count:]))
    return LoraSplit(
        seed=seed,
        validation_fraction=validation_fraction,
        train_model_ids=train_ids,
        validation_model_ids=validation_ids,
    )


def save_lora_split(path: Path, split: LoraSplit) -> None:
    write_json(Path(path), split.to_dict())


def load_lora_split(path: Path, samples: Optional[Sequence[CurveSample]] = None) -> LoraSplit:
    import json

    path = Path(path)
    with path.open("r", encoding="utf-8") as handle:
        value = json.load(handle)
    if value.get("schema_version") != "bigcomp-lora-split-v1":
        raise ValueError("Unsupported split schema in {}".format(path))
    split = LoraSplit(
        seed=int(value["seed"]),
        validation_fraction=float(value["validation_fraction"]),
        train_model_ids=tuple(str(item) for item in value["train_model_ids"]),
        validation_model_ids=tuple(str(item) for item in value["validation_model_ids"]),
    )
    train_set = set(split.train_model_ids)
    validation_set = set(split.validation_model_ids)
    if train_set & validation_set:
        raise ValueError("Train and validation model IDs overlap in {}".format(path))
    if samples is not None:
        observed = {sample.model_id for sample in samples}
        expected = train_set | validation_set
        if observed != expected:
            raise ValueError(
                "Split model IDs do not match dataset (missing={}, extra={})".format(
                    sorted(observed - expected), sorted(expected - observed)
                )
            )
        expected_hash = value.get("model_ids_sha256")
        if expected_hash and expected_hash != _ids_sha256(sorted(observed)):
            raise ValueError("Split model ID hash mismatch in {}".format(path))
    return split


def select_model_ids(
    samples: Sequence[CurveSample], model_ids: Iterable[str]
) -> List[CurveSample]:
    selected = {str(model_id) for model_id in model_ids}
    return [sample for sample in samples if sample.model_id in selected]


def stack_targets(samples: Sequence[CurveSample]) -> np.ndarray:
    if not samples:
        raise ValueError("Cannot stack an empty sample collection")
    values = np.stack([sample.target for sample in samples], axis=0)
    expected = (len(samples),) + TARGET_SHAPE
    if values.shape != expected:
        raise ValueError("Expected target shape {}, got {}".format(expected, values.shape))
    return values
