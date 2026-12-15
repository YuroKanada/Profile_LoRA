"""Raw LoRA factor loading for GLNet baselines.

The existing Joint Transformer consumes PCA projections of multiplied-out
updates.  GLNet instead requires the original low-rank factors so that its
equivariance is architectural rather than supplied by preprocessing.
"""

import json
from pathlib import Path
from typing import Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

import torch
from safetensors import safe_open

from ..io_utils import iter_jsonl
from ..models.glnet_conditioned import FactorPair


LayerShape = Tuple[int, int]


def load_category_order(path: Path) -> Tuple[str, ...]:
    with Path(path).open("r", encoding="utf-8") as handle:
        value = json.load(handle)
    if not isinstance(value, list) or not value:
        raise ValueError("category order must be a non-empty JSON list")
    categories = tuple(str(item) for item in value)
    if len(set(categories)) != len(categories):
        raise ValueError("category order contains duplicates")
    return categories


def _candidate_keys(category: str) -> Tuple[Tuple[str, str, str], ...]:
    """Return (down/A, up/B, alpha) names for common LoRA formats."""

    base = category if category.endswith(".") else category + "."
    return (
        (
            base + "lora_down.weight",
            base + "lora_up.weight",
            base + "alpha",
        ),
        (
            base + "lora_A.weight",
            base + "lora_B.weight",
            base + "alpha",
        ),
        (
            base + "lora.down.weight",
            base + "lora.up.weight",
            base + "alpha",
        ),
    )


def _find_factor_keys(keys: Iterable[str], category: str) -> Optional[Tuple[str, str, str]]:
    available = set(keys)
    for down_key, up_key, alpha_key in _candidate_keys(category):
        if down_key in available and up_key in available:
            return down_key, up_key, alpha_key
    return None


def _factor_dimensions(down_shape: Sequence[int], up_shape: Sequence[int]) -> LayerShape:
    if len(down_shape) < 2 or len(up_shape) < 2:
        raise ValueError("LoRA up/down tensors must have at least two dimensions")
    rank = int(down_shape[0])
    if rank <= 0 or int(up_shape[1]) != rank:
        raise ValueError(
            "LoRA rank mismatch between down {} and up {}".format(
                tuple(down_shape), tuple(up_shape)
            )
        )
    input_dim = 1
    for value in down_shape[1:]:
        input_dim *= int(value)
    output_dim = int(up_shape[0])
    for value in up_shape[2:]:
        output_dim *= int(value)
    return output_dim, input_dim


def _flatten_factors(down: torch.Tensor, up: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
    """Convert linear or convolution LoRA tensors to U:[n,r], V:[m,r]."""

    output_dim, input_dim = _factor_dimensions(down.shape, up.shape)
    rank = int(down.shape[0])
    # Down weights use rank as their first axis: [r, in, ...].
    v = down.reshape(rank, input_dim).transpose(0, 1)
    # Up weights use rank as their second axis: [out, r, ...].  Move that
    # rank axis last before flattening every non-rank convolution dimension.
    permutation = [0] + list(range(2, up.ndim)) + [1]
    u = up.permute(permutation).reshape(output_dim, rank)
    return u, v


class RawLoraRepository:
    """Resolve and load raw LoRA safetensors by model ID.

    By default, files must be named ``<model_id>.safetensors`` under ``root``.
    A JSONL manifest may instead map IDs to arbitrary paths using either the
    ``path`` or ``file_path`` field.  Relative paths are resolved under root.
    """

    def __init__(
        self,
        root: Path,
        categories: Sequence[str],
        path_manifest: Optional[Path] = None,
        validate_finite_once: bool = True,
    ) -> None:
        self.root = Path(root)
        self.categories = tuple(str(item) for item in categories)
        self._finite_validated: set[str] = set()
        self.validate_finite_once = bool(validate_finite_once)
        if not self.root.is_dir():
            raise FileNotFoundError("Raw LoRA directory does not exist: {}".format(root))
        self._paths: Dict[str, Path] = {}
        if path_manifest is not None:
            for row in iter_jsonl(Path(path_manifest)):
                if "model_id" not in row:
                    raise ValueError("Raw LoRA manifest row is missing model_id")
                raw_path = row.get("path", row.get("file_path"))
                if raw_path is None:
                    raise ValueError("Raw LoRA manifest row is missing path/file_path")
                model_id = str(row["model_id"])
                path = Path(str(raw_path))
                if not path.is_absolute():
                    path = self.root / path
                if model_id in self._paths:
                    raise ValueError("Duplicate raw LoRA model_id {}".format(model_id))
                self._paths[model_id] = path

    def path_for(self, model_id: str) -> Path:
        model_id = str(model_id)
        path = self._paths.get(model_id, self.root / (model_id + ".safetensors"))
        if not path.is_file():
            raise FileNotFoundError(
                "Raw LoRA for model {} was not found at {}".format(model_id, path)
            )
        return path

    def validate_model_ids(self, model_ids: Iterable[str]) -> None:
        missing = []
        for model_id in sorted({str(item) for item in model_ids}):
            try:
                self.path_for(model_id)
            except FileNotFoundError:
                missing.append(model_id)
        if missing:
            preview = missing[:20]
            suffix = " ..." if len(missing) > len(preview) else ""
            raise FileNotFoundError(
                "Missing {} raw LoRA files: {}{}".format(
                    len(missing), ", ".join(preview), suffix
                )
            )

    def infer_layer_shapes(self, model_ids: Iterable[str]) -> Tuple[LayerShape, ...]:
        """Infer fixed outer dimensions, scanning until every layer is observed."""

        observed: List[Optional[LayerShape]] = [None] * len(self.categories)
        for model_id in model_ids:
            path = self.path_for(str(model_id))
            with safe_open(str(path), framework="pt", device="cpu") as handle:
                keys = tuple(handle.keys())
                for index, category in enumerate(self.categories):
                    factor_keys = _find_factor_keys(keys, category)
                    if factor_keys is None:
                        continue
                    down_key, up_key, _ = factor_keys
                    shape = _factor_dimensions(
                        handle.get_slice(down_key).get_shape(),
                        handle.get_slice(up_key).get_shape(),
                    )
                    previous = observed[index]
                    if previous is not None and previous != shape:
                        raise ValueError(
                            "Layer {} outer shape changed from {} to {} in {}".format(
                                category, previous, shape, path
                            )
                        )
                    observed[index] = shape
            if all(value is not None for value in observed):
                break
        missing = [
            category
            for category, shape in zip(self.categories, observed)
            if shape is None
        ]
        if missing:
            raise ValueError(
                "Could not infer raw factor shapes for {} layers: {}".format(
                    len(missing), missing[:20]
                )
            )
        return tuple(value for value in observed if value is not None)

    def load(self, model_id: str) -> List[Optional[FactorPair]]:
        """Load all ordered factors for one LoRA on CPU.

        Factors keep their stored dtype until the model transfers them to its
        parameter dtype.  Finiteness is checked once per immutable source file,
        rather than rescanning every tensor on every training epoch.
        """

        path = self.path_for(model_id)
        validate_finite = self.validate_finite_once and str(model_id) not in self._finite_validated
        factors: List[Optional[FactorPair]] = []
        with safe_open(str(path), framework="pt", device="cpu") as handle:
            keys = tuple(handle.keys())
            for category in self.categories:
                factor_keys = _find_factor_keys(keys, category)
                if factor_keys is None:
                    factors.append(None)
                    continue
                down_key, up_key, alpha_key = factor_keys
                down = handle.get_tensor(down_key)
                up = handle.get_tensor(up_key)
                u, v = _flatten_factors(down, up)
                rank = int(down.shape[0])
                alpha = (
                    float(handle.get_tensor(alpha_key).reshape(()).item())
                    if alpha_key in keys
                    else float(rank)
                )
                alpha_over_rank = alpha / float(rank)
                if validate_finite and (
                    not torch.isfinite(u).all() or not torch.isfinite(v).all()
                ):
                    raise ValueError("Non-finite LoRA factors in {}".format(path))
                factors.append((u, v, alpha_over_rank))
        if validate_finite:
            self._finite_validated.add(str(model_id))
        return factors

    def load_layer(self, model_id: str, layer_index: int) -> Optional[FactorPair]:
        """Load one ordered LoRA update without materializing other layers.

        Weight-space baselines such as ProbeX operate on one selected model
        layer.  Reading every tensor in a safetensors checkpoint for that
        case makes a 264-layer validation sweep needlessly I/O-bound.
        """

        if layer_index < 0 or layer_index >= len(self.categories):
            raise IndexError("Invalid LoRA layer index {}".format(layer_index))
        path = self.path_for(model_id)
        category = self.categories[layer_index]
        with safe_open(str(path), framework="pt", device="cpu") as handle:
            keys = tuple(handle.keys())
            factor_keys = _find_factor_keys(keys, category)
            if factor_keys is None:
                return None
            down_key, up_key, alpha_key = factor_keys
            down = handle.get_tensor(down_key)
            up = handle.get_tensor(up_key)
            u, v = _flatten_factors(down, up)
            rank = int(down.shape[0])
            alpha = (
                float(handle.get_tensor(alpha_key).reshape(()).item())
                if alpha_key in keys
                else float(rank)
            )
        if self.validate_finite_once and str(model_id) not in self._finite_validated:
            if not torch.isfinite(u).all() or not torch.isfinite(v).all():
                raise ValueError("Non-finite LoRA factors in {}".format(path))
        return u, v, alpha / float(rank)


def write_path_manifest(path: Path, mapping: Mapping[str, Path], root: Path) -> None:
    """Write the simple JSONL path manifest accepted by RawLoraRepository."""

    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    root = Path(root).resolve()
    with path.open("w", encoding="utf-8") as handle:
        for model_id in sorted(mapping):
            resolved = Path(mapping[model_id]).resolve()
            try:
                stored = resolved.relative_to(root)
            except ValueError:
                stored = resolved
            handle.write(
                json.dumps(
                    {"model_id": str(model_id), "path": str(stored)},
                    ensure_ascii=False,
                    sort_keys=True,
                )
                + "\n"
            )
