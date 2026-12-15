"""Strict loader for the ordered per-layer LoRA PCA score artifacts.

Each score file contains one layer/category for every LoRA.  This module
assembles those files directly from ``scores/``; it intentionally does not
consume the generation manifest because that manifest contains machine-local
absolute paths.
"""

import hashlib
import json
from pathlib import Path
from typing import Dict, Optional, Sequence, Tuple, Union

import numpy as np


LORA_PCA_NUM_LAYERS = 264
LORA_PCA_DIM = 512
_REQUIRED_ARRAYS = {"vectors", "model_ids", "category"}


def load_category_order(
    path: Union[str, Path],
    expected_num_layers: Optional[int] = LORA_PCA_NUM_LAYERS,
) -> Tuple[str, ...]:
    """Load and validate the canonical layer/category order."""

    path = Path(path)
    with path.open("r", encoding="utf-8") as handle:
        raw = json.load(handle)
    if not isinstance(raw, list):
        raise ValueError("Category order must be a JSON list: {}".format(path))
    if expected_num_layers is not None and len(raw) != expected_num_layers:
        raise ValueError(
            "Expected {} categories in {}, found {}".format(
                expected_num_layers, path, len(raw)
            )
        )

    categories = []
    for index, value in enumerate(raw):
        if not isinstance(value, str) or not value:
            raise ValueError(
                "Category {} in {} must be a non-empty string".format(index, path)
            )
        categories.append(value)
    if len(set(categories)) != len(categories):
        duplicate = _first_duplicate(categories)
        raise ValueError(
            "Duplicate category in {}: {!r}".format(path, duplicate)
        )

    expected_names = [
        _score_filename(index, category)
        for index, category in enumerate(categories)
    ]
    if len(set(expected_names)) != len(expected_names):
        raise ValueError(
            "Categories in {} do not map to unique score filenames".format(path)
        )
    return tuple(categories)


def load_lora_pca_tokens(
    scores_dir: Union[str, Path],
    category_order_path: Union[str, Path],
    requested_model_ids: Optional[Sequence[str]] = None,
    *,
    expected_num_layers: Optional[int] = LORA_PCA_NUM_LAYERS,
    expected_dim: int = LORA_PCA_DIM,
) -> Tuple[np.ndarray, Tuple[str, ...]]:
    """Load ordered LoRA layer tokens as ``float32 [N, L, D]``.

    All layers must contain the same unique model IDs in exactly the same
    order.  If ``requested_model_ids`` is supplied, only those rows are
    materialized and they are returned in the requested order.  Selecting
    during assembly avoids first allocating the full tensor and then making a
    second, potentially hundreds-of-megabytes reorder copy.
    """

    if expected_dim <= 0:
        raise ValueError("expected_dim must be positive")
    scores_dir = Path(scores_dir)
    if not scores_dir.is_dir():
        raise FileNotFoundError("Score directory does not exist: {}".format(scores_dir))
    categories = load_category_order(category_order_path, expected_num_layers)
    score_paths = _validate_score_inventory(scores_dir, categories)

    tokens = None
    canonical_model_ids = None
    output_model_ids = None
    selection = None

    for layer_index, (expected_category, path) in enumerate(zip(categories, score_paths)):
        vectors, model_ids, stored_category = _load_score_file(path)
        if stored_category != expected_category:
            raise ValueError(
                "Category mismatch in {}: expected {!r}, found {!r}".format(
                    path, expected_category, stored_category
                )
            )
        if vectors.ndim != 2 or vectors.shape[1] != expected_dim:
            raise ValueError(
                "Invalid vectors shape in {}: expected [N, {}], found {}".format(
                    path, expected_dim, vectors.shape
                )
            )
        if vectors.dtype != np.dtype(np.float32):
            raise ValueError(
                "Invalid vectors dtype in {}: expected float32, found {}".format(
                    path, vectors.dtype
                )
            )
        if not np.isfinite(vectors).all():
            raise ValueError("Non-finite PCA value in {}".format(path))
        if model_ids.ndim != 1 or len(model_ids) != vectors.shape[0]:
            raise ValueError(
                "Invalid model_ids shape in {}: expected ({},), found {}".format(
                    path, vectors.shape[0], model_ids.shape
                )
            )
        normalized_ids = _normalize_stored_model_ids(model_ids, path)

        if canonical_model_ids is None:
            if not normalized_ids:
                raise ValueError("PCA score files contain no models: {}".format(path))
            duplicate = _first_duplicate(normalized_ids)
            if duplicate is not None:
                raise ValueError(
                    "Duplicate model_id in {}: {!r}".format(path, duplicate)
                )
            canonical_model_ids = normalized_ids
            output_model_ids, selection = _build_selection(
                canonical_model_ids, requested_model_ids
            )
            tokens = np.empty(
                (len(output_model_ids), len(categories), expected_dim),
                dtype=np.float32,
            )
        elif normalized_ids != canonical_model_ids:
            mismatch = _first_mismatch(canonical_model_ids, normalized_ids)
            raise ValueError(
                "model_id order mismatch in {} at row {}: expected {!r}, found {!r}".format(
                    path,
                    mismatch,
                    _value_at(canonical_model_ids, mismatch),
                    _value_at(normalized_ids, mismatch),
                )
            )

        if selection is None:
            tokens[:, layer_index, :] = vectors
        else:
            tokens[:, layer_index, :] = vectors[selection]

    if tokens is None or output_model_ids is None:
        # ``load_category_order`` normally makes this unreachable, but retain a
        # clear failure mode when callers explicitly permit an empty order.
        raise ValueError("Category order is empty: {}".format(category_order_path))
    return tokens, output_model_ids


def reorder_lora_pca_tokens(
    tokens: np.ndarray,
    model_ids: Sequence[str],
    requested_model_ids: Sequence[str],
) -> Tuple[np.ndarray, Tuple[str, ...]]:
    """Return an existing ``[N,L,D]`` tensor in a requested model-ID order.

    Identity and contiguous increasing selections return the original array or
    a view.  An arbitrary permutation necessarily returns a NumPy copy.
    """

    tokens = np.asarray(tokens)
    if tokens.ndim != 3:
        raise ValueError("tokens must have shape [N,L,D], got {}".format(tokens.shape))
    canonical_ids = _validate_model_id_sequence(model_ids, "model_ids")
    if tokens.shape[0] != len(canonical_ids):
        raise ValueError(
            "tokens/model_ids length mismatch: {} versus {}".format(
                tokens.shape[0], len(canonical_ids)
            )
        )
    output_ids, selection = _build_selection(canonical_ids, requested_model_ids)
    if selection is None:
        return tokens, output_ids
    contiguous = _as_contiguous_slice(selection)
    if contiguous is not None:
        return tokens[contiguous], output_ids
    return tokens[selection], output_ids


def load_pca_artifact_metadata(
    scores_dir: Union[str, Path],
    category_order_path: Union[str, Path],
    *,
    expected_dim: int = LORA_PCA_DIM,
) -> dict:
    """Validate and summarize the provenance files beside a score directory."""

    scores_dir = Path(scores_dir)
    root = scores_dir.parent
    run_config_path = root / "run_config.json"
    manifest_path = root / "manifest.jsonl"
    if not run_config_path.is_file() or not manifest_path.is_file():
        raise FileNotFoundError(
            "PCA scores require sibling run_config.json and manifest.jsonl: {}".format(
                root
            )
        )
    with run_config_path.open("r", encoding="utf-8") as handle:
        config = json.load(handle)
    if not isinstance(config, dict):
        raise ValueError("PCA run_config must contain a JSON object: {}".format(run_config_path))
    category_hash = _sha256_file(Path(category_order_path))
    recorded_category_hash = config.get(
        "category_sha256", config.get("category_json_sha256")
    )
    # ``combined-test500-pca-v1`` was generated by applying the already
    # fitted train PCA coordinates to eval300 plus the later test200 release.
    # Its source manifest records the layer order in the score filenames and
    # per-file ``category`` fields, but the compact run config predates the
    # category hash field.  It is validated below as a dedicated held-out
    # schema; do not weaken the hash check for any other artifact.
    allows_legacy_combined_metadata = (
        config.get("schema_version") == "combined-test500-pca-v1"
        and recorded_category_hash is None
    )
    if recorded_category_hash != category_hash and not allows_legacy_combined_metadata:
        raise ValueError("PCA category-order hash mismatch in {}".format(run_config_path))
    if int(config.get("category_count", -1)) != LORA_PCA_NUM_LAYERS:
        raise ValueError("Unexpected PCA category count in {}".format(run_config_path))
    component_count = config.get(
        "components_per_category",
        config.get(
            "requested_components",
            config.get(
                "target_components_per_layer", config.get("components_per_layer")
            ),
        ),
    )
    if int(component_count or -1) != expected_dim:
        raise ValueError("Unexpected PCA component count in {}".format(run_config_path))
    return {
        "root": str(root.resolve()),
        "schema_version": config.get("schema_version"),
        "model_count": int(config.get("model_count", -1)),
        "ids_sha256": config.get("ids_sha256"),
        "category_sha256": category_hash,
        "formula": config.get("formula"),
        "run_config_sha256": _sha256_file(run_config_path),
        "manifest_sha256": _sha256_file(manifest_path),
        "run_config": config,
    }


def validate_train_eval_pca_pair(
    train_scores_dir: Union[str, Path],
    eval_scores_dir: Union[str, Path],
    category_order_path: Union[str, Path],
    *,
    expected_dim: int = LORA_PCA_DIM,
    ) -> Tuple[dict, dict]:
    """Verify that held-out scores use exactly the recorded train PCA basis."""

    train = load_pca_artifact_metadata(
        train_scores_dir, category_order_path, expected_dim=expected_dim
    )
    evaluation = load_pca_artifact_metadata(
        eval_scores_dir, category_order_path, expected_dim=expected_dim
    )
    train_config = train["run_config"]
    eval_config = evaluation["run_config"]
    reduced_schema = "nested-pca512-to-pca{}-v1".format(expected_dim)
    if evaluation["schema_version"] == "combined-test500-pca-v1":
        # The test500 artifact is deliberately a held-out transform, not a
        # refitted PCA.  Its compact metadata has no train-config hash, so
        # require every available invariant that establishes compatibility.
        # PCA128 is the nested truncation of the fitted PCA512 coordinates,
        # whereas PCA512 itself is the original fitted coordinate system.
        # Both are valid sources for the separately transformed test500
        # artifact.  Do not permit the original PCA512 schema at lower
        # dimensions, where it would not establish the same coordinate slice.
        allowed_train_schemas = {reduced_schema}
        if expected_dim == 512:
            allowed_train_schemas.add("anyrank-alpha-over-rank-pca-v1")
        if train["schema_version"] not in allowed_train_schemas:
            raise ValueError(
                "combined test500 PCA requires a compatible training PCA schema {}, got {}".format(
                    sorted(allowed_train_schemas), train["schema_version"]
                )
            )
        if eval_config.get("pca_refit") is not False:
            raise ValueError("Combined test500 PCA must declare pca_refit=false")
        if eval_config.get("same_training_fitted_coordinate_system") is not True:
            raise ValueError(
                "Combined test500 PCA must declare the train fitted coordinate system"
            )
        if int(eval_config.get("components_per_layer", -1)) != expected_dim:
            raise ValueError("Combined test500 PCA component count mismatch")
        score_shape = eval_config.get("score_shape_per_layer")
        if (
            not isinstance(score_shape, list)
            or len(score_shape) != 2
            or int(score_shape[0]) != int(eval_config.get("model_count", -1))
            or int(score_shape[1]) != expected_dim
        ):
            raise ValueError("Combined test500 PCA score shape metadata is invalid")
        if int(eval_config.get("model_count", -1)) != 500:
            raise ValueError("Combined test500 PCA must contain exactly 500 models")
        return train, evaluation

    if train["schema_version"] == reduced_schema:
        if evaluation["schema_version"] != train["schema_version"]:
            raise ValueError(
                "Train/evaluation reduced PCA schemas differ: {} versus {}".format(
                    train["schema_version"], evaluation["schema_version"]
                )
            )
        if train_config.get("role") != "train" or eval_config.get("role") != "eval":
            raise ValueError("Reduced PCA artifacts have invalid train/eval roles")
        if eval_config.get("pca_refit") is not False:
            raise ValueError("Evaluation PCA run must declare pca_refit=false")
        for field in (
            "source_components_per_layer",
            "target_components_per_layer",
            "train_ids_sha256",
            "train_source_run_config_sha256",
            "train_source_manifest_sha256",
        ):
            if train_config.get(field) != eval_config.get(field):
                raise ValueError(
                    "Train/evaluation reduced PCA provenance mismatch for {}".format(
                        field
                    )
                )
        if train_config.get("same_component_indices_for_train_and_eval") is not True:
            raise ValueError("Training reduced PCA must record shared component indices")
        if eval_config.get("same_component_indices_for_train_and_eval") is not True:
            raise ValueError("Evaluation reduced PCA must record shared component indices")
        return train, evaluation
    if train["schema_version"] != "anyrank-alpha-over-rank-pca-v1":
        raise ValueError("Unexpected training PCA schema: {}".format(train["schema_version"]))
    if evaluation["schema_version"] != "eval300-fixed-train-pca-transform-v1":
        raise ValueError(
            "Unexpected evaluation PCA schema: {}".format(evaluation["schema_version"])
        )
    if eval_config.get("pca_refit") is not False:
        raise ValueError("Evaluation PCA run must declare pca_refit=false")
    expected_pairs = (
        ("train_ids_sha256", train["ids_sha256"]),
        ("train_pca_run_config_sha256", train["run_config_sha256"]),
        ("train_pca_manifest_sha256", train["manifest_sha256"]),
    )
    for field, expected in expected_pairs:
        if eval_config.get(field) != expected:
            raise ValueError("Evaluation PCA provenance mismatch for {}".format(field))
    if train.get("formula") != evaluation.get("formula"):
        raise ValueError("Train/evaluation PCA update formulas differ")
    return train, evaluation


def _validate_score_inventory(
    scores_dir: Path, categories: Sequence[str]
) -> Tuple[Path, ...]:
    expected_paths = tuple(
        scores_dir / _score_filename(index, category)
        for index, category in enumerate(categories)
    )
    expected_names = {path.name for path in expected_paths}
    actual_names = {path.name for path in scores_dir.glob("*.npz") if path.is_file()}
    if actual_names != expected_names:
        missing = sorted(expected_names - actual_names)
        unexpected = sorted(actual_names - expected_names)
        raise ValueError(
            "PCA score-file inventory mismatch in {}: missing={}, unexpected={}".format(
                scores_dir, missing, unexpected
            )
        )
    return expected_paths


def _load_score_file(path: Path) -> Tuple[np.ndarray, np.ndarray, str]:
    with np.load(path, allow_pickle=False) as archive:
        if len(archive.files) != len(set(archive.files)):
            raise ValueError("Duplicate arrays in NPZ file: {}".format(path))
        missing = _REQUIRED_ARRAYS - set(archive.files)
        if missing:
            raise ValueError(
                "Missing arrays in {}: {}".format(path, sorted(missing))
            )
        vectors = np.asarray(archive["vectors"])
        model_ids = np.asarray(archive["model_ids"])
        category_array = np.asarray(archive["category"])
    if category_array.ndim != 0:
        raise ValueError("category must be a scalar string in {}".format(path))
    category = _scalar_string(category_array, "category", path)
    return vectors, model_ids, category


def _normalize_stored_model_ids(model_ids: np.ndarray, path: Path) -> Tuple[str, ...]:
    if model_ids.dtype.kind not in {"U", "S", "i", "u"}:
        raise ValueError(
            "model_ids must be strings or integers in {}, found {}".format(
                path, model_ids.dtype
            )
        )
    values = tuple(_model_id_string(value) for value in model_ids.tolist())
    if any(not value for value in values):
        raise ValueError("Empty model_id in {}".format(path))
    return values


def _validate_model_id_sequence(
    model_ids: Sequence[str], label: str
) -> Tuple[str, ...]:
    values = []
    for index, value in enumerate(model_ids):
        if not isinstance(value, str) or not value:
            raise ValueError(
                "{}[{}] must be a non-empty string".format(label, index)
            )
        values.append(str(value))
    duplicate = _first_duplicate(values)
    if duplicate is not None:
        raise ValueError("Duplicate model_id in {}: {!r}".format(label, duplicate))
    return tuple(values)


def _build_selection(
    canonical_model_ids: Sequence[str],
    requested_model_ids: Optional[Sequence[str]],
) -> Tuple[Tuple[str, ...], Optional[np.ndarray]]:
    canonical = tuple(canonical_model_ids)
    if requested_model_ids is None:
        return canonical, None
    requested = _validate_model_id_sequence(requested_model_ids, "requested_model_ids")
    index: Dict[str, int] = {
        model_id: row_index for row_index, model_id in enumerate(canonical)
    }
    missing = [model_id for model_id in requested if model_id not in index]
    if missing:
        raise ValueError("Requested model_ids are absent from PCA scores: {}".format(missing))
    if requested == canonical:
        return requested, None
    selection = np.fromiter(
        (index[model_id] for model_id in requested),
        dtype=np.intp,
        count=len(requested),
    )
    return requested, selection


def _as_contiguous_slice(indices: np.ndarray) -> Optional[slice]:
    if indices.ndim != 1:
        return None
    if len(indices) == 0:
        return slice(0, 0)
    start = int(indices[0])
    expected = np.arange(start, start + len(indices), dtype=np.intp)
    if np.array_equal(indices, expected):
        return slice(start, start + len(indices))
    return None


def _score_filename(index: int, category: str) -> str:
    filename_category = category[:-1] if category.endswith(".") else category
    if not filename_category or "/" in filename_category or "\\" in filename_category:
        raise ValueError(
            "Category cannot be represented as a safe score filename: {!r}".format(
                category
            )
        )
    return "{:03d}_{}.npz".format(index, filename_category)


def _scalar_string(array: np.ndarray, label: str, path: Path) -> str:
    if array.dtype.kind not in {"U", "S"}:
        raise ValueError("{} must be a string in {}".format(label, path))
    return _model_id_string(array.item())


def _model_id_string(value: object) -> str:
    if isinstance(value, bytes):
        return value.decode("utf-8")
    return str(value)


def _first_duplicate(values: Sequence[str]) -> Optional[str]:
    seen = set()
    for value in values:
        if value in seen:
            return value
        seen.add(value)
    return None


def _first_mismatch(left: Sequence[str], right: Sequence[str]) -> int:
    for index, (left_value, right_value) in enumerate(zip(left, right)):
        if left_value != right_value:
            return index
    return min(len(left), len(right))


def _value_at(values: Sequence[str], index: int) -> Optional[str]:
    return values[index] if index < len(values) else None


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


__all__ = [
    "LORA_PCA_DIM",
    "LORA_PCA_NUM_LAYERS",
    "load_category_order",
    "load_lora_pca_tokens",
    "load_pca_artifact_metadata",
    "reorder_lora_pca_tokens",
    "validate_train_eval_pca_pair",
]
