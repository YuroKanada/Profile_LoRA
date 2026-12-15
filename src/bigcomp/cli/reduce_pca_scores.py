"""Reduce paired train/Test500 PCA512 scores using the paper's chunk layout."""

import argparse
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from ..features.lora_pca import (
    _load_score_file,
    _normalize_stored_model_ids,
    _sha256_file,
    _validate_score_inventory,
    load_category_order,
    validate_train_eval_pca_pair,
)
from ..io_utils import write_json, write_jsonl


def leading_coordinates(chunks, source_dim: int, output_dim: int) -> np.ndarray:
    """Select equal numbers of leading coordinates from concatenated PCA chunks."""
    if not chunks or output_dim <= 0 or output_dim % len(chunks):
        raise ValueError("Output components must divide equally across chunks")
    kept = output_dim // len(chunks)
    dense_end = score_start = 0
    indices = []
    for start, end, count in chunks:
        if start != dense_end or end <= start or not kept <= count <= end - start:
            raise ValueError("Invalid chunk bounds or component count")
        indices.extend(range(score_start, score_start + kept))
        score_start += count
        dense_end = end
    if score_start != source_dim:
        raise ValueError("Chunk component counts do not match the source dimension")
    return np.array(indices, dtype=np.intp)


def _reduce_into(source, destination, categories, selections, model_count, source_dim):
    scores_dir = destination / "scores"
    scores_dir.mkdir()
    ids_seen = None
    manifest = []
    for index, (category, indices, file) in enumerate(
        zip(categories, selections, _validate_score_inventory(source, categories), strict=True)
    ):
        scores, ids, stored_category = _load_score_file(file)
        if (
            stored_category != category
            or scores.shape != (model_count, source_dim)
            or scores.dtype != np.float32
            or ids.shape != (model_count,)
            or not np.isfinite(scores).all()
        ):
            raise ValueError(f"Unexpected PCA data in {file}")
        model_ids = _normalize_stored_model_ids(ids, file)
        if ids_seen is None:
            if len(set(model_ids)) != model_count:
                raise ValueError(f"Duplicate model IDs in {file}")
            ids_seen = model_ids
        elif model_ids != ids_seen:
            raise ValueError(f"Model ID order changed in {file}")

        output = scores_dir / file.name
        reduced = scores[:, indices]
        np.savez(output, vectors=reduced, model_ids=ids, category=np.asarray(category))
        manifest.append(
            {
                "category": category,
                "category_index": index,
                "score_shape": list(reduced.shape),
                "source_sha256": _sha256_file(file),
                "output_sha256": _sha256_file(output),
                "output_path": f"scores/{file.name}",
                "component_indices": indices.tolist(),
                "status": "success",
            }
        )
    write_jsonl(destination / "manifest.jsonl", manifest)
    return set(ids_seen)


def reduce_pair(train_source, test_source, train_output, test_output, category_path, layout_path):
    categories = load_category_order(category_path)
    layout = json.loads(layout_path.read_text(encoding="utf-8"))
    category_hash = _sha256_file(category_path)
    if layout["schema"] != "bigcomp-pca-layout-v1" or layout["layer_order_sha256"] != category_hash:
        raise ValueError("PCA layout does not match the category order")
    source_dim = layout["fit_components"]
    output_dim = layout["output_components"]
    if (source_dim, output_dim) != (512, 128) or len(layout["chunk_specs"]) != len(categories):
        raise ValueError("Expected 264 categories and a 512-to-128 component layout")
    selections = [
        leading_coordinates(chunks, source_dim, output_dim) for chunks in layout["chunk_specs"]
    ]
    train, test = validate_train_eval_pca_pair(
        train_source, test_source, category_path, expected_dim=source_dim
    )
    if (train["model_count"], test["model_count"]) != (1000, 500):
        raise ValueError("The fixed experiment expects Train1000 and Test500 scores")
    train_output, test_output = train_output.resolve(), test_output.resolve()
    if (
        train_output == test_output
        or train_output in test_output.parents
        or test_output in train_output.parents
    ):
        raise ValueError("Train and test outputs must be separate directories")
    for output in (train_output, test_output):
        if output.exists():
            raise FileExistsError(f"Choose a new output directory: {output}")
        output.parent.mkdir(parents=True, exist_ok=True)

    provenance = {
        "schema_version": "nested-pca512-to-pca128-v1",
        "category_count": len(categories),
        "category_json_sha256": category_hash,
        "layout_sha256": _sha256_file(layout_path),
        "train_ids_sha256": train["ids_sha256"],
        "train_source_run_config_sha256": train["run_config_sha256"],
        "train_source_manifest_sha256": train["manifest_sha256"],
        "source_components_per_layer": source_dim,
        "target_components_per_layer": output_dim,
        "pca_refit": False,
        "same_component_indices_for_train_and_eval": True,
    }
    with TemporaryDirectory(dir=train_output.parent) as train_temp, TemporaryDirectory(
        dir=test_output.parent
    ) as test_temp:
        jobs = (
            ("train", train_source, train, Path(train_temp) / "result", train_output),
            ("eval", test_source, test, Path(test_temp) / "result", test_output),
        )
        id_sets = []
        for role, source, metadata, staged, _ in jobs:
            staged.mkdir()
            count = metadata["model_count"]
            id_sets.append(_reduce_into(source, staged, categories, selections, count, source_dim))
            write_json(
                staged / "run_config.json",
                {
                    **provenance,
                    "role": role,
                    "model_count": count,
                    "score_shape_per_layer": [count, output_dim],
                    "manifest_sha256": _sha256_file(staged / "manifest.jsonl"),
                },
            )
        if id_sets[0] & id_sets[1]:
            raise ValueError("Train/test PCA scores share model IDs")
        for _, _, _, staged, output in jobs:
            staged.rename(output)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    for flag in ("train-scores", "test-scores", "train-output", "test-output", "category-order", "layout"):
        parser.add_argument(f"--{flag}", type=Path, required=True)
    args = parser.parse_args()
    reduce_pair(
        args.train_scores, args.test_scores, args.train_output, args.test_output, args.category_order, args.layout
    )


if __name__ == "__main__":
    main()
