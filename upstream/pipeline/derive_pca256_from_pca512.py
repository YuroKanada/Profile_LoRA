#!/usr/bin/env python3
"""Derive a nested lower-dimensional representation from fitted 512-D PCA.

No PCA is refitted. For every layer chunk, this keeps the requested leading
coordinates in proportion to the chunk allocation. The identical coordinate
indices are selected for Train1000 and Eval300, so both remain in the same
training-fitted space.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
from typing import Any

import numpy as np


SOURCE_COMPONENTS = 512


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def read_ids(path: Path) -> list[str]:
    return [line.strip() for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def read_latest_manifest(path: Path) -> dict[int, dict[str, Any]]:
    latest: dict[int, dict[str, Any]] = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        row = json.loads(line)
        if row.get("status") == "success":
            latest[int(row["category_index"])] = row
    return latest


def atomic_savez(path: Path, **arrays: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    with temporary.open("wb") as handle:
        np.savez(handle, **arrays)
        handle.flush()
        os.fsync(handle.fileno())
    os.replace(temporary, path)


def atomic_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(text, encoding="utf-8")
    os.replace(temporary, path)


def one_score_file(score_dir: Path, category_index: int) -> Path:
    matches = sorted(score_dir.glob(f"{category_index:03d}_*.npz"))
    if len(matches) != 1:
        raise ValueError(
            f"expected one score file for category {category_index}, found {len(matches)} in {score_dir}"
        )
    return matches[0]


def selection_for_chunks(
    chunk_specs: list[list[int]],
    target_components: int,
) -> tuple[np.ndarray, list[dict[str, int]]]:
    chunk_count = len(chunk_specs)
    if chunk_count not in {1, 2, 4}:
        raise ValueError(f"unsupported chunk count: {chunk_count}")
    source_counts = [int(spec[2]) for spec in chunk_specs]
    if sum(source_counts) != SOURCE_COMPONENTS:
        raise ValueError(f"source chunk components do not sum to 512: {source_counts}")
    if target_components < 1 or target_components > SOURCE_COMPONENTS:
        raise ValueError(f"invalid target component count: {target_components}")
    if target_components % chunk_count:
        raise ValueError(
            f"target components {target_components} are not divisible by {chunk_count} chunks"
        )
    target_count_per_chunk = target_components // chunk_count
    if any(target_count_per_chunk > count for count in source_counts):
        raise ValueError(
            f"target chunk allocation exceeds source: target={target_count_per_chunk}, source={source_counts}"
        )

    indices: list[int] = []
    details: list[dict[str, int]] = []
    source_offset = 0
    target_offset = 0
    for chunk_index, source_count in enumerate(source_counts):
        target_count = target_count_per_chunk
        indices.extend(range(source_offset, source_offset + target_count))
        details.append(
            {
                "chunk_index": chunk_index,
                "source_offset": source_offset,
                "source_count": source_count,
                "selected_source_start": source_offset,
                "selected_source_end": source_offset + target_count,
                "target_offset": target_offset,
                "target_count": target_count,
            }
        )
        source_offset += source_count
        target_offset += target_count
    if len(indices) != target_components:
        raise AssertionError(
            f"selection has {len(indices)} components instead of {target_components}"
        )
    return np.asarray(indices, dtype=np.int64), details


def load_and_validate(
    path: Path,
    expected_ids: list[str],
    expected_category: str,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    with np.load(path, allow_pickle=False) as data:
        if set(data.files) != {"vectors", "model_ids", "category"}:
            raise ValueError(f"unexpected NPZ members: {path}: {data.files}")
        vectors = data["vectors"]
        model_ids = data["model_ids"]
        category = data["category"]
    if vectors.shape != (len(expected_ids), SOURCE_COMPONENTS):
        raise ValueError(f"unexpected source shape {vectors.shape}: {path}")
    if vectors.dtype != np.float32 or not bool(np.isfinite(vectors).all()):
        raise ValueError(f"source vectors are not finite float32: {path}")
    if model_ids.astype(str).tolist() != expected_ids:
        raise ValueError(f"model ID order differs: {path}")
    if str(category.item()) != expected_category:
        raise ValueError(f"category differs: {path}")
    return vectors, model_ids, category


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--train-source", type=Path, required=True)
    parser.add_argument("--eval-source", type=Path, required=True)
    parser.add_argument("--train-output", type=Path, required=True)
    parser.add_argument("--eval-output", type=Path, required=True)
    parser.add_argument("--train-ids", type=Path, required=True)
    parser.add_argument("--eval-ids", type=Path, required=True)
    parser.add_argument("--category-json", type=Path, required=True)
    parser.add_argument("--target-components", type=int, choices=(128, 256), required=True)
    parser.add_argument("--eval-model-count", type=int, default=300)
    parser.add_argument(
        "--eval-only",
        action="store_true",
        help="Write only the held-out output and leave training outputs untouched.",
    )
    args = parser.parse_args()

    train_ids = read_ids(args.train_ids)
    eval_ids = read_ids(args.eval_ids)
    categories = json.loads(args.category_json.read_text(encoding="utf-8"))
    if len(train_ids) != 1000 or len(set(train_ids)) != 1000:
        raise ValueError("expected 1,000 unique training IDs")
    if (
        len(eval_ids) != args.eval_model_count
        or len(set(eval_ids)) != args.eval_model_count
    ):
        raise ValueError(f"expected {args.eval_model_count} unique evaluation IDs")
    if set(train_ids) & set(eval_ids):
        raise ValueError("training and evaluation IDs overlap")
    if not isinstance(categories, list) or len(categories) != 264:
        raise ValueError("expected 264 ordered categories")

    train_source_manifest = args.train_source / "manifest.jsonl"
    eval_source_manifest = args.eval_source / "manifest.jsonl"
    train_manifest = read_latest_manifest(train_source_manifest)
    eval_manifest = read_latest_manifest(eval_source_manifest)
    if set(train_manifest) != set(range(264)) or set(eval_manifest) != set(range(264)):
        raise ValueError("source manifests do not cover all 264 categories")

    output_rows: dict[str, list[dict[str, Any]]] = {"train": [], "eval": []}
    chunk_count_distribution: dict[int, int] = {}
    for category_index, category in enumerate(categories):
        train_row = train_manifest[category_index]
        eval_row = eval_manifest[category_index]
        if train_row["category"] != category or eval_row["category"] != category:
            raise ValueError(f"manifest category mismatch at index {category_index}")
        chunk_specs = train_row["chunk_specs"]
        if int(eval_row["chunk_count"]) != int(train_row["chunk_count"]):
            raise ValueError(f"train/eval chunk-count mismatch at index {category_index}")
        indices, selection = selection_for_chunks(chunk_specs, args.target_components)
        chunk_count = len(chunk_specs)
        chunk_count_distribution[chunk_count] = chunk_count_distribution.get(chunk_count, 0) + 1

        train_source = one_score_file(args.train_source / "scores", category_index)
        eval_source = one_score_file(args.eval_source / "scores", category_index)
        if train_source.name != eval_source.name:
            raise ValueError(f"train/eval score filename mismatch at index {category_index}")
        train_vectors, train_model_ids, train_category = load_and_validate(
            train_source, train_ids, category
        )
        eval_vectors, eval_model_ids, eval_category = load_and_validate(
            eval_source, eval_ids, category
        )
        train_selected = np.ascontiguousarray(train_vectors[:, indices], dtype=np.float32)
        eval_selected = np.ascontiguousarray(eval_vectors[:, indices], dtype=np.float32)
        if (
            train_selected.shape != (1000, args.target_components)
            or eval_selected.shape != (args.eval_model_count, args.target_components)
        ):
            raise AssertionError("unexpected target vector shape")
        if not bool(np.isfinite(train_selected).all()) or not bool(np.isfinite(eval_selected).all()):
            raise FloatingPointError(f"non-finite target vectors at category {category_index}")

        train_target = args.train_output / "scores" / train_source.name
        eval_target = args.eval_output / "scores" / eval_source.name
        if not args.eval_only:
            atomic_savez(
                train_target,
                vectors=train_selected,
                model_ids=train_model_ids,
                category=train_category,
            )
        atomic_savez(
            eval_target,
            vectors=eval_selected,
            model_ids=eval_model_ids,
            category=eval_category,
        )
        common = {
            "status": "success",
            "category_index": category_index,
            "category": category,
            "chunk_count": chunk_count,
            "source_components": SOURCE_COMPONENTS,
            "target_components": args.target_components,
            "component_selection": selection,
            "selection_indices_sha256": hashlib.sha256(indices.tobytes()).hexdigest(),
        }
        if not args.eval_only:
            output_rows["train"].append(
                {
                    **common,
                    "model_count": 1000,
                    "source_path": str(train_source),
                    "output_path": str(train_target),
                    "source_sha256": sha256_file(train_source),
                    "output_sha256": sha256_file(train_target),
                    "score_shape": [1000, args.target_components],
                }
            )
        output_rows["eval"].append(
            {
                **common,
                "model_count": args.eval_model_count,
                "source_path": str(eval_source),
                "output_path": str(eval_target),
                "source_sha256": sha256_file(eval_source),
                "output_sha256": sha256_file(eval_target),
                "score_shape": [args.eval_model_count, args.target_components],
            }
        )
        if (category_index + 1) % 25 == 0 or category_index + 1 == 264:
            print(f"processed {category_index + 1}/264 layers", flush=True)

    common_config = {
        "schema_version": f"nested-pca512-to-pca{args.target_components}-v1",
        "method": (
            "retain the leading ordered PCA coordinates within every fitted layer chunk, "
            "allocating the target dimensions equally across chunks"
        ),
        "source_components_per_layer": SOURCE_COMPONENTS,
        "target_components_per_layer": args.target_components,
        "pca_refit": False,
        "evaluation_data_used_for_fit": False,
        "same_component_indices_for_train_and_eval": True,
        "flat_vectors_saved": False,
        "category_count": 264,
        "chunk_count_distribution": {str(k): v for k, v in sorted(chunk_count_distribution.items())},
        "category_json": str(args.category_json),
        "category_json_sha256": sha256_file(args.category_json),
        "train_ids_sha256": sha256_file(args.train_ids),
        "eval_ids_sha256": sha256_file(args.eval_ids),
        "train_source_run_config_sha256": sha256_file(args.train_source / "run_config.json"),
        "train_source_manifest_sha256": sha256_file(train_source_manifest),
        "eval_source_run_config_sha256": sha256_file(args.eval_source / "run_config.json"),
        "eval_source_manifest_sha256": sha256_file(eval_source_manifest),
    }
    outputs = [("eval", args.eval_output, eval_ids)]
    if not args.eval_only:
        outputs.insert(0, ("train", args.train_output, train_ids))
    for role, output, ids in outputs:
        manifest_text = "".join(
            json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n"
            for row in output_rows[role]
        )
        atomic_text(output / "manifest.jsonl", manifest_text)
        config = {
            **common_config,
            "role": role,
            "model_count": len(ids),
            "ids_path": str(args.train_ids if role == "train" else args.eval_ids),
            "score_file_count": 264,
            "score_shape_per_layer": [len(ids), args.target_components],
            "manifest_sha256": sha256_file(output / "manifest.jsonl"),
        }
        atomic_text(
            output / "run_config.json",
            json.dumps(config, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
        )
    print(
        json.dumps(
            {
                "status": "completed",
                "train_shape_per_layer": [1000, args.target_components],
                "eval_shape_per_layer": [args.eval_model_count, args.target_components],
                "layers": 264,
                "chunk_count_distribution": chunk_count_distribution,
            },
            sort_keys=True,
        ),
        flush=True,
    )


if __name__ == "__main__":
    main()
