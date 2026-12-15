#!/usr/bin/env python3
"""Combine the existing Test300 and an additional Test200 into Test500."""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
from typing import Any

import numpy as np


def read_ids(path: Path) -> list[str]:
    return [line.strip() for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def atomic_text(path: Path, value: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(value, encoding="utf-8")
    os.replace(temporary, path)


def write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    atomic_text(
        path,
        "".join(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n" for row in rows),
    )


def atomic_savez(path: Path, **arrays: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    with temporary.open("wb") as handle:
        np.savez(handle, **arrays)
        handle.flush()
        os.fsync(handle.fileno())
    os.replace(temporary, path)


def combine_pca(
    old_dir: Path,
    new_dir: Path,
    output_dir: Path,
    old_ids: list[str],
    new_ids: list[str],
    components: int,
) -> None:
    old_files = sorted((old_dir / "scores").glob("*.npz"))
    new_files = sorted((new_dir / "scores").glob("*.npz"))
    if len(old_files) != 264 or len(new_files) != 264:
        raise ValueError(f"PCA{components} inputs do not each contain 264 layers")
    manifest = []
    combined_ids = old_ids + new_ids
    for index, (old_path, new_path) in enumerate(zip(old_files, new_files)):
        if old_path.name != new_path.name:
            raise ValueError(f"PCA{components} layer filename mismatch at {index}")
        with np.load(old_path, allow_pickle=False) as old, np.load(new_path, allow_pickle=False) as new:
            old_vectors = old["vectors"]
            new_vectors = new["vectors"]
            old_model_ids = old["model_ids"].astype(str).tolist()
            new_model_ids = new["model_ids"].astype(str).tolist()
            old_category = str(old["category"].item())
            new_category = str(new["category"].item())
        if old_vectors.shape != (300, components) or new_vectors.shape != (200, components):
            raise ValueError(f"PCA{components} shape mismatch: {old_path.name}")
        if old_model_ids != old_ids or new_model_ids != new_ids:
            raise ValueError(f"PCA{components} ID order mismatch: {old_path.name}")
        if old_category != new_category:
            raise ValueError(f"PCA{components} category mismatch: {old_path.name}")
        vectors = np.concatenate((old_vectors, new_vectors), axis=0).astype(np.float32, copy=False)
        if vectors.shape != (500, components) or not bool(np.isfinite(vectors).all()):
            raise ValueError(f"invalid combined PCA{components}: {old_path.name}")
        target = output_dir / "scores" / old_path.name
        atomic_savez(
            target,
            vectors=vectors,
            model_ids=np.asarray(combined_ids),
            category=np.array(old_category),
        )
        manifest.append({
            "status": "success",
            "category_index": index,
            "category": old_category,
            "model_count": 500,
            "components": components,
            "score_shape": [500, components],
            "old_test300_path": str(old_path),
            "new_test200_path": str(new_path),
            "output_path": str(target),
            "output_sha256": sha256_file(target),
        })
    write_jsonl(output_dir / "manifest.jsonl", manifest)
    config = {
        "schema_version": "combined-test500-pca-v1",
        "model_count": 500,
        "old_test_count": 300,
        "additional_test_count": 200,
        "category_count": 264,
        "components_per_layer": components,
        "score_shape_per_layer": [500, components],
        "pca_refit": False,
        "same_training_fitted_coordinate_system": True,
        "manifest_sha256": sha256_file(output_dir / "manifest.jsonl"),
    }
    atomic_text(output_dir / "run_config.json", json.dumps(config, indent=2) + "\n")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--old-ids", type=Path, required=True)
    parser.add_argument("--new-ids", type=Path, required=True)
    parser.add_argument("--output-ids", type=Path, required=True)
    parser.add_argument("--old-curves", type=Path, required=True)
    parser.add_argument("--new-curves", type=Path, required=True)
    parser.add_argument("--output-curves", type=Path, required=True)
    parser.add_argument("--old-pca-prefix", type=Path, required=True)
    parser.add_argument("--new-pca-prefix", type=Path, required=True)
    parser.add_argument("--output-pca-prefix", type=Path, required=True)
    args = parser.parse_args()

    old_ids = read_ids(args.old_ids)
    new_ids = read_ids(args.new_ids)
    if len(old_ids) != 300 or len(set(old_ids)) != 300:
        raise ValueError("existing test split is not 300 unique IDs")
    if len(new_ids) != 200 or len(set(new_ids)) != 200:
        raise ValueError("additional test split is not 200 unique IDs")
    if set(old_ids) & set(new_ids):
        raise ValueError("existing and additional test splits overlap")
    combined_ids = old_ids + new_ids
    atomic_text(args.output_ids, "\n".join(combined_ids) + "\n")

    expected_counts = {
        "image_scores_merged.jsonl": (30000, 20000, 50000),
        "teacher_curve_points.jsonl": (6000, 4000, 10000),
        "teacher_curve_vectors.jsonl": (1200, 800, 2000),
    }
    curve_hashes = {}
    for filename, (old_count, new_count, combined_count) in expected_counts.items():
        old_rows = read_jsonl(args.old_curves / filename)
        new_rows = read_jsonl(args.new_curves / filename)
        if len(old_rows) != old_count or len(new_rows) != new_count:
            raise ValueError(f"unexpected curve count for {filename}")
        old_row_ids = {str(row["model_id"]) for row in old_rows}
        new_row_ids = {str(row["model_id"]) for row in new_rows}
        if old_row_ids != set(old_ids) or new_row_ids != set(new_ids):
            raise ValueError(f"curve IDs differ for {filename}")
        combined = old_rows + new_rows
        if len(combined) != combined_count:
            raise AssertionError(f"unexpected combined count for {filename}")
        target = args.output_curves / filename
        write_jsonl(target, combined)
        curve_hashes[filename] = sha256_file(target)

    for components in (512, 256, 128):
        combine_pca(
            Path(f"{args.old_pca_prefix}{components}"),
            Path(f"{args.new_pca_prefix}{components}"),
            Path(f"{args.output_pca_prefix}{components}"),
            old_ids,
            new_ids,
            components,
        )

    old_summary = json.loads((args.old_curves / "summary.json").read_text())
    new_summary = json.loads((args.new_curves / "summary.json").read_text())
    for key in ("prompt_types", "scales", "seeds", "metrics"):
        if old_summary[key] != new_summary[key]:
            raise ValueError(f"old/new test settings differ: {key}")
    summary = {
        "schema_version": "combined-test500-teacher-curves-v1",
        "role": "expanded held-out test",
        "lora_count": 500,
        "old_test_count": 300,
        "additional_test_count": 200,
        "image_score_count": 50000,
        "curve_point_count": 10000,
        "curve_vector_count": 2000,
        "prompt_types": old_summary["prompt_types"],
        "scales": old_summary["scales"],
        "seeds": old_summary["seeds"],
        "metrics": old_summary["metrics"],
        "old_new_overlap": 0,
        "combined_ids_sha256": sha256_file(args.output_ids),
        "output_sha256": curve_hashes,
    }
    atomic_text(args.output_curves / "summary.json", json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary), flush=True)


if __name__ == "__main__":
    main()
