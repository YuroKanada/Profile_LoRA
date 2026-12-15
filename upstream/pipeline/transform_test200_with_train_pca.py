#!/usr/bin/env python3
"""Project held-out LoRAs through the already-fitted Train1000 PCA transforms."""
from __future__ import annotations

import argparse
import gc
import hashlib
import json
import os
import time
from collections import Counter
from pathlib import Path

import numpy as np
import torch

from reconstruct_compress_anyrank_train1000 import (
    atomic_savez,
    category_dimension,
    reconstruct_one,
    safe_name,
)


def read_ids(path: Path) -> list[str]:
    return [line.strip() for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def append_jsonl(path: Path, row: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n")
        handle.flush()
        os.fsync(handle.fileno())


def valid_existing(path: Path, ids: list[str], category: str) -> bool:
    if not path.is_file():
        return False
    try:
        with np.load(path, allow_pickle=False) as data:
            return (
                data["vectors"].shape == (len(ids), 512)
                and data["model_ids"].astype(str).tolist() == ids
                and str(data["category"].item()) == category
                and bool(np.isfinite(data["vectors"]).all())
            )
    except Exception:
        return False


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--ids", type=Path, required=True)
    parser.add_argument("--train-ids", type=Path, required=True)
    parser.add_argument("--lora-dir", type=Path, required=True)
    parser.add_argument("--category-json", type=Path, required=True)
    parser.add_argument("--train-pca-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--expected-models", type=int, required=True)
    parser.add_argument("--role", default="held-out test projection")
    args = parser.parse_args()

    ids = read_ids(args.ids)
    train_ids = read_ids(args.train_ids)
    categories = json.loads(args.category_json.read_text(encoding="utf-8"))
    if len(ids) != args.expected_models or len(set(ids)) != args.expected_models:
        raise ValueError(
            f"evaluation split must contain {args.expected_models} unique IDs"
        )
    if len(train_ids) != 1000 or set(ids) & set(train_ids):
        raise ValueError("evaluation IDs overlap or training split is invalid")
    if not isinstance(categories, list) or len(categories) != 264:
        raise ValueError("expected exactly 264 ordered categories")
    paths = [args.lora_dir / f"{model_id}.safetensors" for model_id in ids]
    missing = [path for path in paths if not path.is_file()]
    if missing:
        raise FileNotFoundError(f"missing {len(missing)} LoRA files; first={missing[0]}")

    train_config_path = args.train_pca_dir / "run_config.json"
    train_config = json.loads(train_config_path.read_text(encoding="utf-8"))
    if train_config.get("model_count") != 1000 or train_config.get("requested_components") != 512:
        raise ValueError("training PCA configuration is not the expected 1000x512 fit")
    if train_config.get("formula") != "delta_W = (alpha / rank) * (B @ A)":
        raise ValueError("training PCA used an unexpected reconstruction formula")

    torch.set_grad_enabled(False)
    torch.set_num_threads(int(os.environ.get("OMP_NUM_THREADS", "32")))
    device = torch.device("cpu")
    score_dir = args.output_dir / "scores"
    score_dir.mkdir(parents=True, exist_ok=True)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    config = {
        "schema_version": "heldout-fixed-train-pca-transform-v1",
        "role": args.role,
        "formula": "delta_W = (alpha / rank) * (B @ A)",
        "flat_vectors_saved": False,
        "pca_refit": False,
        "model_count": len(ids),
        "category_count": len(categories),
        "components_per_category": 512,
        "device": "cpu",
        "ids_sha256": sha256_file(args.ids),
        "train_ids_sha256": sha256_file(args.train_ids),
        "category_sha256": sha256_file(args.category_json),
        "train_pca_run_config_sha256": sha256_file(train_config_path),
        "train_pca_manifest_sha256": sha256_file(args.train_pca_dir / "manifest.jsonl"),
    }
    (args.output_dir / "run_config.json").write_text(json.dumps(config, indent=2, sort_keys=True) + "\n")
    print(json.dumps(config, sort_keys=True), flush=True)

    for category_index, category in enumerate(categories):
        started = time.time()
        name = safe_name(category)
        output_path = score_dir / f"{category_index:03d}_{name}.npz"
        if valid_existing(output_path, ids, category):
            print(f"[{category_index + 1}/264] skip_exists {category}", flush=True)
            continue
        basis_paths = sorted((args.train_pca_dir / "pca_basis").glob(f"{category_index:03d}_{name}.chunk*.npz"))
        if not basis_paths:
            raise FileNotFoundError(f"no fitted PCA basis for {category}")
        total_dim = category_dimension(paths[0], category)
        projected_chunks: list[np.ndarray] = []
        ranks: list[int] | None = None
        alphas: list[float] | None = None
        alpha_sources: list[str] | None = None
        print(f"[{category_index + 1}/264] category={category} dense_dim={total_dim} chunks={len(basis_paths)}", flush=True)
        for chunk_index, basis_path in enumerate(basis_paths):
            with np.load(basis_path, allow_pickle=False) as basis:
                mean = basis["mean"].astype(np.float32, copy=False)
                components = basis["components"].astype(np.float32, copy=False)
                start = int(basis["chunk_start"].item())
                end = int(basis["chunk_end"].item())
                sample_count = int(basis["sample_count"].item())
                feature_count = int(basis["feature_count"].item())
                basis_category = str(basis["category"].item())
            if sample_count != 1000 or basis_category != category or feature_count != end - start:
                raise ValueError(f"basis metadata mismatch: {basis_path}")
            if mean.shape != (end - start,) or components.shape[1] != end - start:
                raise ValueError(f"basis shape mismatch: {basis_path}")
            matrix = np.empty((len(paths), end - start), dtype=np.float32)
            chunk_ranks, chunk_alphas, chunk_sources = [], [], []
            for row_index, path in enumerate(paths):
                flat, rank, alpha, source = reconstruct_one(path, category, device)
                if flat.numel() != total_dim:
                    raise ValueError(f"dense dimension mismatch: {path.name}/{category}")
                matrix[row_index] = flat[start:end].numpy()
                chunk_ranks.append(rank)
                chunk_alphas.append(alpha)
                chunk_sources.append(source)
                del flat
                if (row_index + 1) % 50 == 0 or row_index + 1 == len(paths):
                    print(f"  chunk {chunk_index + 1}/{len(basis_paths)} reconstructed {row_index + 1}/{len(paths)}", flush=True)
            if ranks is None:
                ranks, alphas, alpha_sources = chunk_ranks, chunk_alphas, chunk_sources
            elif (chunk_ranks, chunk_alphas, chunk_sources) != (ranks, alphas, alpha_sources):
                raise ValueError(f"rank/alpha metadata changed across chunks: {category}")
            centered = torch.from_numpy(matrix)
            centered.sub_(torch.from_numpy(mean))
            projected = torch.mm(centered, torch.from_numpy(components).t()).numpy().astype(np.float32, copy=False)
            if not bool(np.isfinite(projected).all()):
                raise FloatingPointError(f"non-finite projection: {category}/chunk{chunk_index}")
            projected_chunks.append(projected.copy())
            del matrix, centered, projected, mean, components
            gc.collect()
        vectors = np.concatenate(projected_chunks, axis=1).astype(np.float32, copy=False)
        if vectors.shape != (args.expected_models, 512):
            raise ValueError(f"unexpected final score shape: {vectors.shape}")
        atomic_savez(output_path, vectors=vectors, model_ids=np.asarray(ids), category=np.array(category))
        assert ranks is not None and alphas is not None and alpha_sources is not None
        row = {
            "status": "success",
            "category_index": category_index,
            "category": category,
            "model_count": args.expected_models,
            "dense_dimension": total_dim,
            "chunk_count": len(basis_paths),
            "score_shape": [args.expected_models, 512],
            "score_path": str(output_path),
            "training_basis_paths": [str(path) for path in basis_paths],
            "rank_counts": dict(sorted(Counter(ranks).items())),
            "alpha_source_counts": dict(sorted(Counter(alpha_sources).items())),
            "alpha_min": min(alphas),
            "alpha_max": max(alphas),
            "elapsed_seconds": time.time() - started,
        }
        append_jsonl(args.manifest, row)
        print(f"[{category_index + 1}/264] completed shape={vectors.shape} seconds={row['elapsed_seconds']:.1f}", flush=True)
        del projected_chunks, vectors
        gc.collect()
    print("all 264 evaluation categories projected through the fixed training PCA", flush=True)


if __name__ == "__main__":
    main()
