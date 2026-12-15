#!/usr/bin/env python3
"""Reconstruct arbitrary-rank LoRAs and fit per-layer randomized PCA.

For every layer, the dense update is reconstructed as

    delta_W = (alpha / rank) * (B @ A)

The dense/flattened training matrix exists only in RAM.  It is never written to
disk.  PCA scores and (by default) the fitted PCA basis are saved so that the
same transform can later be applied to validation/test LoRAs.
"""

from __future__ import annotations

import argparse
import gc
import hashlib
import json
import os
import re
import time
from collections import Counter
from pathlib import Path
from typing import Any

import numpy as np
import torch
from safetensors import safe_open


FF_NET_2_CATEGORIES = {
    "lora_unet_down_blocks_2_attentions_0_transformer_blocks_0_ff_net_2.",
    "lora_unet_down_blocks_2_attentions_1_transformer_blocks_0_ff_net_2.",
    "lora_unet_mid_block_attentions_0_transformer_blocks_0_ff_net_2.",
    "lora_unet_up_blocks_1_attentions_0_transformer_blocks_0_ff_net_2.",
    "lora_unet_up_blocks_1_attentions_1_transformer_blocks_0_ff_net_2.",
    "lora_unet_up_blocks_1_attentions_2_transformer_blocks_0_ff_net_2.",
}

FF_NET_0_PROJ_CATEGORIES = {
    "lora_unet_down_blocks_2_attentions_0_transformer_blocks_0_ff_net_0_proj.",
    "lora_unet_down_blocks_2_attentions_1_transformer_blocks_0_ff_net_0_proj.",
    "lora_unet_mid_block_attentions_0_transformer_blocks_0_ff_net_0_proj.",
    "lora_unet_up_blocks_1_attentions_0_transformer_blocks_0_ff_net_0_proj.",
    "lora_unet_up_blocks_1_attentions_1_transformer_blocks_0_ff_net_0_proj.",
    "lora_unet_up_blocks_1_attentions_2_transformer_blocks_0_ff_net_0_proj.",
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--ids", type=Path, required=True)
    parser.add_argument("--lora-dir", type=Path, required=True)
    parser.add_argument("--category-json", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--components", type=int, default=512)
    parser.add_argument("--oversample", type=int, default=8)
    parser.add_argument("--power-iterations", type=int, default=2)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", default="auto", choices=["auto", "cpu", "cuda"])
    parser.add_argument("--limit-ids", type=int)
    parser.add_argument("--limit-categories", type=int)
    parser.add_argument("--category-start", type=int, default=0)
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument(
        "--no-save-pca-basis",
        action="store_true",
        help="Save only training scores. Not suitable if the transform must be reused.",
    )
    return parser.parse_args()


def read_nonempty_lines(path: Path) -> list[str]:
    return [line.strip() for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def safe_name(category: str) -> str:
    return re.sub(r"[^A-Za-z0-9_.-]", "_", category).rstrip(".")


def atomic_savez(path: Path, **arrays: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    with temporary.open("wb") as handle:
        np.savez(handle, **arrays)
        handle.flush()
        os.fsync(handle.fileno())
    os.replace(temporary, path)


def append_manifest(path: Path, row: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n")
        handle.flush()
        os.fsync(handle.fileno())


def parse_global_alpha(metadata: dict[str, str] | None) -> float | None:
    if not metadata:
        return None
    value = metadata.get("ss_network_alpha")
    if value is None:
        return None
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


def output_shape(down_shape: tuple[int, ...], up_shape: tuple[int, ...]) -> tuple[int, ...]:
    if down_shape[0] != up_shape[1]:
        raise ValueError(f"rank mismatch: down={down_shape}, up={up_shape}")
    if len(down_shape) == 2 and len(up_shape) == 2:
        return up_shape[0], down_shape[1]
    if len(down_shape) == 4 and len(up_shape) == 4:
        if up_shape[2:] == (1, 1):
            return up_shape[0], down_shape[1], down_shape[2], down_shape[3]
        if down_shape[2:] == (1, 1):
            return up_shape[0], down_shape[1], up_shape[2], up_shape[3]
    raise ValueError(f"unsupported LoRA convolution: down={down_shape}, up={up_shape}")


def reconstruct_one(
    path: Path,
    category: str,
    device: torch.device,
) -> tuple[torch.Tensor, int, float, str]:
    down_key = category + "lora_down.weight"
    up_key = category + "lora_up.weight"
    alpha_key = category + "alpha"
    with safe_open(path, framework="pt", device="cpu") as handle:
        keys = set(handle.keys())
        if down_key not in keys or up_key not in keys:
            raise KeyError(f"missing LoRA pair for {category} in {path.name}")
        down = handle.get_tensor(down_key).to(device=device, dtype=torch.float32)
        up = handle.get_tensor(up_key).to(device=device, dtype=torch.float32)
        rank = int(down.shape[0])
        if alpha_key in keys:
            alpha = float(handle.get_tensor(alpha_key).reshape(-1)[0].item())
            alpha_source = "tensor"
        else:
            global_alpha = parse_global_alpha(handle.metadata())
            if global_alpha is None:
                alpha = float(rank)
                alpha_source = "rank_fallback"
            else:
                alpha = global_alpha
                alpha_source = "ss_network_alpha"

    if down.ndim == 2 and up.ndim == 2:
        dense = up @ down
    elif down.ndim == 4 and up.ndim == 4 and tuple(up.shape[2:]) == (1, 1):
        dense = (up[:, :, 0, 0] @ down.reshape(rank, -1)).reshape(
            up.shape[0], down.shape[1], down.shape[2], down.shape[3]
        )
    elif down.ndim == 4 and up.ndim == 4 and tuple(down.shape[2:]) == (1, 1):
        dense = torch.einsum("orhw,ri->oihw", up, down[:, :, 0, 0])
    else:
        raise ValueError(
            f"unsupported LoRA convolution in {path.name}: "
            f"down={tuple(down.shape)}, up={tuple(up.shape)}"
        )
    dense.mul_(alpha / rank)
    return dense.reshape(-1), rank, alpha, alpha_source


def category_dimension(first_path: Path, category: str) -> int:
    with safe_open(first_path, framework="pt", device="cpu") as handle:
        down_shape = tuple(handle.get_slice(category + "lora_down.weight").get_shape())
        up_shape = tuple(handle.get_slice(category + "lora_up.weight").get_shape())
    return int(np.prod(output_shape(down_shape, up_shape), dtype=np.int64))


def chunk_spec(category: str, total_dim: int, components: int) -> list[tuple[int, int, int]]:
    if category in FF_NET_0_PROJ_CATEGORIES:
        n_chunks = 4
    elif category in FF_NET_2_CATEGORIES:
        n_chunks = 2
    else:
        n_chunks = 1
    if total_dim % n_chunks:
        raise ValueError(f"dimension {total_dim} is not divisible by {n_chunks}: {category}")
    width = total_dim // n_chunks
    base = components // n_chunks
    remainder = components % n_chunks
    result = []
    for index in range(n_chunks):
        count = base + (1 if index < remainder else 0)
        result.append((index * width, (index + 1) * width, count))
    return result


def build_dense_chunk(
    paths: list[Path],
    category: str,
    start: int,
    end: int,
    total_dim: int,
    device: torch.device,
) -> tuple[np.ndarray, list[int], list[float], list[str]]:
    matrix = np.empty((len(paths), end - start), dtype=np.float32)
    ranks: list[int] = []
    alphas: list[float] = []
    alpha_sources: list[str] = []
    for row_index, path in enumerate(paths):
        flat, rank, alpha, alpha_source = reconstruct_one(path, category, device)
        if flat.numel() != total_dim:
            raise ValueError(
                f"dense dimension mismatch for {path.name}/{category}: "
                f"{flat.numel()} != {total_dim}"
            )
        matrix[row_index] = flat[start:end].detach().cpu().numpy()
        ranks.append(rank)
        alphas.append(alpha)
        alpha_sources.append(alpha_source)
        del flat
        if device.type == "cuda" and (row_index + 1) % 50 == 0:
            torch.cuda.empty_cache()
        if (row_index + 1) % 50 == 0 or row_index + 1 == len(paths):
            print(
                f"    reconstructed {row_index + 1}/{len(paths)} "
                f"features={end - start}",
                flush=True,
            )
    return matrix, ranks, alphas, alpha_sources


def fit_randomized_pca(
    matrix: np.ndarray,
    requested_components: int,
    oversample: int,
    niter: int,
    seed: int,
    device: torch.device,
) -> tuple[np.ndarray, dict[str, np.ndarray]]:
    sample_count, feature_count = matrix.shape
    components = min(requested_components, sample_count - 1, feature_count)
    if components < 1:
        raise ValueError(f"cannot fit PCA to shape {matrix.shape}")
    q = min(components + oversample, sample_count - 1, feature_count)
    torch.manual_seed(seed)
    if device.type == "cuda":
        torch.cuda.manual_seed_all(seed)
    tensor = torch.from_numpy(matrix).to(device=device, dtype=torch.float32)
    mean = tensor.mean(dim=0)
    tensor.sub_(mean)
    total_variance = tensor.square().sum() / (sample_count - 1)
    u, singular_values, v = torch.pca_lowrank(
        tensor,
        q=q,
        center=False,
        niter=niter,
    )
    scores = (u[:, :components] * singular_values[:components]).cpu().numpy().astype(np.float32)
    explained_variance = singular_values[:components].square() / (sample_count - 1)
    model = {
        "mean": mean.cpu().numpy().astype(np.float32),
        "components": v[:, :components].T.contiguous().cpu().numpy().astype(np.float32),
        "explained_variance": explained_variance.cpu().numpy().astype(np.float32),
        "explained_variance_ratio": (
            explained_variance / total_variance
        ).cpu().numpy().astype(np.float32),
        "singular_values": singular_values[:components].cpu().numpy().astype(np.float32),
        "sample_count": np.array(sample_count, dtype=np.int64),
        "feature_count": np.array(feature_count, dtype=np.int64),
    }
    del tensor, mean, u, singular_values, v, total_variance
    if device.type == "cuda":
        torch.cuda.empty_cache()
    return scores, model


def category_seed(base_seed: int, category: str, chunk_index: int) -> int:
    payload = f"{base_seed}:{category}:{chunk_index}".encode("utf-8")
    return int.from_bytes(hashlib.sha256(payload).digest()[:4], "little") % (2**31)


def main() -> int:
    args = parse_args()
    ids = read_nonempty_lines(args.ids)
    if args.limit_ids is not None:
        ids = ids[: args.limit_ids]
    categories = json.loads(args.category_json.read_text(encoding="utf-8"))
    if not isinstance(categories, list):
        raise ValueError("category JSON must be a list")
    categories = categories[args.category_start :]
    if args.limit_categories is not None:
        categories = categories[: args.limit_categories]
    if len(ids) < 2:
        raise ValueError("at least two model IDs are required")
    paths = [args.lora_dir / f"{model_id}.safetensors" for model_id in ids]
    missing = [str(path) for path in paths if not path.is_file()]
    if missing:
        raise FileNotFoundError(f"missing {len(missing)} inputs; first={missing[0]}")

    if args.device == "auto":
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    else:
        device = torch.device(args.device)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested but is unavailable")
    torch.set_grad_enabled(False)
    if device.type == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False

    args.output_dir.mkdir(parents=True, exist_ok=True)
    score_dir = args.output_dir / "scores"
    basis_dir = args.output_dir / "pca_basis"
    score_dir.mkdir(parents=True, exist_ok=True)
    if not args.no_save_pca_basis:
        basis_dir.mkdir(parents=True, exist_ok=True)

    run_metadata = {
        "schema_version": "anyrank-alpha-over-rank-pca-v1",
        "formula": "delta_W = (alpha / rank) * (B @ A)",
        "flat_vectors_saved": False,
        "pca_algorithm": "torch.pca_lowrank randomized PCA",
        "ids_path": str(args.ids),
        "ids_sha256": sha256_file(args.ids),
        "category_json": str(args.category_json),
        "category_sha256": sha256_file(args.category_json),
        "model_count": len(ids),
        "category_count": len(categories),
        "requested_components": args.components,
        "oversample": args.oversample,
        "power_iterations": args.power_iterations,
        "seed": args.seed,
        "device": str(device),
        "torch_version": torch.__version__,
        "numpy_version": np.__version__,
        "save_pca_basis": not args.no_save_pca_basis,
    }
    (args.output_dir / "run_config.json").write_text(
        json.dumps(run_metadata, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )

    print(json.dumps(run_metadata, ensure_ascii=False, sort_keys=True), flush=True)
    for category_index, category in enumerate(categories, args.category_start):
        started = time.time()
        name = safe_name(category)
        score_path = score_dir / f"{category_index:03d}_{name}.npz"
        total_dim = category_dimension(paths[0], category)
        specs = chunk_spec(category, total_dim, args.components)
        basis_paths = [
            basis_dir / f"{category_index:03d}_{name}.chunk{chunk_index:02d}.npz"
            for chunk_index in range(len(specs))
        ]
        complete = score_path.is_file() and (
            args.no_save_pca_basis or all(path.is_file() for path in basis_paths)
        )
        if complete and not args.overwrite:
            print(f"[{category_index + 1}/264] skip_exists {category}", flush=True)
            continue

        print(
            f"[{category_index + 1}/264] category={category} dense_dim={total_dim} "
            f"chunks={len(specs)}",
            flush=True,
        )
        score_chunks: list[np.ndarray] = []
        first_ranks: list[int] | None = None
        first_alphas: list[float] | None = None
        first_sources: list[str] | None = None
        for chunk_index, (start, end, chunk_components) in enumerate(specs):
            print(
                f"  chunk={chunk_index + 1}/{len(specs)} range=[{start},{end}) "
                f"components={chunk_components}",
                flush=True,
            )
            matrix, ranks, alphas, sources = build_dense_chunk(
                paths, category, start, end, total_dim, device
            )
            scores, pca_model = fit_randomized_pca(
                matrix,
                requested_components=chunk_components,
                oversample=args.oversample,
                niter=args.power_iterations,
                seed=category_seed(args.seed, category, chunk_index),
                device=device,
            )
            if not args.no_save_pca_basis:
                atomic_savez(
                    basis_paths[chunk_index],
                    **pca_model,
                    category=np.array(category),
                    chunk_start=np.array(start, dtype=np.int64),
                    chunk_end=np.array(end, dtype=np.int64),
                    reconstruction_formula=np.array("delta_W = (alpha / rank) * (B @ A)"),
                )
            score_chunks.append(scores)
            if first_ranks is None:
                first_ranks, first_alphas, first_sources = ranks, alphas, sources
            del matrix, scores, pca_model, ranks, alphas, sources
            gc.collect()
            if device.type == "cuda":
                torch.cuda.empty_cache()

        final_scores = np.concatenate(score_chunks, axis=1).astype(np.float32, copy=False)
        atomic_savez(
            score_path,
            vectors=final_scores,
            model_ids=np.asarray(ids),
            category=np.array(category),
        )
        assert first_ranks is not None and first_alphas is not None and first_sources is not None
        row = {
            "status": "success",
            "category_index": category_index,
            "category": category,
            "model_count": len(ids),
            "dense_dimension": total_dim,
            "chunk_count": len(specs),
            "chunk_specs": specs,
            "score_shape": list(final_scores.shape),
            "score_path": str(score_path),
            "basis_paths": [] if args.no_save_pca_basis else [str(path) for path in basis_paths],
            "rank_counts": dict(sorted(Counter(first_ranks).items())),
            "alpha_source_counts": dict(sorted(Counter(first_sources).items())),
            "alpha_min": min(first_alphas),
            "alpha_max": max(first_alphas),
            "elapsed_seconds": time.time() - started,
        }
        append_manifest(args.manifest, row)
        print(
            f"[{category_index + 1}/264] completed shape={tuple(final_scores.shape)} "
            f"seconds={row['elapsed_seconds']:.1f}",
            flush=True,
        )
        del score_chunks, final_scores
        gc.collect()

    print("all selected categories completed", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
