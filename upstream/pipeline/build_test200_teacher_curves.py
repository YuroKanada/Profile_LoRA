#!/usr/bin/env python3
"""Validate evaluation scores and build five-seed held-out teacher curves."""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import statistics
from collections import defaultdict
from pathlib import Path

import numpy as np


PROMPTS = ("minimal", "core", "context_1", "context_2")
SCALES = (0.0, 0.4, 0.8, 1.2, 1.6)
SEEDS = (1198203812, 2809303199, 4047181005, 1033692107, 3743313549)
METRICS = ("hpsv3", "qrealign_quality", "qrealign_aesthetic", "dinov3_effect_to_scale0")
SOURCES = {
    "hpsv3": ("hpsv3",),
    "qrealign": ("qrealign_quality", "qrealign_aesthetic"),
    "dinov3": ("dinov3_cosine_to_scale0", "dinov3_effect_to_scale0"),
}


def read_jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def write_jsonl(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        "".join(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n" for row in rows),
        encoding="utf-8",
    )


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def validate_pca(
    pca_dir: Path,
    ids: list[str],
    components: int,
) -> None:
    score_paths = sorted((pca_dir / "scores").glob("*.npz"))
    if len(score_paths) != 264:
        raise ValueError(f"expected 264 PCA score files, found {len(score_paths)}")
    for path in score_paths:
        with np.load(path, allow_pickle=False) as data:
            if data["vectors"].shape != (len(ids), components):
                raise ValueError(f"invalid PCA score shape: {path}")
            if data["model_ids"].astype(str).tolist() != ids:
                raise ValueError(f"PCA ID order mismatch: {path}")
            if not bool(np.isfinite(data["vectors"]).all()):
                raise ValueError(f"non-finite PCA scores: {path}")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--experiment", type=Path, required=True)
    parser.add_argument("--train-ids", type=Path, required=True)
    parser.add_argument("--pca-dir", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--ids", type=Path, required=True)
    parser.add_argument("--expected-loras", type=int, required=True)
    parser.add_argument("--pca-components", type=int, default=512)
    parser.add_argument("--forbidden-ids", type=Path, action="append", default=[])
    parser.add_argument("--role", default="held-out test addition")
    args = parser.parse_args()
    exp = args.experiment.resolve()
    score_dir = exp / "scores_v1"
    ids = [line.strip() for line in args.ids.read_text().splitlines() if line.strip()]
    forbidden = {
        line.strip() for line in args.train_ids.read_text().splitlines() if line.strip()
    }
    for path in args.forbidden_ids:
        forbidden.update(
            line.strip() for line in path.read_text().splitlines() if line.strip()
        )
    if (
        len(ids) != args.expected_loras
        or len(set(ids)) != args.expected_loras
        or set(ids) & forbidden
    ):
        raise ValueError("evaluation split is invalid or overlaps a forbidden split")
    validate_pca(args.pca_dir, ids, args.pca_components)

    manifest = read_jsonl(score_dir / "eval_manifest.jsonl")
    expected = {str(row["generation_id"]): row for row in manifest}
    expected_images = args.expected_loras * len(PROMPTS) * len(SCALES) * len(SEEDS)
    if len(manifest) != expected_images or len(expected) != expected_images:
        raise ValueError(
            f"evaluation manifest must contain {expected_images} unique images"
        )
    if {str(row["model_id"]) for row in manifest} != set(ids):
        raise ValueError("evaluation manifest IDs differ from selected evaluation IDs")

    source_maps: dict[str, dict[str, dict]] = {}
    stats = {}
    for source, metric_names in SOURCES.items():
        path = score_dir / "raw" / f"{source}.jsonl"
        rows = read_jsonl(path)
        mapping = {str(row["generation_id"]): row for row in rows}
        if len(rows) != len(mapping) or set(mapping) != set(expected):
            raise ValueError(f"incomplete or duplicate {source} scores")
        for generation_id, row in mapping.items():
            reference = expected[generation_id]
            for key in ("group_id", "model_id", "prompt_type", "seed", "scale"):
                if row[key] != reference[key]:
                    raise ValueError(f"{source} metadata mismatch: {generation_id}.{key}")
            for metric in metric_names:
                if not math.isfinite(float(row[metric])):
                    raise ValueError(f"non-finite {source}.{metric}: {generation_id}")
        source_maps[source] = mapping
        for metric in metric_names:
            values = [float(row[metric]) for row in rows]
            stats[metric] = {"min": min(values), "max": max(values), "mean": statistics.fmean(values)}

    merged = []
    for reference in manifest:
        generation_id = str(reference["generation_id"])
        row = {
            "generation_id": generation_id,
            "group_id": reference["group_id"],
            "model_id": str(reference["model_id"]),
            "prompt_type": str(reference["prompt_type"]),
            "seed": int(reference["seed"]),
            "scale": float(reference["scale"]),
        }
        for source, metric_names in SOURCES.items():
            for metric in metric_names:
                row[metric] = float(source_maps[source][generation_id][metric])
        merged.append(row)
    write_jsonl(args.output / "image_scores_merged.jsonl", merged)

    grouped: dict[tuple[str, str, float], list[dict]] = defaultdict(list)
    for row in merged:
        grouped[str(row["model_id"]), str(row["prompt_type"]), float(row["scale"])].append(row)
    points = []
    for model_id in ids:
        for prompt_type in PROMPTS:
            for scale in SCALES:
                members = grouped[model_id, prompt_type, scale]
                if sorted(int(row["seed"]) for row in members) != sorted(SEEDS):
                    raise ValueError(f"seed coverage mismatch: {model_id}/{prompt_type}/{scale}")
                point = {"model_id": model_id, "prompt_type": prompt_type, "scale": scale, "seed_count": 5}
                for metric in METRICS:
                    values = [float(row[metric]) for row in members]
                    point[f"{metric}_mean"] = statistics.fmean(values)
                    point[f"{metric}_sd"] = statistics.stdev(values)
                points.append(point)
    expected_points = args.expected_loras * len(PROMPTS) * len(SCALES)
    if len(points) != expected_points:
        raise AssertionError(f"expected {expected_points} curve points")
    write_jsonl(args.output / "teacher_curve_points.jsonl", points)

    point_map = {(row["model_id"], row["prompt_type"], row["scale"]): row for row in points}
    vectors = []
    for model_id in ids:
        for prompt_type in PROMPTS:
            vector = {"model_id": model_id, "prompt_type": prompt_type, "scales": list(SCALES), "seed_count": 5}
            for metric in METRICS:
                vector[f"{metric}_mean"] = [point_map[model_id, prompt_type, scale][f"{metric}_mean"] for scale in SCALES]
                vector[f"{metric}_sd"] = [point_map[model_id, prompt_type, scale][f"{metric}_sd"] for scale in SCALES]
            vectors.append(vector)
    expected_vectors = args.expected_loras * len(PROMPTS)
    if len(vectors) != expected_vectors:
        raise AssertionError(f"expected {expected_vectors} curve vectors")
    write_jsonl(args.output / "teacher_curve_vectors.jsonl", vectors)

    scale0_effects = [abs(row["dinov3_effect_to_scale0"]) for row in merged if row["scale"] == 0.0]
    if max(scale0_effects) > 1e-4:
        raise ValueError(f"DINOv3 scale-zero self-distance is too large: {max(scale0_effects)}")
    summary = {
        "schema_version": "heldout-teacher-curves-v1",
        "role": args.role,
        "lora_count": args.expected_loras,
        "forbidden_overlap": 0,
        "image_score_count": len(merged),
        "curve_point_count": len(points),
        "curve_vector_count": len(vectors),
        "prompt_types": list(PROMPTS),
        "scales": list(SCALES),
        "seeds": list(SEEDS),
        "metrics": list(METRICS),
        "pca_score_file_count": 264,
        "pca_score_shape": [args.expected_loras, args.pca_components],
        "finite_scores": True,
        "complete_coverage": True,
        "scale0_dinov3_self_distance_max_abs": max(scale0_effects),
        "metric_statistics": stats,
        "selected_ids_sha256": sha256_file(args.ids),
        "image_scores_sha256": sha256_file(args.output / "image_scores_merged.jsonl"),
        "curve_points_sha256": sha256_file(args.output / "teacher_curve_points.jsonl"),
        "curve_vectors_sha256": sha256_file(args.output / "teacher_curve_vectors.jsonl"),
    }
    (args.output / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary), flush=True)


if __name__ == "__main__":
    main()
