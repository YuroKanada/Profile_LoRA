#!/usr/bin/env python3
"""Merge replacement scores and create three-seed mean teacher curves."""
from __future__ import annotations

import argparse
import csv
import json
import math
import statistics
from collections import defaultdict
from pathlib import Path

import matplotlib.pyplot as plt

from pilot_scoring_common import read_jsonl, sha256_file

METRICS = (
    "hpsv3",
    "qrealign_quality",
    "qrealign_aesthetic",
    "dinov3_effect_to_scale0",
)
SOURCES = {
    "hpsv3": ("hpsv3",),
    "qrealign": ("qrealign_quality", "qrealign_aesthetic"),
    "dinov3": ("dinov3_cosine_to_scale0", "dinov3_effect_to_scale0"),
}
SCALES = (0.0, 0.4, 0.8, 1.2, 1.6)
SEEDS = (42, 123, 456)
PROMPTS = ("minimal", "core", "context_1", "context_2")


def replacement_scores(experiment: Path) -> list[dict]:
    score_dir = experiment / "scores_v1"
    manifest = read_jsonl(score_dir / "eval_manifest.jsonl")
    expected = {str(row["generation_id"]): row for row in manifest}
    if len(expected) != 60:
        raise ValueError(f"expected 60 replacement images, found {len(expected)}")
    source_maps = {}
    for source, metric_names in SOURCES.items():
        rows = read_jsonl(score_dir / "raw" / f"{source}.jsonl")
        mapping = {str(row["generation_id"]): row for row in rows}
        if set(mapping) != set(expected) or len(rows) != len(mapping):
            raise ValueError(f"incomplete or duplicate replacement scores: {source}")
        for row in rows:
            for metric in metric_names:
                if not math.isfinite(float(row[metric])):
                    raise ValueError(f"non-finite {source}.{metric}")
        source_maps[source] = mapping
    merged = []
    for generation_id, reference in expected.items():
        row = {
            "generation_id": generation_id,
            "group_id": reference["group_id"],
            "model_id": str(reference["model_id"]),
            "prompt_type": reference["prompt_type"],
            "seed": int(reference["seed"]),
            "scale": float(reference["scale"]),
        }
        for source, metric_names in SOURCES.items():
            for metric in metric_names:
                row[metric] = float(source_maps[source][generation_id][metric])
        merged.append(row)
    return merged


def write_jsonl(path: Path, rows: list[dict]) -> None:
    with path.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--train-experiment", type=Path, required=True)
    parser.add_argument("--replacement-experiment", type=Path, required=True)
    parser.add_argument("--revised-ids", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    ids = [line.strip() for line in args.revised_ids.read_text().splitlines() if line.strip()]
    if len(ids) != 1000 or len(set(ids)) != 1000 or "360686" in ids or "94629" not in ids:
        raise ValueError("revised ID set is invalid")
    prior = read_jsonl(args.train_experiment / "scores_v1/scores_merged.jsonl")
    if len(prior) != 59940 or {str(row["model_id"]) for row in prior} != set(ids) - {"94629"}:
        raise ValueError("existing 999-LoRA score set does not match revised IDs")
    replacement = replacement_scores(args.replacement_experiment)
    all_scores = prior + replacement
    generation_ids = [str(row["generation_id"]) for row in all_scores]
    if len(all_scores) != 60000 or len(generation_ids) != len(set(generation_ids)):
        raise ValueError("revised image score set must contain 60,000 unique rows")
    write_jsonl(args.output / "image_scores_merged.jsonl", all_scores)

    grouped: dict[tuple[str, str, float], list[dict]] = defaultdict(list)
    for row in all_scores:
        grouped[(str(row["model_id"]), str(row["prompt_type"]), float(row["scale"]))].append(row)
    curve_rows = []
    for model_id in ids:
        for prompt_type in PROMPTS:
            for scale in SCALES:
                members = grouped[model_id, prompt_type, scale]
                if sorted(int(row["seed"]) for row in members) != list(SEEDS):
                    raise ValueError(f"seed coverage differs: {model_id}/{prompt_type}/{scale}")
                result = {"model_id": model_id, "prompt_type": prompt_type, "scale": scale, "seed_count": 3}
                for metric in METRICS:
                    values = [float(row[metric]) for row in members]
                    result[f"{metric}_mean"] = statistics.fmean(values)
                    result[f"{metric}_sd"] = statistics.stdev(values)
                curve_rows.append(result)
    if len(curve_rows) != 20000:
        raise AssertionError("expected 20,000 teacher-curve points")
    write_jsonl(args.output / "teacher_curve_points.jsonl", curve_rows)

    points = {(row["model_id"], row["prompt_type"], row["scale"]): row for row in curve_rows}
    vectors = []
    for model_id in ids:
        for prompt_type in PROMPTS:
            row = {"model_id": model_id, "prompt_type": prompt_type, "scales": list(SCALES), "seed_count": 3}
            for metric in METRICS:
                row[f"{metric}_mean"] = [points[model_id, prompt_type, scale][f"{metric}_mean"] for scale in SCALES]
                row[f"{metric}_sd"] = [points[model_id, prompt_type, scale][f"{metric}_sd"] for scale in SCALES]
            vectors.append(row)
    write_jsonl(args.output / "teacher_curve_vectors.jsonl", vectors)

    replacement_rows = [row for row in curve_rows if row["model_id"] == "94629"]
    with (args.output / "replacement94629_curve.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(replacement_rows[0]))
        writer.writeheader()
        writer.writerows(replacement_rows)

    figure, axes = plt.subplots(2, 2, figsize=(12, 8), constrained_layout=True)
    titles = {
        "hpsv3": "HPSv3",
        "qrealign_quality": "Q-ReAlign quality",
        "qrealign_aesthetic": "Q-ReAlign aesthetic",
        "dinov3_effect_to_scale0": "DINOv3 change from scale 0",
    }
    for axis, metric in zip(axes.flat, METRICS):
        for prompt_type in PROMPTS:
            rows = [points["94629", prompt_type, scale] for scale in SCALES]
            means = [row[f"{metric}_mean"] for row in rows]
            sds = [row[f"{metric}_sd"] for row in rows]
            axis.errorbar(SCALES, means, yerr=sds, marker="o", capsize=3, label=prompt_type)
        axis.set_title(titles[metric])
        axis.set_xlabel("LoRA scale")
        axis.grid(alpha=0.25)
    axes[0, 0].legend(fontsize=8)
    figure.suptitle("Replacement LoRA 94629: mean across 3 seeds (error bars: SD)")
    figure.savefig(args.output / "replacement94629_curves.png", dpi=160)
    plt.close(figure)

    summary = {
        "schema_version": "revised-train1000-teacher-curves-v1",
        "lora_count": 1000,
        "image_score_count": len(all_scores),
        "curve_point_count": len(curve_rows),
        "curve_vector_count": len(vectors),
        "prompt_types": list(PROMPTS),
        "scales": list(SCALES),
        "seeds": list(SEEDS),
        "metrics": list(METRICS),
        "removed_model_id": "360686",
        "replacement_model_id": "94629",
        "revised_ids_sha256": sha256_file(args.revised_ids),
        "image_scores_sha256": sha256_file(args.output / "image_scores_merged.jsonl"),
        "curve_points_sha256": sha256_file(args.output / "teacher_curve_points.jsonl"),
        "curve_vectors_sha256": sha256_file(args.output / "teacher_curve_vectors.jsonl"),
    }
    (args.output / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary), flush=True)


if __name__ == "__main__":
    main()
