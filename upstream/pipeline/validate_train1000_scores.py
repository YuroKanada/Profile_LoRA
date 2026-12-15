#!/usr/bin/env python3
"""Validate and merge full-coverage scores for the filtered Train1000 set."""
from __future__ import annotations

import argparse
import json
import math
import statistics
from pathlib import Path

from pilot_scoring_common import read_jsonl, sha256_file

SOURCES = {
    "hpsv3": ("raw/hpsv3.jsonl", ("hpsv3",)),
    "qrealign": ("raw/qrealign.jsonl", ("qrealign_quality", "qrealign_aesthetic")),
    "dinov3": ("raw/dinov3.jsonl", ("dinov3_cosine_to_scale0", "dinov3_effect_to_scale0")),
}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--experiment", type=Path, required=True)
    parser.add_argument("--score-dir-name", default="scores_v1")
    parser.add_argument("--expected-images", type=int, required=True)
    parser.add_argument("--expected-loras", type=int, required=True)
    args = parser.parse_args()
    experiment = args.experiment.resolve()
    score_dir = experiment / args.score_dir_name
    manifest = read_jsonl(score_dir / "eval_manifest.jsonl")
    if len(manifest) != args.expected_images:
        raise ValueError(f"expected {args.expected_images} manifest rows, found {len(manifest)}")
    expected = {str(row["generation_id"]): row for row in manifest}
    if len(expected) != len(manifest):
        raise ValueError("duplicate generation IDs in evaluation manifest")
    lora_count = len({str(row["model_id"]) for row in manifest})
    if lora_count != args.expected_loras:
        raise ValueError(f"expected {args.expected_loras} LoRAs, found {lora_count}")

    by_source: dict[str, dict[str, dict]] = {}
    stats: dict[str, dict] = {}
    for source, (relative_path, metric_names) in SOURCES.items():
        path = score_dir / relative_path
        rows = read_jsonl(path)
        ids = [str(row["generation_id"]) for row in rows]
        if len(ids) != len(set(ids)):
            raise ValueError(f"duplicate generation IDs in {path}")
        if set(ids) != set(expected):
            raise ValueError(
                f"{source} coverage differs: missing={len(set(expected)-set(ids))}, "
                f"unexpected={len(set(ids)-set(expected))}"
            )
        mapping = {str(row["generation_id"]): row for row in rows}
        for generation_id, row in mapping.items():
            reference = expected[generation_id]
            for key in ("group_id", "model_id", "prompt_type", "seed", "scale"):
                if row[key] != reference[key]:
                    raise ValueError(f"{source} metadata mismatch: {generation_id}.{key}")
            for metric in metric_names:
                if not math.isfinite(float(row[metric])):
                    raise ValueError(f"non-finite {metric}: {generation_id}")
        by_source[source] = mapping
        for metric in metric_names:
            values = [float(row[metric]) for row in rows]
            stats[metric] = {
                "min": min(values), "max": max(values), "mean": statistics.fmean(values)
            }

    scale0_effect = [
        abs(float(by_source["dinov3"][generation_id]["dinov3_effect_to_scale0"]))
        for generation_id, row in expected.items() if float(row["scale"]) == 0.0
    ]
    if max(scale0_effect) > 1e-4:
        raise ValueError(f"DINOv3 scale-zero self-distance is too large: {max(scale0_effect)}")

    merged_path = score_dir / "scores_merged.jsonl"
    with merged_path.open("w", encoding="utf-8") as handle:
        for row in manifest:
            generation_id = str(row["generation_id"])
            merged = {
                "generation_id": generation_id,
                "group_id": row["group_id"],
                "model_id": str(row["model_id"]),
                "prompt_type": row["prompt_type"],
                "seed": int(row["seed"]),
                "scale": float(row["scale"]),
            }
            for source, (_, metric_names) in SOURCES.items():
                for metric in metric_names:
                    merged[metric] = float(by_source[source][generation_id][metric])
            handle.write(json.dumps(merged, sort_keys=True) + "\n")

    summary = {
        "schema_version": "train1000-score-validation-v1",
        "image_count": len(manifest),
        "lora_count": lora_count,
        "group_count": len({str(row["group_id"]) for row in manifest}),
        "excluded_model_ids": ["360686"],
        "complete_coverage": True,
        "finite_scores": True,
        "scale0_dinov3_self_distance_max_abs": max(scale0_effect),
        "metrics": stats,
        "source_sha256": {
            source: sha256_file(score_dir / relative_path)
            for source, (relative_path, _) in SOURCES.items()
        },
        "merged_sha256": sha256_file(merged_path),
    }
    (score_dir / "validation_summary.json").write_text(
        json.dumps(summary, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps(summary), flush=True)


if __name__ == "__main__":
    main()
