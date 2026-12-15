#!/usr/bin/env python3
"""Prepare and validate the 60-image replacement experiment for model 94629."""
from __future__ import annotations

import argparse
import json
import math
from collections import defaultdict
from pathlib import Path

from pilot_scoring_common import read_jsonl, sha256_file
from prepare_txt2img_pilot50 import scale_label, write_jsonl

MODEL_ID = "94629"
PROMPT_TYPES = ("minimal", "core", "context_1", "context_2")
SEEDS = (42, 123, 456)
SCALES = (0.0, 0.4, 0.8, 1.2, 1.6)
BASE_SHA256 = "879db523c30d3b9017143d56705015e15a2cb5628762c11d086fed9538abd7fd"


def normalize_prompt(value: str) -> str:
    return " ".join(value.replace("\u2011", "-").replace("\u00a0", " ").split())


def finalize(output: Path) -> None:
    plan = read_jsonl(output / "generation_plan.jsonl")
    expected = {str(row["generation_id"]): row for row in plan}
    latest = {
        str(row["generation_id"]): row
        for row in read_jsonl(output / "generation_results_raw.jsonl")
    }
    if set(latest) != set(expected):
        raise ValueError(
            f"result IDs differ: missing={len(set(expected)-set(latest))}, "
            f"unexpected={len(set(latest)-set(expected))}"
        )
    seed_hashes: dict[int, set[str]] = defaultdict(set)
    for generation_id, row in latest.items():
        if row.get("generation_status") != "success":
            raise ValueError(f"generation failed: {generation_id}")
        reference = expected[generation_id]
        for key in ("model_id", "prompt_type", "prompt", "seed", "scale", "lora_sha256"):
            if row[key] != reference[key]:
                raise ValueError(f"plan mismatch: {generation_id}.{key}")
        image = output / row["image_relpath"]
        if sha256_file(image) != row["image_sha256"]:
            raise ValueError(f"image hash mismatch: {generation_id}")
        seed_hashes[int(row["seed"])].add(str(row["latent_sha256"]))
    if any(len(values) != 1 for values in seed_hashes.values()) or set(seed_hashes) != set(SEEDS):
        raise ValueError("fixed initial noise validation failed")
    ordered = [latest[str(row["generation_id"])] for row in plan]
    write_jsonl(output / "generation_results.jsonl", ordered)
    summary = {
        "schema_version": "replacement94629-generation-summary-v1",
        "model_id": MODEL_ID,
        "image_count": len(ordered),
        "failures": 0,
        "image_hashes_verified": True,
        "fixed_initial_noise": True,
        "generation_results_sha256": sha256_file(output / "generation_results.jsonl"),
    }
    (output / "generation_summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary), flush=True)


def prepare(root: Path, output: Path) -> None:
    checkpoint = root / "checkpoints/dreamshaper_8.safetensors"
    if sha256_file(checkpoint) != BASE_SHA256:
        raise ValueError("DreamShaper 8 checkpoint differs")
    lora = root / f"data/stylus_sd15_anyrank_train1000_loras/{MODEL_ID}.safetensors"
    lora_sha = sha256_file(lora)
    prompts_path = root / "data/gptoss120b_prompts_all2000_v1p2.jsonl"
    metadata_path = root / "data/stylusdocsv2_sd15_anyrank_layer264_valid_metadata_2000.jsonl"
    prompt_row = next(row for row in read_jsonl(prompts_path) if str(row["model_id"]) == MODEL_ID)
    metadata = next(row for row in read_jsonl(metadata_path) if str(row["model_id"]) == MODEL_ID)
    recommended_weight = float(prompt_row["recommended_weight"])
    if not math.isfinite(recommended_weight) or recommended_weight <= 0:
        raise ValueError("invalid recommended weight")
    trigger = normalize_prompt(str(prompt_row.get("selected_trigger") or ""))

    output.mkdir(parents=True, exist_ok=True)
    write_jsonl(output / "metadata.jsonl", [metadata])
    plan = []
    for prompt_type in PROMPT_TYPES:
        raw = str(prompt_row["prompts"][prompt_type])
        prompt = normalize_prompt(raw)
        if prompt_row.get("trigger_type") == "explicit_trigger" and trigger.casefold() not in prompt.casefold():
            raise ValueError(f"selected trigger missing from {prompt_type}")
        for seed in SEEDS:
            for scale in SCALES:
                plan.append({
                    "schema_version": "replacement94629-generation-plan-v1",
                    "generation_id": f"{MODEL_ID}__{prompt_type}__seed{seed}__scale{scale_label(scale)}",
                    "train_index": 373,
                    "model_id": MODEL_ID,
                    "title": prompt_row.get("title"),
                    "trigger_type": prompt_row.get("trigger_type", "unknown"),
                    "prompt_type": prompt_type,
                    "prompt_raw": raw,
                    "prompt": prompt,
                    "scale": scale,
                    "seed": seed,
                    "recommended_weight": recommended_weight,
                    "relative_scale": scale / recommended_weight,
                    "lora_path": f"data/stylus_sd15_anyrank_train1000_loras/{MODEL_ID}.safetensors",
                    "lora_sha256": lora_sha,
                    "image_relpath": f"images/{MODEL_ID}/{prompt_type}/seed_{seed}/scale_{scale_label(scale)}.png",
                    "evaluation_scales": list(SCALES),
                    "split": "train",
                })
    if len(plan) != 60 or len({row["generation_id"] for row in plan}) != 60:
        raise AssertionError("replacement plan must contain 60 unique rows")
    write_jsonl(output / "generation_plan.jsonl", plan)
    experiment = {
        "schema_version": "replacement94629-dreamshaper8-s3-scale5-v1",
        "purpose": "replace excluded model 360686 in Train1000",
        "removed_model_id": "360686",
        "replacement_model_id": MODEL_ID,
        "prompt_types": list(PROMPT_TYPES),
        "seeds": list(SEEDS),
        "scales": list(SCALES),
        "image_count": 60,
        "base_model": "DreamShaper 8",
        "base_model_sha256": BASE_SHA256,
        "lora_sha256": lora_sha,
        "plan_sha256": sha256_file(output / "generation_plan.jsonl"),
        "prompt_source_sha256": sha256_file(prompts_path),
        "metadata_source_sha256": sha256_file(metadata_path),
    }
    (output / "experiment.json").write_text(json.dumps(experiment, indent=2) + "\n")
    print(json.dumps(experiment), flush=True)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--finalize", action="store_true")
    args = parser.parse_args()
    if args.finalize:
        finalize(args.output.resolve())
    else:
        prepare(args.root.resolve(), args.output.resolve())


if __name__ == "__main__":
    main()
