#!/usr/bin/env python3
"""Prepare and finalize the fixed 1,000-LoRA training image generation."""
from __future__ import annotations

import argparse
import json
import math
import shutil
from collections import Counter, defaultdict
from pathlib import Path

from pilot_scoring_common import read_jsonl, sha256_file
from prepare_txt2img_pilot50 import normalize_prompt, scale_label, write_jsonl

OUTPUT_NAME = "txt2img_train1000_dreamshaper8_s3_scale5"
PROMPT_TYPES = ("minimal", "core", "context_1", "context_2")
SCALES = (0.0, 0.4, 0.8, 1.2, 1.6)
SEEDS = (42, 123, 456)
SHARD_COUNT = 3
BASE_SHA256 = "879db523c30d3b9017143d56705015e15a2cb5628762c11d086fed9538abd7fd"
NEGATIVE_PROMPT = (
    "worst quality, low quality, blurry, jpeg artifacts, watermark, signature, "
    "text, cropped, deformed, bad anatomy, bad proportions, extra limbs, extra fingers"
)


def validate_loras(root: Path, model_ids: list[str]) -> dict[str, str]:
    manifest_path = root / "data/stylus_sd15_anyrank_train1000_download_manifest.jsonl"
    recorded = {}
    for row in read_jsonl(manifest_path):
        if row.get("status") == "success" and row.get("sha256"):
            recorded[str(row["model_id"])] = str(row["sha256"])
    missing = set(model_ids) - set(recorded)
    if missing:
        raise ValueError(f"download manifest lacks successful hashes for {len(missing)} selected LoRAs")
    result = {}
    for index, model_id in enumerate(model_ids, 1):
        path = root / f"data/stylus_sd15_anyrank_train1000_loras/{model_id}.safetensors"
        if not path.is_file():
            raise FileNotFoundError(path)
        actual = sha256_file(path)
        if actual != recorded[model_id]:
            raise ValueError(f"LoRA hash differs: {model_id}")
        result[model_id] = actual
        if index % 100 == 0:
            print(f"verified LoRA files {index}/{len(model_ids)}", flush=True)
    return result


def validate_reuse_source(source: Path) -> None:
    summary = json.loads((source / "generation_summary.json").read_text())
    experiment = json.loads((source / "experiment.json").read_text())
    if summary.get("successful_images") != 36000 or not summary.get("image_hashes_verified"):
        raise ValueError("the 100-LoRA source did not pass generation validation")
    if experiment.get("base_model_sha256") != BASE_SHA256:
        raise ValueError("reuse source uses a different base model")


def copy_reused(source: Path, source_row: dict, output: Path, plan_row: dict) -> dict:
    for key in ("generation_id", "model_id", "prompt_type", "prompt", "seed", "scale", "lora_sha256"):
        if source_row[key] != plan_row[key]:
            raise ValueError(f"reuse mismatch {plan_row['generation_id']}.{key}")
    expected_settings = {
        "width": 512,
        "height": 512,
        "steps": 30,
        "cfg": 7.0,
        "negative_prompt": NEGATIVE_PROMPT,
        "scheduler": "DPMSolverMultistepScheduler",
        "algorithm_type": "dpmsolver++",
        "solver_order": 2,
        "use_karras_sigmas": True,
    }
    for key, expected in expected_settings.items():
        if source_row.get(key) != expected:
            raise ValueError(f"reuse generation setting differs: {plan_row['generation_id']}.{key}")
    source_image = source / source_row["image_relpath"]
    if sha256_file(source_image) != source_row["image_sha256"]:
        raise ValueError(f"reuse source image hash differs: {source_image}")
    destination = output / plan_row["image_relpath"]
    destination.parent.mkdir(parents=True, exist_ok=True)
    if destination.exists():
        if sha256_file(destination) != source_row["image_sha256"]:
            raise ValueError(f"existing reused image differs: {destination}")
    else:
        shutil.copy2(source_image, destination)
    return {
        **source_row,
        **plan_row,
        "image_path": str(destination),
        "reused_from": str(source_image),
        "source_run_id": source_row.get("run_id"),
    }


def prepare(root: Path, output: Path) -> None:
    model_ids = [
        line.strip()
        for line in (root / "data/stylus_sd15_anyrank_train1000_selected_ids.txt").read_text().splitlines()
        if line.strip()
    ]
    if len(model_ids) != 1000 or len(set(model_ids)) != 1000:
        raise ValueError("expected 1,000 unique training LoRA IDs")
    checkpoint = root / "checkpoints/dreamshaper_8.safetensors"
    if sha256_file(checkpoint) != BASE_SHA256:
        raise ValueError("DreamShaper 8 checkpoint differs")
    prompts_path = root / "data/gptoss120b_prompts_all2000_v1p2.jsonl"
    prompts = {str(row["model_id"]): row for row in read_jsonl(prompts_path)}
    metadata_path = root / "data/stylusdocsv2_sd15_anyrank_layer264_valid_metadata_2000.jsonl"
    metadata = {str(row["model_id"]): row for row in read_jsonl(metadata_path)}
    if not set(model_ids) <= set(prompts) or not set(model_ids) <= set(metadata):
        raise ValueError("prompt or metadata coverage is incomplete")
    lora_hashes = validate_loras(root, model_ids)

    design_ids = set(
        line.strip()
        for line in (root / "data/txt2img_seedstudy100_dreamshaper8/selected_ids.txt").read_text().splitlines()
        if line.strip()
    )
    if len(design_ids) != 100 or not design_ids <= set(model_ids):
        raise ValueError("the previous design set is not a 100-ID subset of training IDs")
    output.mkdir(parents=True, exist_ok=True)
    selection = [
        {
            "train_index": index,
            "model_id": model_id,
            "role": "train",
            "previous_design_set": model_id in design_ids,
            "lora_sha256": lora_hashes[model_id],
        }
        for index, model_id in enumerate(model_ids)
    ]
    write_jsonl(output / "selection.jsonl", selection)
    (output / "selected_ids.txt").write_text("\n".join(model_ids) + "\n")
    write_jsonl(output / "metadata.jsonl", [metadata[model_id] for model_id in model_ids])

    plan = []
    for train_index, model_id in enumerate(model_ids):
        prompt_row = prompts[model_id]
        recommended_weight = float(prompt_row["recommended_weight"])
        if not math.isfinite(recommended_weight) or recommended_weight <= 0:
            raise ValueError(f"invalid recommended weight: {model_id}")
        selected_trigger = normalize_prompt(str(prompt_row.get("selected_trigger") or ""))
        for prompt_type in PROMPT_TYPES:
            raw = str(prompt_row["prompts"][prompt_type])
            prompt = normalize_prompt(raw)
            if not prompt:
                raise ValueError(f"empty prompt: {model_id}/{prompt_type}")
            if prompt_row.get("trigger_type") == "explicit_trigger" and selected_trigger.casefold() not in prompt.casefold():
                raise ValueError(f"selected trigger missing: {model_id}/{prompt_type}")
            for seed in SEEDS:
                for scale in SCALES:
                    plan.append(
                        {
                            "schema_version": "train1000-generation-plan-v1",
                            "generation_id": f"{model_id}__{prompt_type}__seed{seed}__scale{scale_label(scale)}",
                            "train_index": train_index,
                            "model_id": model_id,
                            "title": prompt_row.get("title"),
                            "trigger_type": prompt_row.get("trigger_type", "unknown"),
                            "prompt_type": prompt_type,
                            "prompt_raw": raw,
                            "prompt": prompt,
                            "scale": scale,
                            "seed": seed,
                            "recommended_weight": recommended_weight,
                            "relative_scale": scale / recommended_weight,
                            "lora_path": f"data/stylus_sd15_anyrank_train1000_loras/{model_id}.safetensors",
                            "lora_sha256": lora_hashes[model_id],
                            "image_relpath": f"images/{model_id}/{prompt_type}/seed_{seed}/scale_{scale_label(scale)}.png",
                            "evaluation_scales": list(SCALES),
                            "split": "train",
                        }
                    )
    if len(plan) != 60000 or len({row["generation_id"] for row in plan}) != 60000:
        raise AssertionError("generation plan is not 60,000 unique conditions")
    plan_path = output / "generation_plan.jsonl"
    if plan_path.exists() and read_jsonl(plan_path) != plan:
        raise ValueError("existing generation plan differs; use a new output directory")
    write_jsonl(plan_path, plan)
    for shard in range(SHARD_COUNT):
        shard_ids = set(model_ids[shard::SHARD_COUNT])
        write_jsonl(output / f"shards/plan_{shard}.jsonl", [row for row in plan if row["model_id"] in shard_ids])

    source = root / "data/txt2img_seedstudy100_dreamshaper8"
    validate_reuse_source(source)
    reusable = {
        str(row["generation_id"]): row
        for row in read_jsonl(source / "generation_results.jsonl")
        if row.get("generation_status") == "success"
    }
    reused = 0
    for shard in range(SHARD_COUNT):
        shard_plan = read_jsonl(output / f"shards/plan_{shard}.jsonl")
        result_path = output / f"shards/results_{shard}.jsonl"
        existing = read_jsonl(result_path) if result_path.exists() else []
        successful = {str(row["generation_id"]): row for row in existing if row.get("generation_status") == "success"}
        for row in shard_plan:
            generation_id = str(row["generation_id"])
            if generation_id in reusable:
                reused_row = copy_reused(source, reusable[generation_id], output, row)
                if generation_id not in successful:
                    existing.append(reused_row)
                reused += 1
        write_jsonl(result_path, existing)
    if reused != 6000:
        raise ValueError(f"expected to reuse 6,000 images, found {reused}")

    experiment = {
        "schema_version": "train1000-dreamshaper8-s3-scale5-v1",
        "purpose": "training images for LoRA scale-response curve prediction",
        "split": "train",
        "lora_count": 1000,
        "previous_design_lora_count": 100,
        "prompt_types": list(PROMPT_TYPES),
        "scales": list(SCALES),
        "seeds": list(SEEDS),
        "image_count": len(plan),
        "reused_images": reused,
        "new_images": len(plan) - reused,
        "base_model": "DreamShaper 8",
        "base_model_sha256": BASE_SHA256,
        "selected_ids_sha256": sha256_file(output / "selected_ids.txt"),
        "selection_sha256": sha256_file(output / "selection.jsonl"),
        "plan_sha256": sha256_file(plan_path),
        "prompt_source_sha256": sha256_file(prompts_path),
        "metadata_source_sha256": sha256_file(metadata_path),
        "download_manifest_sha256": sha256_file(root / "data/stylus_sd15_anyrank_train1000_download_manifest.jsonl"),
    }
    (output / "experiment.json").write_text(json.dumps(experiment, indent=2) + "\n")
    print(json.dumps(experiment), flush=True)


def finalize(output: Path) -> None:
    plan = read_jsonl(output / "generation_plan.jsonl")
    expected = {str(row["generation_id"]): row for row in plan}
    latest = {}
    result_paths = sorted((output / "shards").glob("results_*.jsonl"))
    if not result_paths:
        raise ValueError("no shard result files found")
    for result_path in result_paths:
        for row in read_jsonl(result_path):
            latest[str(row["generation_id"])] = row
    if set(latest) != set(expected):
        raise ValueError(f"result IDs differ: missing={len(set(expected)-set(latest))}, unexpected={len(set(latest)-set(expected))}")
    seed_hashes: dict[int, set[str]] = defaultdict(set)
    reused = 0
    for generation_id, row in latest.items():
        if row.get("generation_status") != "success":
            raise ValueError(f"generation failed: {generation_id}")
        reference = expected[generation_id]
        for key in ("model_id", "prompt_type", "prompt", "seed", "scale", "image_relpath", "lora_sha256"):
            if row[key] != reference[key]:
                raise ValueError(f"result/plan mismatch: {generation_id}.{key}")
        image = output / row["image_relpath"]
        if sha256_file(image) != row["image_sha256"]:
            raise ValueError(f"image hash mismatch: {generation_id}")
        seed_hashes[int(row["seed"])].add(str(row["latent_sha256"]))
        reused += int(bool(row.get("reused_from")))
    if set(seed_hashes) != set(SEEDS) or any(len(hashes) != 1 for hashes in seed_hashes.values()):
        raise ValueError("initial noise is not fixed within each seed")
    if len({next(iter(hashes)) for hashes in seed_hashes.values()}) != len(SEEDS):
        raise ValueError("different seeds have duplicate initial-noise hashes")
    ordered = [latest[str(row["generation_id"])] for row in plan]
    write_jsonl(output / "generation_results.jsonl", ordered)
    summary = {
        "schema_version": "train1000-generation-summary-v1",
        "planned_images": len(plan),
        "successful_images": len(ordered),
        "failed_images": 0,
        "reused_images": reused,
        "new_images": len(ordered) - reused,
        "image_hashes_verified": True,
        "fixed_initial_noise_within_seed": True,
        "results_sha256": sha256_file(output / "generation_results.jsonl"),
    }
    (output / "generation_summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary), flush=True)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--finalize", action="store_true")
    args = parser.parse_args()
    root = args.root.resolve()
    output = (args.output or root / f"data/{OUTPUT_NAME}").resolve()
    finalize(output) if args.finalize else prepare(root, output)


if __name__ == "__main__":
    main()
