#!/usr/bin/env python3
"""Prepare a reproducible 100-LoRA, 10-seed, 9-scale DreamShaper study."""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import shutil
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
from safetensors import safe_open

from pilot_scoring_common import read_jsonl, sha256_file
from prepare_txt2img_pilot50 import infer_kind, normalize_prompt, scale_label, write_jsonl

OUTPUT_NAME = "txt2img_seedstudy100_dreamshaper8"
PROMPT_TYPES = ("minimal", "core", "context_1", "context_2")
SCALES = tuple(i / 5 for i in range(9))
BASE_SEEDS = (42, 123, 456)
EXTRA_SEEDS = tuple(
    int.from_bytes(hashlib.sha256(f"seedstudy100-v1:{i}".encode()).digest()[:4], "little")
    for i in range(7)
)
SEEDS = BASE_SEEDS + EXTRA_SEEDS
KIND_QUOTAS = {
    "character": 50,
    "style": 14,
    "clothing": 12,
    "environment": 8,
    "creature": 6,
    "object": 6,
    "other": 4,
}
BASE_SHA256 = "879db523c30d3b9017143d56705015e15a2cb5628762c11d086fed9538abd7fd"
NEGATIVE_PROMPT = (
    "worst quality, low quality, blurry, jpeg artifacts, watermark, signature, "
    "text, cropped, deformed, bad anatomy, bad proportions, extra limbs, extra fingers"
)


def stable_key(text: str) -> str:
    return hashlib.sha256(f"seedstudy100-selection-v1:{text}".encode()).hexdigest()


def quantile_bins(values: dict[str, float], count: int = 4) -> dict[str, int]:
    ids = sorted(values)
    order = sorted(ids, key=lambda model_id: (values[model_id], stable_key(model_id)))
    return {model_id: min(count - 1, index * count // len(order)) for index, model_id in enumerate(order)}


def pca_distance_by_model(score_dir: Path, expected_ids: list[str]) -> dict[str, float]:
    total = np.zeros(len(expected_ids), dtype=np.float64)
    expected = np.asarray(expected_ids)
    files = sorted(score_dir.glob("*.npz"))
    if len(files) != 264:
        raise ValueError(f"expected 264 PCA score files, found {len(files)}")
    for path in files:
        with np.load(path) as values:
            ids = values["model_ids"].astype(str)
            if not np.array_equal(ids, expected):
                raise ValueError(f"PCA model order differs: {path}")
            vectors = values["vectors"]
            total += np.einsum("ij,ij->i", vectors, vectors, dtype=np.float64)
    return {model_id: float(math.sqrt(value)) for model_id, value in zip(expected_ids, total)}


def rank_features(root: Path, model_ids: list[str], category_json: Path) -> dict[str, dict]:
    report = json.loads((root / "data/stylus_sd15_anyrank_train1000_rank_distribution.json").read_text())
    mixed = {str(row["model_id"]): row["rank_counts"] for row in report["mixed_rank_models"]}
    first_category = json.loads(category_json.read_text(encoding="utf-8"))[0]
    result = {}
    for model_id in model_ids:
        path = root / f"data/stylus_sd15_anyrank_train1000_loras/{model_id}.safetensors"
        if model_id in mixed:
            counts = {int(rank): int(count) for rank, count in mixed[model_id].items()}
            dominant = sorted(counts.items(), key=lambda item: (-item[1], item[0]))[0][0]
            is_mixed = True
        else:
            with safe_open(path, framework="pt", device="cpu") as handle:
                dominant = int(handle.get_slice(first_category + "lora_down.weight").get_shape()[0])
            is_mixed = False
        if is_mixed:
            bucket = "mixed"
        elif dominant <= 8:
            bucket = "rank_le_8"
        elif dominant <= 16:
            bucket = "rank_9_16"
        elif dominant <= 32:
            bucket = "rank_17_32"
        elif dominant <= 64:
            bucket = "rank_33_64"
        else:
            bucket = "rank_ge_65"
        result[model_id] = {"dominant_rank": dominant, "mixed_rank": is_mixed, "rank_bucket": bucket}
    return result


def choose_additional(rows: dict[str, dict], forced: list[str], quotas: dict[str, int]) -> list[str]:
    selected = list(forced)
    selected_set = set(selected)
    counts: dict[str, Counter] = defaultdict(Counter)
    features = ("trigger_type", "rank_bucket", "weight_bin", "pca_bin")
    for model_id in selected:
        kind = rows[model_id]["kind"]
        for feature in features:
            counts[kind][f"{feature}:{rows[model_id][feature]}"] += 1
    forced_counts = Counter(rows[model_id]["kind"] for model_id in forced)
    for kind, target in quotas.items():
        needed = target - forced_counts[kind]
        candidates = [model_id for model_id, row in rows.items() if row["kind"] == kind and model_id not in selected_set]
        for _ in range(needed):
            if not candidates:
                raise ValueError(f"not enough candidates for kind={kind}")
            def score(model_id: str):
                row = rows[model_id]
                diversity = sum(1.0 / (1 + counts[kind][f"{feature}:{row[feature]}"]) for feature in features)
                return (-diversity, stable_key(model_id))
            chosen = min(candidates, key=score)
            candidates.remove(chosen)
            selected.append(chosen)
            selected_set.add(chosen)
            for feature in features:
                counts[kind][f"{feature}:{rows[chosen][feature]}"] += 1
    return selected


def copy_reused(source_root: Path, source_row: dict, output: Path, plan_row: dict) -> dict:
    for key in ("model_id", "prompt_type", "prompt", "seed", "scale", "lora_sha256"):
        if source_row[key] != plan_row[key]:
            raise ValueError(f"reuse mismatch {plan_row['generation_id']}.{key}")
    source = source_root / source_row["image_relpath"]
    if sha256_file(source) != source_row["image_sha256"]:
        raise ValueError(f"reuse source hash mismatch: {source}")
    destination = output / plan_row["image_relpath"]
    destination.parent.mkdir(parents=True, exist_ok=True)
    if destination.exists():
        if sha256_file(destination) != source_row["image_sha256"]:
            raise ValueError(f"existing destination differs: {destination}")
    else:
        shutil.copy2(source, destination)
    return {
        **source_row,
        **plan_row,
        "image_path": str(destination),
        "reused_from": str(source),
        "source_run_id": source_row.get("run_id"),
    }


def validate_reuse_source(source_root: Path) -> None:
    configs = {}
    for path in (source_root / "run_configs").glob("run_*.json"):
        row = json.loads(path.read_text())
        configs[str(row["run_id"])] = row
    if not configs:
        raise ValueError(f"reuse source has no run configs: {source_root}")
    expected_config = {
        "base_model_sha256": BASE_SHA256,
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
    expected_result = {key: value for key, value in expected_config.items() if key != "base_model_sha256"}
    experiment_path = source_root / "experiment.json"
    if experiment_path.exists():
        experiment = json.loads(experiment_path.read_text())
        if experiment.get("base_model_sha256") != BASE_SHA256:
            raise ValueError(f"reuse source base model differs: {source_root}")
    results = read_jsonl(source_root / "generation_results.jsonl")
    used_run_ids = {str(row["run_id"]) for row in results if row.get("generation_status") == "success"}
    for row in results:
        if row.get("generation_status") != "success":
            continue
        for key, value in expected_result.items():
            if row.get(key) != value:
                raise ValueError(f"reuse result setting differs: {source_root}/{row['generation_id']}.{key}")
    for run_id in used_run_ids & set(configs):
        config = configs[run_id]
        for key, value in expected_config.items():
            if config.get(key) != value:
                raise ValueError(f"reuse source setting differs: {source_root}/run_{run_id}.{key}")


def finalize(output: Path) -> None:
    plan = read_jsonl(output / "generation_plan.jsonl")
    expected = {row["generation_id"]: row for row in plan}
    latest = {}
    for shard in range(2):
        for row in read_jsonl(output / f"shards/results_{shard}.jsonl"):
            latest[row["generation_id"]] = row
    if set(latest) != set(expected):
        raise ValueError(f"result IDs differ: missing={len(set(expected)-set(latest))}, unexpected={len(set(latest)-set(expected))}")
    seed_hashes = defaultdict(set)
    for generation_id, row in latest.items():
        if row.get("generation_status") != "success":
            raise ValueError(f"generation failed: {generation_id}")
        for key in ("model_id", "prompt_type", "prompt", "seed", "scale", "image_relpath", "lora_sha256"):
            if row[key] != expected[generation_id][key]:
                raise ValueError(f"result/plan mismatch {generation_id}.{key}")
        if sha256_file(output / row["image_relpath"]) != row["image_sha256"]:
            raise ValueError(f"image hash mismatch: {generation_id}")
        seed_hashes[int(row["seed"])].add(row["latent_sha256"])
    if set(seed_hashes) != set(SEEDS) or any(len(values) != 1 for values in seed_hashes.values()):
        raise ValueError("initial noise is not fixed within every seed")
    if len({next(iter(values)) for values in seed_hashes.values()}) != len(SEEDS):
        raise ValueError("different seeds produced duplicate initial-noise hashes")
    write_jsonl(output / "generation_results.jsonl", [latest[row["generation_id"]] for row in plan])
    summary = {
        "schema_version": "seedstudy100-generation-summary-v1",
        "planned_images": len(plan),
        "successful_images": len(latest),
        "failed_images": 0,
        "image_hashes_verified": True,
        "fixed_initial_noise_within_seed": True,
        "results_sha256": sha256_file(output / "generation_results.jsonl"),
    }
    (output / "generation_summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary), flush=True)


def prepare(root: Path, output: Path, category_json: Path) -> None:
    ids = [line.strip() for line in (root / "data/stylus_sd15_anyrank_train1000_selected_ids.txt").read_text().splitlines() if line.strip()]
    if len(ids) != 1000 or len(set(ids)) != 1000:
        raise ValueError("expected 1,000 unique candidate IDs")
    prompts = {str(row["model_id"]): row for row in read_jsonl(root / "data/gptoss120b_prompts_all2000_v1p2.jsonl")}
    metadata_path = root / "data/stylusdocsv2_sd15_anyrank_layer264_valid_metadata_2000.jsonl"
    metadata = {str(row["model_id"]): row for row in read_jsonl(metadata_path)}
    forced_rows = read_jsonl(root / "data/txt2img_pilot50_sd15/pilot50_selection.jsonl")
    forced = [str(row["model_id"]) for row in forced_rows]
    if len(forced) != 50 or not set(forced) <= set(ids):
        raise ValueError("the existing pilot50 is not a 50-ID subset of candidates")
    if sha256_file(root / "checkpoints/dreamshaper_8.safetensors") != BASE_SHA256:
        raise ValueError("DreamShaper checkpoint differs")
    pca_distance = pca_distance_by_model(root / "data/stylus_sd15_anyrank_train1000_pca512/scores", ids)
    ranks = rank_features(root, ids, category_json)
    weight = {model_id: float(prompts[model_id]["recommended_weight"]) for model_id in ids}
    invalid_weights = {model_id: value for model_id, value in weight.items() if not math.isfinite(value) or value <= 0}
    if invalid_weights:
        raise ValueError(f"recommended weights must be finite and positive: {invalid_weights}")
    weight_bins = quantile_bins(weight)
    pca_bins = quantile_bins(pca_distance)
    rows = {}
    for model_id in ids:
        row = {
            "model_id": model_id,
            "title": prompts[model_id].get("title"),
            "kind": infer_kind(metadata[model_id]),
            "trigger_type": prompts[model_id].get("trigger_type", "unknown"),
            "recommended_weight": weight[model_id],
            "weight_bin": weight_bins[model_id],
            "pca_distance": pca_distance[model_id],
            "pca_bin": pca_bins[model_id],
            **ranks[model_id],
        }
        rows[model_id] = row
    forced_kind = {str(row["model_id"]): row["kind"] for row in forced_rows}
    for model_id in forced:
        if rows[model_id]["kind"] != forced_kind[model_id]:
            raise ValueError(f"kind inference changed for existing pilot: {model_id}")
    selected = choose_additional(rows, forced, KIND_QUOTAS)
    if len(selected) != 100 or len(set(selected)) != 100:
        raise AssertionError("selection is not 100 unique LoRAs")
    for index, model_id in enumerate(selected):
        rows[model_id]["selection_index"] = index
        rows[model_id]["selection_reason"] = "existing_pilot50" if model_id in set(forced) else "coverage_balanced_addition"
        rows[model_id]["lora_sha256"] = sha256_file(root / f"data/stylus_sd15_anyrank_train1000_loras/{model_id}.safetensors")
    output.mkdir(parents=True, exist_ok=True)
    write_jsonl(output / "selection.jsonl", [rows[model_id] for model_id in selected])
    (output / "selected_ids.txt").write_text("\n".join(selected) + "\n")
    write_jsonl(output / "metadata.jsonl", [metadata[model_id] for model_id in selected])

    plan = []
    for index, model_id in enumerate(selected):
        prompt_row = prompts[model_id]
        selected_trigger = normalize_prompt(str(prompt_row.get("selected_trigger") or ""))
        for prompt_type in PROMPT_TYPES:
            raw = str(prompt_row["prompts"][prompt_type])
            prompt = normalize_prompt(raw)
            if not prompt:
                raise ValueError(f"empty prompt: {model_id}/{prompt_type}")
            if prompt_row.get("trigger_type") == "explicit_trigger" and selected_trigger.casefold() not in prompt.casefold():
                raise ValueError(f"trigger missing: {model_id}/{prompt_type}")
            for seed in SEEDS:
                for scale in SCALES:
                    plan.append({
                        "schema_version": "seedstudy100-plan-v1",
                        "generation_id": f"{model_id}__{prompt_type}__seed{seed}__scale{scale_label(scale)}",
                        "selection_index": index,
                        "model_id": model_id,
                        "title": prompt_row.get("title"),
                        "kind": rows[model_id]["kind"],
                        "trigger_type": prompt_row.get("trigger_type", "unknown"),
                        "prompt_type": prompt_type,
                        "prompt_raw": raw,
                        "prompt": prompt,
                        "scale": scale,
                        "seed": seed,
                        "recommended_weight": weight[model_id],
                        "relative_scale": scale / weight[model_id],
                        "lora_path": f"data/stylus_sd15_anyrank_train1000_loras/{model_id}.safetensors",
                        "lora_sha256": rows[model_id]["lora_sha256"],
                        "image_relpath": f"images/{model_id}/{prompt_type}/seed_{seed}/scale_{scale_label(scale)}.png",
                        "evaluation_scales": list(SCALES),
                    })
    if len(plan) != 36000 or len({row["generation_id"] for row in plan}) != 36000:
        raise AssertionError("plan is not 36,000 unique conditions")
    if (output / "generation_plan.jsonl").exists() and read_jsonl(output / "generation_plan.jsonl") != plan:
        raise ValueError("existing plan differs; use a new output directory")
    write_jsonl(output / "generation_plan.jsonl", plan)
    for shard in range(2):
        shard_ids = set(selected[shard::2])
        write_jsonl(output / f"shards/plan_{shard}.jsonl", [row for row in plan if row["model_id"] in shard_ids])

    source_roots = [
        root / "data/txt2img_seedcheck5_dreamshaper8",
        root / "data/txt2img_pilot50_dreamshaper8",
    ]
    reusable = {}
    for source_root in source_roots:
        validate_reuse_source(source_root)
        for source_row in read_jsonl(source_root / "generation_results.jsonl"):
            if source_row.get("generation_status") == "success":
                reusable.setdefault(source_row["generation_id"], (source_root, source_row))
    reused = 0
    for shard in range(2):
        shard_plan = read_jsonl(output / f"shards/plan_{shard}.jsonl")
        result_path = output / f"shards/results_{shard}.jsonl"
        existing = read_jsonl(result_path) if result_path.exists() else []
        existing_ids = {row["generation_id"] for row in existing if row.get("generation_status") == "success"}
        for row in shard_plan:
            if row["generation_id"] in reusable:
                source_root, source_row = reusable[row["generation_id"]]
                reused_row = copy_reused(source_root, source_row, output, row)
                if row["generation_id"] not in existing_ids:
                    existing.append(reused_row)
                reused += 1
        write_jsonl(result_path, existing)

    selected_rows = [rows[model_id] for model_id in selected]
    summary = {
        "schema_version": "seedstudy100-v1",
        "purpose": "design set for seed-count and scale-grid reliability analysis; excluded from final test",
        "selection": "coverage-balanced; existing pilot50 retained and 50 deterministic additions chosen across kind, trigger type, rank, recommended weight, and PCA-space distance",
        "candidate_count": 1000,
        "lora_count": 100,
        "existing_pilot_loras": 50,
        "added_loras": 50,
        "prompt_types": list(PROMPT_TYPES),
        "scales": list(SCALES),
        "seeds": list(SEEDS),
        "image_count": len(plan),
        "reused_images": reused,
        "new_images": len(plan) - reused,
        "kind_counts": dict(sorted(Counter(row["kind"] for row in selected_rows).items())),
        "trigger_type_counts": dict(sorted(Counter(row["trigger_type"] for row in selected_rows).items())),
        "rank_bucket_counts": dict(sorted(Counter(row["rank_bucket"] for row in selected_rows).items())),
        "dominant_rank_counts": {str(key): value for key, value in sorted(Counter(row["dominant_rank"] for row in selected_rows).items())},
        "recommended_weight_min": min(row["recommended_weight"] for row in selected_rows),
        "recommended_weight_max": max(row["recommended_weight"] for row in selected_rows),
        "base_model": "DreamShaper 8",
        "base_model_sha256": BASE_SHA256,
        "selection_sha256": sha256_file(output / "selection.jsonl"),
        "plan_sha256": sha256_file(output / "generation_plan.jsonl"),
        "metadata_sha256": sha256_file(metadata_path),
    }
    (output / "experiment.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n")
    print(json.dumps(summary, ensure_ascii=False), flush=True)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument(
        "--category-json",
        type=Path,
        default=Path(__file__).resolve().parents[2] / "configs/category_order264.json",
    )
    parser.add_argument("--output", type=Path)
    parser.add_argument("--finalize", action="store_true")
    args = parser.parse_args()
    root = args.root.resolve()
    output = (args.output or root / f"data/{OUTPUT_NAME}").resolve()
    finalize(output) if args.finalize else prepare(root, output, args.category_json)


if __name__ == "__main__":
    main()
