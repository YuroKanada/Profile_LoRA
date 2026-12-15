#!/usr/bin/env python3
"""Prepare, screen, select, and validate a held-out LoRA generation set."""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import torch
from safetensors import safe_open


PROMPT_TYPES = ("minimal", "core", "context_1", "context_2")
SCALES = (0.0, 0.4, 0.8, 1.2, 1.6)
SEEDS = (1198203812, 2809303199, 4047181005, 1033692107, 3743313549)
SMOKE_SEED = SEEDS[0]
BASE_SHA256 = "879db523c30d3b9017143d56705015e15a2cb5628762c11d086fed9538abd7fd"


def read_jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def write_jsonl(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(
        "".join(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n" for row in rows),
        encoding="utf-8",
    )
    os.replace(temporary, path)


def read_ids(path: Path) -> list[str]:
    return [line.strip() for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def normalize_prompt(value: str) -> str:
    return " ".join(value.replace("\u00a0", " ").replace("\u3000", " ").split())


def scale_label(value: float) -> str:
    return f"{value:.1f}".replace(".", "p")


def latest_download_hashes(path: Path) -> dict[str, str]:
    latest: dict[str, dict] = {}
    for row in read_jsonl(path):
        latest[str(row["model_id"])] = row
    return {
        model_id: str(row["sha256"])
        for model_id, row in latest.items()
        if row.get("status") in {"success", "verified_existing"} and row.get("sha256")
    }


def scan_finite(path: Path) -> dict:
    tensor_count = 0
    value_count = 0
    max_abs = 0.0
    with safe_open(path, framework="pt", device="cpu") as handle:
        for key in handle.keys():
            array = handle.get_tensor(key)
            tensor_count += 1
            value_count += int(array.numel())
            if not bool(torch.isfinite(array).all()):
                raise FloatingPointError(f"non-finite tensor: {key}")
            if array.numel():
                max_abs = max(max_abs, float(array.abs().max().item()))
    return {"tensor_count": tensor_count, "value_count": value_count, "max_abs": max_abs}


def make_plan_row(
    model_id: str,
    evaluation_index: int,
    prompt_row: dict,
    prompt_type: str,
    seed: int,
    scale: float,
    lora_hash: str,
    schema: str,
    lora_rel_dir: str,
) -> dict:
    raw = str(prompt_row["prompts"][prompt_type])
    prompt = normalize_prompt(raw)
    if not prompt:
        raise ValueError(f"empty prompt: {model_id}/{prompt_type}")
    selected_trigger = normalize_prompt(str(prompt_row.get("selected_trigger") or ""))
    if prompt_row.get("trigger_type") == "explicit_trigger" and selected_trigger.casefold() not in prompt.casefold():
        raise ValueError(f"selected trigger missing: {model_id}/{prompt_type}")
    recommended_weight = float(prompt_row["recommended_weight"])
    if not math.isfinite(recommended_weight) or recommended_weight <= 0:
        raise ValueError(f"invalid recommended weight: {model_id}")
    return {
        "schema_version": schema,
        "generation_id": f"{model_id}__{prompt_type}__seed{seed}__scale{scale_label(scale)}",
        "evaluation_index": evaluation_index,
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
        "lora_path": f"{lora_rel_dir}/{model_id}.safetensors",
        "lora_sha256": lora_hash,
        "image_relpath": f"images/{model_id}/{prompt_type}/seed_{seed}/scale_{scale_label(scale)}.png",
        "evaluation_scales": list(SCALES),
        "split": "test",
    }


def load_forbidden(root: Path, paths: list[Path]) -> set[str]:
    forbidden = set(read_ids(root / "data/stylus_sd15_anyrank_train1000_revised_ids.txt"))
    for path in paths:
        forbidden.update(read_ids(path))
    return forbidden


def prepare_smoke(
    root: Path,
    exp: Path,
    candidate_count: int,
    target_count: int,
    forbidden_paths: list[Path],
) -> None:
    ids = read_ids(exp / "downloaded_candidate_ids.txt")
    forbidden = load_forbidden(root, forbidden_paths)
    if len(ids) != candidate_count or len(set(ids)) != candidate_count:
        raise ValueError(
            f"expected {candidate_count} unique downloaded candidates, found {len(ids)}"
        )
    if set(ids) & forbidden:
        raise ValueError("evaluation candidates overlap a forbidden split")
    hashes = latest_download_hashes(exp / "download_manifest.jsonl")
    prompts = {str(row["model_id"]): row for row in read_jsonl(root / "data/gptoss120b_prompts_all2000_v1p2.jsonl")}
    metadata = {str(row["model_id"]): row for row in read_jsonl(root / "data/stylusdocsv2_sd15_anyrank_layer264_valid_metadata_2000.jsonl")}
    if not set(ids) <= set(hashes) or not set(ids) <= set(prompts) or not set(ids) <= set(metadata):
        raise ValueError("candidate hash/prompt/metadata coverage is incomplete")
    if sha256_file(root / "checkpoints/dreamshaper_8.safetensors") != BASE_SHA256:
        raise ValueError("DreamShaper 8 checkpoint hash differs")

    eligible = []
    preflight = []
    for index, model_id in enumerate(ids):
        path = exp / f"loras/{model_id}.safetensors"
        row = {"candidate_index": index, "model_id": model_id, "lora_sha256": hashes[model_id]}
        try:
            if sha256_file(path) != hashes[model_id]:
                raise ValueError("download hash mismatch")
            row.update(scan_finite(path))
            row["status"] = "success"
            eligible.append(model_id)
        except Exception as error:
            row.update({"status": "rejected", "reason": repr(error)})
        preflight.append(row)
        if (index + 1) % 20 == 0:
            print(f"preflight {index + 1}/{len(ids)} eligible={len(eligible)}", flush=True)
    write_jsonl(exp / "preflight.jsonl", preflight)
    if len(eligible) < target_count:
        raise ValueError(
            f"fewer than {target_count} finite candidates remain: {len(eligible)}"
        )
    (exp / "preflight_eligible_ids.txt").write_text("\n".join(eligible) + "\n", encoding="utf-8")
    write_jsonl(exp / "candidate_metadata.jsonl", [metadata[model_id] for model_id in eligible])

    plan = []
    lora_rel_dir = f"data/{exp.name}/loras"
    original_index = {model_id: index for index, model_id in enumerate(ids)}
    for model_id in eligible:
        for prompt_type in PROMPT_TYPES:
            for scale in SCALES:
                plan.append(make_plan_row(
                    model_id, original_index[model_id], prompts[model_id], prompt_type,
                    SMOKE_SEED, scale, hashes[model_id],
                    f"test{target_count}-smoke-plan-v1", lora_rel_dir,
                ))
    write_jsonl(exp / "smoke/generation_plan.jsonl", plan)
    for shard in range(2):
        shard_ids = {model_id for model_id in eligible if original_index[model_id] % 2 == shard}
        write_jsonl(exp / f"smoke/plan_{shard}.jsonl", [row for row in plan if row["model_id"] in shard_ids])
    summary = {
        "schema_version": f"test{target_count}-preflight-v1",
        "downloaded_candidates": len(ids),
        "finite_candidates": len(eligible),
        "rejected_candidates": len(ids) - len(eligible),
        "smoke_seed": SMOKE_SEED,
        "smoke_images": len(plan),
        "forbidden_overlap": 0,
        "preflight_sha256": sha256_file(exp / "preflight.jsonl"),
        "smoke_plan_sha256": sha256_file(exp / "smoke/generation_plan.jsonl"),
    }
    (exp / "preflight_summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary), flush=True)


def latest_results(paths: list[Path]) -> dict[str, dict]:
    latest: dict[str, dict] = {}
    for path in paths:
        for row in read_jsonl(path):
            latest[str(row["generation_id"])] = row
    return latest


def finalize_smoke(
    root: Path,
    exp: Path,
    target_count: int,
    forbidden_paths: list[Path],
) -> None:
    candidate_ids = read_ids(exp / "preflight_eligible_ids.txt")
    forbidden = load_forbidden(root, forbidden_paths)
    plan = read_jsonl(exp / "smoke/generation_plan.jsonl")
    plan_by_id = {str(row["generation_id"]): row for row in plan}
    results = latest_results([exp / "smoke/results_0.jsonl", exp / "smoke/results_1.jsonl"])
    by_model: dict[str, list[dict]] = defaultdict(list)
    for row in plan:
        by_model[str(row["model_id"])].append(row)
    screening = []
    passed = []
    for model_id in candidate_ids:
        expected_rows = by_model[model_id]
        failures = []
        for plan_row in expected_rows:
            generation_id = str(plan_row["generation_id"])
            result = results.get(generation_id)
            if result is None or result.get("generation_status") != "success":
                failures.append({"generation_id": generation_id, "error": None if result is None else result.get("error")})
                continue
            image = exp / str(result["image_relpath"])
            if not image.is_file() or sha256_file(image) != result.get("image_sha256"):
                failures.append({"generation_id": generation_id, "error": "missing image or hash mismatch"})
        passed_flag = len(expected_rows) == 20 and not failures
        screening.append({
            "model_id": model_id,
            "status": "passed" if passed_flag else "rejected",
            "expected_images": len(expected_rows),
            "failure_count": len(failures),
            "failures": failures,
        })
        if passed_flag:
            passed.append(model_id)
    write_jsonl(exp / "smoke/screening_results.jsonl", screening)
    if len(passed) < target_count:
        raise ValueError(
            f"only {len(passed)} candidates passed the one-seed smoke test"
        )
    selected = passed[:target_count]
    if set(selected) & forbidden:
        raise ValueError("selected evaluation IDs overlap a forbidden split")
    (exp / "selected_ids.txt").write_text("\n".join(selected) + "\n", encoding="utf-8")

    prompts = {str(row["model_id"]): row for row in read_jsonl(root / "data/gptoss120b_prompts_all2000_v1p2.jsonl")}
    metadata = {str(row["model_id"]): row for row in read_jsonl(root / "data/stylusdocsv2_sd15_anyrank_layer264_valid_metadata_2000.jsonl")}
    hashes = latest_download_hashes(exp / "download_manifest.jsonl")
    original_index = {
        model_id: index
        for index, model_id in enumerate(read_ids(exp / "downloaded_candidate_ids.txt"))
    }
    write_jsonl(exp / "metadata.jsonl", [metadata[model_id] for model_id in selected])
    selection = [{
        "evaluation_index": index,
        "model_id": model_id,
        "candidate_index": original_index[model_id],
        "role": "held-out test",
        "lora_sha256": hashes[model_id],
    } for index, model_id in enumerate(selected)]
    write_jsonl(exp / "selection.jsonl", selection)

    full_plan = []
    lora_rel_dir = f"data/{exp.name}/loras"
    for evaluation_index, model_id in enumerate(selected):
        for prompt_type in PROMPT_TYPES:
            for seed in SEEDS:
                for scale in SCALES:
                    full_plan.append(make_plan_row(
                        model_id, evaluation_index, prompts[model_id], prompt_type,
                        seed, scale, hashes[model_id],
                        f"test{target_count}-generation-plan-v1", lora_rel_dir,
                    ))
    expected_images = target_count * len(PROMPT_TYPES) * len(SEEDS) * len(SCALES)
    if (
        len(full_plan) != expected_images
        or len({row["generation_id"] for row in full_plan}) != expected_images
    ):
        raise AssertionError(
            f"final evaluation plan must contain {expected_images} unique rows"
        )
    write_jsonl(exp / "generation_plan.jsonl", full_plan)
    selected_set = set(selected)
    for shard in range(2):
        shard_ids = {model_id for model_id in selected if original_index[model_id] % 2 == shard}
        shard_plan = [row for row in full_plan if row["model_id"] in shard_ids]
        write_jsonl(exp / f"shards/plan_{shard}.jsonl", shard_plan)
        reusable = []
        for generation_id, row in results.items():
            if str(row.get("model_id")) in selected_set and int(row.get("seed")) == SMOKE_SEED and str(row.get("model_id")) in shard_ids:
                if generation_id in plan_by_id and row.get("generation_status") == "success":
                    reusable.append(row)
        write_jsonl(exp / f"shards/results_{shard}.jsonl", reusable)

    experiment = {
        "schema_version": f"test{target_count}-dreamshaper8-s5-scale5-v1",
        "purpose": "held-out evaluation of LoRA scale-response prediction",
        "split": "test",
        "lora_count": target_count,
        "forbidden_overlap": 0,
        "prompt_types": list(PROMPT_TYPES),
        "scales": list(SCALES),
        "seeds": list(SEEDS),
        "image_count": len(full_plan),
        "reused_smoke_images": target_count * len(PROMPT_TYPES) * len(SCALES),
        "new_images": len(full_plan) - target_count * len(PROMPT_TYPES) * len(SCALES),
        "base_model": "DreamShaper 8",
        "base_model_sha256": BASE_SHA256,
        "selected_ids_sha256": sha256_file(exp / "selected_ids.txt"),
        "plan_sha256": sha256_file(exp / "generation_plan.jsonl"),
        "selection_sha256": sha256_file(exp / "selection.jsonl"),
    }
    (exp / "experiment.json").write_text(json.dumps(experiment, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(experiment), flush=True)


def finalize_generation(exp: Path) -> None:
    plan = read_jsonl(exp / "generation_plan.jsonl")
    expected = {str(row["generation_id"]): row for row in plan}
    results = latest_results([exp / "shards/results_0.jsonl", exp / "shards/results_1.jsonl"])
    if set(results) != set(expected):
        raise ValueError(f"result coverage differs: missing={len(set(expected)-set(results))}, unexpected={len(set(results)-set(expected))}")
    latent_hashes: dict[int, set[str]] = defaultdict(set)
    for generation_id, reference in expected.items():
        row = results[generation_id]
        if row.get("generation_status") != "success":
            raise ValueError(f"failed generation: {generation_id}")
        for key in ("model_id", "prompt_type", "prompt", "seed", "scale", "image_relpath", "lora_sha256"):
            if row.get(key) != reference.get(key):
                raise ValueError(f"result/plan mismatch: {generation_id}.{key}")
        image = exp / str(row["image_relpath"])
        if not image.is_file() or sha256_file(image) != row.get("image_sha256"):
            raise ValueError(f"image hash mismatch: {generation_id}")
        latent_hashes[int(row["seed"])].add(str(row["latent_sha256"]))
    if set(latent_hashes) != set(SEEDS) or any(len(values) != 1 for values in latent_hashes.values()):
        raise ValueError("initial noise is not fixed within each seed")
    ordered = [results[str(row["generation_id"])] for row in plan]
    write_jsonl(exp / "generation_results.jsonl", ordered)
    summary = {
        "schema_version": "heldout-generation-summary-v1",
        "planned_images": len(plan),
        "successful_images": len(ordered),
        "failed_images": 0,
        "lora_count": len({str(row["model_id"]) for row in ordered}),
        "seed_count": len({int(row["seed"]) for row in ordered}),
        "image_hashes_verified": True,
        "fixed_initial_noise_within_seed": True,
        "results_sha256": sha256_file(exp / "generation_results.jsonl"),
    }
    (exp / "generation_summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary), flush=True)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("action", choices=("prepare-smoke", "finalize-smoke", "finalize-generation"))
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--experiment", type=Path, required=True)
    parser.add_argument("--candidate-count", type=int, required=True)
    parser.add_argument("--target-count", type=int, required=True)
    parser.add_argument("--forbidden-ids", type=Path, action="append", default=[])
    args = parser.parse_args()
    root = args.root.resolve()
    exp = args.experiment.resolve()
    if args.action == "prepare-smoke":
        prepare_smoke(
            root, exp, args.candidate_count, args.target_count, args.forbidden_ids
        )
    elif args.action == "finalize-smoke":
        finalize_smoke(root, exp, args.target_count, args.forbidden_ids)
    else:
        finalize_generation(exp)


if __name__ == "__main__":
    main()
