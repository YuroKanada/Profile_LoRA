#!/usr/bin/env python3
"""Freeze a disjoint, deterministic candidate order for the 300-LoRA test set."""
from __future__ import annotations

import argparse
import hashlib
import json
import random
from pathlib import Path


KNOWN_EXCLUSIONS = {
    "360686": "fp16 generation produced non-finite denoised latents",
    "119789": "downloaded file is not a 264-layer LoRA adapter",
    "11318": "source download URL returns HTTP 404",
}


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def read_ids(path: Path) -> list[str]:
    return [line.strip() for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--all-ids", type=Path, required=True)
    parser.add_argument("--train-ids", type=Path, required=True)
    parser.add_argument("--metadata", type=Path, required=True)
    parser.add_argument("--prompts", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=20260918)
    parser.add_argument("--exclude-ids", type=Path, action="append", default=[])
    parser.add_argument("--reserve-target", type=int, default=320)
    parser.add_argument("--final-target", type=int, default=300)
    parser.add_argument("--role", default="held-out evaluation/test candidates")
    args = parser.parse_args()

    all_ids = read_ids(args.all_ids)
    train_ids = read_ids(args.train_ids)
    if len(all_ids) != 2000 or len(set(all_ids)) != 2000:
        raise ValueError("the validated source must contain 2,000 unique IDs")
    if len(train_ids) != 1000 or len(set(train_ids)) != 1000:
        raise ValueError("the training split must contain 1,000 unique IDs")
    if not set(train_ids) <= set(all_ids):
        raise ValueError("training IDs are not a subset of the 2,000-ID source")

    metadata_rows = [json.loads(line) for line in args.metadata.read_text(encoding="utf-8").splitlines() if line.strip()]
    prompt_rows = [json.loads(line) for line in args.prompts.read_text(encoding="utf-8").splitlines() if line.strip()]
    metadata = {str(row["model_id"]): row for row in metadata_rows}
    prompts = {str(row["model_id"]): row for row in prompt_rows}
    if len(metadata) != 2000 or len(prompts) != 2000:
        raise ValueError("metadata and prompt files must each cover 2,000 unique IDs")
    missing = set(all_ids) - (set(metadata) & set(prompts))
    if missing:
        raise ValueError(f"metadata/prompt coverage is missing {len(missing)} IDs")

    extra_excluded: set[str] = set()
    for path in args.exclude_ids:
        extra_excluded.update(read_ids(path))
    forbidden = set(train_ids) | extra_excluded
    eligible = [
        model_id for model_id in all_ids
        if model_id not in forbidden and model_id not in KNOWN_EXCLUSIONS
    ]
    if len(eligible) < args.reserve_target:
        raise ValueError(
            f"only {len(eligible)} eligible IDs remain for reserve target {args.reserve_target}"
        )
    random.Random(args.seed).shuffle(eligible)

    args.output_dir.mkdir(parents=True, exist_ok=True)
    ids_path = args.output_dir / "candidate_order_ids.txt"
    metadata_path = args.output_dir / "candidate_order_metadata.jsonl"
    prompts_path = args.output_dir / "candidate_order_prompts.jsonl"
    exclusions_path = args.output_dir / "known_exclusions.jsonl"
    ids_path.write_text("\n".join(eligible) + "\n", encoding="utf-8")
    metadata_path.write_text(
        "".join(json.dumps(metadata[model_id], ensure_ascii=False, sort_keys=True) + "\n" for model_id in eligible),
        encoding="utf-8",
    )
    prompts_path.write_text(
        "".join(json.dumps(prompts[model_id], ensure_ascii=False, sort_keys=True) + "\n" for model_id in eligible),
        encoding="utf-8",
    )
    exclusions_path.write_text(
        "".join(
            json.dumps({"model_id": model_id, "reason": reason}, sort_keys=True) + "\n"
            for model_id, reason in sorted(KNOWN_EXCLUSIONS.items())
        ),
        encoding="utf-8",
    )

    config = {
        "schema_version": "eval300-candidate-order-v1",
        "role": args.role,
        "selection_seed": args.seed,
        "all_id_count": len(all_ids),
        "train_id_count": len(train_ids),
        "eligible_candidate_count": len(eligible),
        "reserve_target": args.reserve_target,
        "final_target": args.final_target,
        "train_candidate_overlap": len(set(train_ids) & set(eligible)),
        "extra_excluded_id_count": len(extra_excluded),
        "extra_excluded_candidate_overlap": len(extra_excluded & set(eligible)),
        "known_exclusions": KNOWN_EXCLUSIONS,
        "source_sha256": {
            "all_ids": sha256_file(args.all_ids),
            "train_ids": sha256_file(args.train_ids),
            "exclude_ids": {
                str(path): sha256_file(path) for path in args.exclude_ids
            },
            "metadata": sha256_file(args.metadata),
            "prompts": sha256_file(args.prompts),
        },
        "output_sha256": {
            "candidate_order_ids": sha256_file(ids_path),
            "candidate_order_metadata": sha256_file(metadata_path),
            "candidate_order_prompts": sha256_file(prompts_path),
            "known_exclusions": sha256_file(exclusions_path),
        },
    }
    (args.output_dir / "candidate_config.json").write_text(
        json.dumps(config, ensure_ascii=False, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    print(json.dumps(config, ensure_ascii=False, sort_keys=True))


if __name__ == "__main__":
    main()
