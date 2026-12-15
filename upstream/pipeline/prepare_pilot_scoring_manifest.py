#!/usr/bin/env python3
"""Validate pilot images and freeze a deterministic scoring manifest."""

from __future__ import annotations

import argparse
import json
import random
from collections import Counter
from pathlib import Path

from pilot_scoring_common import EXPECTED_SCALES, group_rows, read_jsonl, sha256_file


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--results", required=True)
    parser.add_argument("--metadata", required=True)
    parser.add_argument("--image-root", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--summary", required=True)
    parser.add_argument("--shuffle-seed", type=int, default=20260904)
    parser.add_argument("--verify-sha256", action="store_true")
    parser.add_argument("--exclude-model-id", action="append", default=[])
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    source_rows = read_jsonl(args.results)
    metadata = {str(row["model_id"]): row for row in read_jsonl(args.metadata)}
    image_root = Path(args.image_root).resolve()
    output = Path(args.output)

    rows = []
    seen = set()
    excluded_model_ids = {str(value) for value in args.exclude_model_id}
    excluded_image_count = 0
    for index, source in enumerate(source_rows):
        if str(source["model_id"]) in excluded_model_ids:
            excluded_image_count += 1
            continue
        if source.get("generation_status") != "success":
            raise ValueError(f"non-success generation: {source.get('generation_id')}")
        generation_id = str(source["generation_id"])
        if generation_id in seen:
            raise ValueError(f"duplicate generation_id: {generation_id}")
        seen.add(generation_id)
        model_id = str(source["model_id"])
        if model_id not in metadata:
            raise ValueError(f"metadata missing model_id={model_id}")
        path = image_root / source["image_relpath"]
        if not path.is_file():
            raise FileNotFoundError(path)
        if path.stat().st_size != int(source["file_size_bytes"]):
            raise ValueError(f"size mismatch: {path}")
        if args.verify_sha256 and sha256_file(path) != source["image_sha256"]:
            raise ValueError(f"sha256 mismatch: {path}")

        meta = metadata[model_id]
        row = dict(source)
        row["eval_index"] = index
        row["group_id"] = f"{model_id}__{source['prompt_type']}__seed{source['seed']}"
        row["llm_description"] = meta.get("llm_description", "")
        row["trigger_words"] = meta.get("trigger_words") or []
        row["metadata_title"] = meta.get("LoRA名") or meta.get("name") or source.get("title", "")
        rows.append(row)

    groups = group_rows(rows)
    labels = "ABCDEFGHIJKLMNOPQRSTUVWXYZ"
    for members in groups:
        if len(members) > len(labels):
            raise ValueError("too many images for blind labels")
        group_id = members[0]["group_id"]
        rng = random.Random(f"{args.shuffle_seed}:{group_id}")
        shuffled = members.copy()
        rng.shuffle(shuffled)
        for label, row in zip(labels, shuffled):
            row["blind_label"] = label
        for row in members:
            row["blind_shuffle_seed"] = args.shuffle_seed

    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n")

    summary = {
        "schema_version": "pilot-scoring-manifest-v1",
        "image_count": len(rows),
        "group_count": len(groups),
        "lora_count": len({str(row["model_id"]) for row in rows}),
        "prompt_type_counts": dict(sorted(Counter(row["prompt_type"] for row in rows).items())),
        "scales": sorted({float(row["scale"]) for row in rows}),
        "shuffle_seed": args.shuffle_seed,
        "source_results": str(Path(args.results).resolve()),
        "source_metadata": str(Path(args.metadata).resolve()),
        "image_root": str(image_root),
        "manifest_sha256": sha256_file(output),
        "verified_image_sha256": bool(args.verify_sha256),
        "excluded_model_ids": sorted(excluded_model_ids),
        "excluded_image_count": excluded_image_count,
    }
    Path(args.summary).write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
