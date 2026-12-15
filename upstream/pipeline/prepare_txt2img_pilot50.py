#!/usr/bin/env python3
"""Create a deterministic, coverage-balanced 50-LoRA txt2img pilot plan."""

from __future__ import annotations

import argparse
import hashlib
import html
import json
import math
import re
import unicodedata
from collections import Counter
from pathlib import Path
from typing import Any


PROMPT_ORDER = ("minimal", "core", "context_1", "context_2")
DEFAULT_SCALES = (0.0, 0.5, 0.8, 1.1, 1.4)
KIND_QUOTAS = {
    "character": 25,
    "style": 7,
    "clothing": 6,
    "environment": 4,
    "creature": 3,
    "object": 3,
    "other": 2,
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--train-ids", type=Path, required=True)
    parser.add_argument("--prompts", type=Path, required=True)
    parser.add_argument("--metadata", type=Path, required=True)
    parser.add_argument("--lora-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--count", type=int, default=50)
    parser.add_argument("--selection-seed", type=int, default=20260904)
    parser.add_argument("--generation-seed", type=int, default=42)
    parser.add_argument("--scales", default=",".join(map(str, DEFAULT_SCALES)))
    return parser.parse_args()


def load_jsonl(path: Path) -> dict[str, dict[str, Any]]:
    result: dict[str, dict[str, Any]] = {}
    with path.open(encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, 1):
            if not line.strip():
                continue
            row = json.loads(line)
            model_id = str(row["model_id"])
            if model_id in result:
                raise ValueError(f"duplicate model_id={model_id} in {path}:{line_number}")
            result[model_id] = row
    return result


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def normalize_prompt(value: str) -> str:
    value = html.unescape(value)
    value = re.sub(r"<lora:[^>]+>", "", value, flags=re.IGNORECASE)
    value = unicodedata.normalize("NFKC", value)
    value = re.sub(r"\s+", " ", value)
    value = re.sub(r"\s*,\s*", ", ", value)
    return value.strip(" ,")


def infer_kind(row: dict[str, Any]) -> str:
    tags = " ".join(map(str, row.get("tags", []))).casefold()
    if any(word in tags for word in ("background", "landscape", "environment", "architecture", "building", "interior")):
        return "environment"
    if any(word in tags for word in ("clothing", "fashion", "outfit", "costume", "uniform")):
        return "clothing"
    if any(word in tags for word in ("animal", "creature", "furry", "monster")):
        return "creature"
    if any(word in tags for word in ("style", "art style", "artist")):
        return "style"
    if any(word in tags for word in ("object", "vehicle", "weapon", "food", "item")):
        return "object"
    if any(word in tags for word in ("character", "woman", "female", "male", "girl", "boy", "person", "man")):
        return "character"
    return "other"


def stable_order(model_ids: list[str], seed: int, namespace: str) -> list[str]:
    def key(model_id: str) -> str:
        return hashlib.sha256(f"{seed}:{namespace}:{model_id}".encode()).hexdigest()
    return sorted(model_ids, key=key)


def scale_label(scale: float) -> str:
    return format(scale, ".12g").replace("-", "m").replace(".", "p")


def write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    with temporary.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n")
    temporary.replace(path)


def main() -> int:
    args = parse_args()
    if args.count != sum(KIND_QUOTAS.values()):
        raise ValueError(f"this pilot uses fixed coverage quotas totaling {sum(KIND_QUOTAS.values())}")
    scales = [float(value) for value in args.scales.split(",") if value.strip()]
    if scales != list(DEFAULT_SCALES):
        raise ValueError(f"pilot scales must be {DEFAULT_SCALES}")

    train_ids = [line.strip() for line in args.train_ids.read_text(encoding="utf-8").splitlines() if line.strip()]
    prompts = load_jsonl(args.prompts)
    metadata = load_jsonl(args.metadata)
    eligible = [
        model_id for model_id in train_ids
        if model_id in prompts
        and model_id in metadata
        and (args.lora_dir / f"{model_id}.safetensors").is_file()
    ]
    if len(eligible) != len(train_ids):
        raise ValueError(f"eligible/train mismatch: {len(eligible)} != {len(train_ids)}")

    buckets: dict[str, list[str]] = {kind: [] for kind in KIND_QUOTAS}
    for model_id in eligible:
        buckets[infer_kind(metadata[model_id])].append(model_id)
    selected: list[str] = []
    for kind, quota in KIND_QUOTAS.items():
        ordered = stable_order(buckets[kind], args.selection_seed, kind)
        if len(ordered) < quota:
            raise ValueError(f"not enough {kind} LoRAs: {len(ordered)} < {quota}")
        selected.extend(ordered[:quota])
    if len(selected) != args.count or len(set(selected)) != args.count:
        raise AssertionError("pilot selection is not exactly 50 unique LoRAs")

    args.output_dir.mkdir(parents=True, exist_ok=True)
    lora_hashes = {
        model_id: sha256_file(args.lora_dir / f"{model_id}.safetensors")
        for model_id in selected
    }
    selection_rows = []
    plan_rows = []
    for pilot_index, model_id in enumerate(selected):
        prompt_row = prompts[model_id]
        metadata_row = metadata[model_id]
        trigger_type = str(prompt_row.get("trigger_type", "unknown"))
        selected_trigger = normalize_prompt(str(prompt_row.get("selected_trigger") or ""))
        kind = infer_kind(metadata_row)
        recommended_weight = float(prompt_row.get("recommended_weight") or metadata_row.get("weight") or 1.0)
        normalized_prompts: dict[str, str] = {}
        for prompt_type in PROMPT_ORDER:
            raw_prompt = str(prompt_row.get("prompts", {}).get(prompt_type, ""))
            normalized = normalize_prompt(raw_prompt)
            if not normalized:
                raise ValueError(f"empty {prompt_type} for model_id={model_id}")
            if trigger_type == "explicit_trigger" and selected_trigger.casefold() not in normalized.casefold():
                raise ValueError(
                    f"normalized prompt lost trigger for model_id={model_id}/{prompt_type}: {selected_trigger!r}"
                )
            normalized_prompts[prompt_type] = normalized

        selection_rows.append(
            {
                "pilot_index": pilot_index,
                "model_id": model_id,
                "title": prompt_row.get("title"),
                "kind": kind,
                "trigger_type": trigger_type,
                "selected_trigger": selected_trigger,
                "recommended_weight": recommended_weight,
                "lora_path": str(args.lora_dir / f"{model_id}.safetensors"),
                "lora_sha256": lora_hashes[model_id],
            }
        )
        for prompt_type in PROMPT_ORDER:
            raw_prompt = str(prompt_row["prompts"][prompt_type])
            prompt = normalized_prompts[prompt_type]
            for scale in scales:
                generation_id = f"{model_id}__{prompt_type}__seed{args.generation_seed}__scale{scale_label(scale)}"
                plan_rows.append(
                    {
                        "generation_id": generation_id,
                        "pilot_index": pilot_index,
                        "model_id": model_id,
                        "title": prompt_row.get("title"),
                        "kind": kind,
                        "trigger_type": trigger_type,
                        "prompt_type": prompt_type,
                        "prompt_raw": raw_prompt,
                        "prompt": prompt,
                        "scale": scale,
                        "seed": args.generation_seed,
                        "recommended_weight": recommended_weight,
                        "relative_scale": scale / recommended_weight if recommended_weight else None,
                        "lora_path": str(args.lora_dir / f"{model_id}.safetensors"),
                        "lora_sha256": lora_hashes[model_id],
                        "image_relpath": f"images/{model_id}/{prompt_type}/seed_{args.generation_seed}/scale_{scale_label(scale)}.png",
                    }
                )

    if len(plan_rows) != args.count * len(PROMPT_ORDER) * len(scales):
        raise AssertionError("unexpected plan row count")
    (args.output_dir / "pilot50_ids.txt").write_text("\n".join(selected) + "\n", encoding="utf-8")
    write_jsonl(args.output_dir / "pilot50_selection.jsonl", selection_rows)
    write_jsonl(args.output_dir / "generation_plan.jsonl", plan_rows)
    summary = {
        "schema_version": "txt2img-pilot50-plan-v1",
        "selection_method": "fixed per-kind coverage quotas; SHA-256 ordering within each kind",
        "selection_seed": args.selection_seed,
        "generation_seed": args.generation_seed,
        "model_count": len(selected),
        "prompt_types": list(PROMPT_ORDER),
        "scales": scales,
        "planned_image_count": len(plan_rows),
        "kind_quotas": KIND_QUOTAS,
        "kind_counts": dict(sorted(Counter(row["kind"] for row in selection_rows).items())),
        "trigger_type_counts": dict(sorted(Counter(row["trigger_type"] for row in selection_rows).items())),
        "train_ids_sha256": sha256_file(args.train_ids),
        "prompts_sha256": sha256_file(args.prompts),
        "metadata_sha256": sha256_file(args.metadata),
        "generation_plan_sha256": sha256_file(args.output_dir / "generation_plan.jsonl"),
    }
    (args.output_dir / "pilot50_selection_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    print(json.dumps(summary, ensure_ascii=False, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
