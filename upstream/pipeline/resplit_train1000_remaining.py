#!/usr/bin/env python3
"""Split the interrupted third shard into two independent resumable shards."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from pilot_scoring_common import read_jsonl, sha256_file
from prepare_txt2img_pilot50 import write_jsonl

def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--experiment", type=Path, required=True)
    experiment = parser.parse_args().experiment
    original_plan = read_jsonl(experiment / "shards/plan_2.jsonl")
    original_results = read_jsonl(experiment / "shards/results_2.jsonl")
    latest = {str(row["generation_id"]): row for row in original_results}
    successes = {
        generation_id: row
        for generation_id, row in latest.items()
        if row.get("generation_status") == "success" and (experiment / row["image_relpath"]).is_file()
    }
    model_ids = list(dict.fromkeys(str(row["model_id"]) for row in original_plan))
    if len(model_ids) != 333:
        raise ValueError(f"expected 333 LoRAs in original shard 2, found {len(model_ids)}")

    # Greedy assignment by currently pending image count balances the remaining work,
    # while keeping every LoRA wholly within one new shard.
    pending_by_model = {}
    for model_id in model_ids:
        rows = [row for row in original_plan if str(row["model_id"]) == model_id]
        pending_by_model[model_id] = sum(str(row["generation_id"]) not in successes for row in rows)
    assignments = {"a": [], "b": []}
    loads = {"a": 0, "b": 0}
    for model_id in sorted(model_ids, key=lambda value: (-pending_by_model[value], model_ids.index(value))):
        target = min(loads, key=lambda key: (loads[key], key))
        assignments[target].append(model_id)
        loads[target] += pending_by_model[model_id]

    summary = {
        "schema_version": "train1000-resplit-v1",
        "source_plan": "shards/plan_2.jsonl",
        "source_results": "shards/results_2.jsonl",
        "source_success_count": len(successes),
        "source_pending_count": len(original_plan) - len(successes),
        "new_shards": {},
    }
    for suffix in ("a", "b"):
        selected = set(assignments[suffix])
        plan = [row for row in original_plan if str(row["model_id"]) in selected]
        existing = [successes[str(row["generation_id"])] for row in plan if str(row["generation_id"]) in successes]
        plan_path = experiment / f"shards/plan_2{suffix}.jsonl"
        results_path = experiment / f"shards/results_2{suffix}.jsonl"
        write_jsonl(plan_path, plan)
        write_jsonl(results_path, existing)
        summary["new_shards"][f"2{suffix}"] = {
            "lora_count": len(selected),
            "plan_count": len(plan),
            "prepopulated_success_count": len(existing),
            "pending_count": len(plan) - len(existing),
            "plan_sha256": sha256_file(plan_path),
            "prepopulated_results_sha256": sha256_file(results_path),
        }
    if sum(row["pending_count"] for row in summary["new_shards"].values()) != summary["source_pending_count"]:
        raise AssertionError("resplit pending count differs")
    (experiment / "resplit_manifest.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary), flush=True)


if __name__ == "__main__":
    main()
