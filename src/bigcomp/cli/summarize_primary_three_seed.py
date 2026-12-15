"""Summarize the fixed three-seed Weight-first versus GLNet experiment."""

import argparse
import json
from pathlib import Path

import numpy as np

from ..io_utils import iter_jsonl, write_json
from ..normalization import TargetStandardizer
from ..statistical_comparison import compare_prediction_file_sets


SEEDS = (42, 123, 456)
METHOD_DIRS = {
    "weight_first_111": "weight_first_111",
    "glnet_conditioned": "glnet_conditioned",
}


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--metadata", type=Path, required=True)
    parser.add_argument("--bootstrap-replicates", type=int, default=20_000)
    parser.add_argument("--permutation-replicates", type=int, default=50_000)
    parser.add_argument("--inference-seed", type=int, default=20261005)
    return parser


def _metric_row(path: Path) -> dict:
    with path.open("r", encoding="utf-8") as handle:
        report = json.load(handle)
    aggregate = report["aggregate"]
    return {
        "nrmse": float(aggregate["meaningful_macro_cell_nrmse"]),
        "r2": float(aggregate["r2"]),
        "mae": float(aggregate["mae"]),
    }


def _summary(rows) -> dict:
    result = {}
    for metric in ("nrmse", "r2", "mae"):
        values = np.asarray([row[metric] for row in rows], dtype=np.float64)
        result[metric] = {
            "mean": float(values.mean()),
            "sample_std": float(values.std(ddof=1)),
            "values": values.tolist(),
        }
    return result


def _broad_categories(metadata_path: Path, model_ids) -> dict:
    metadata = {str(row["model_id"]): row for row in iter_jsonl(metadata_path)}
    missing = sorted(set(model_ids) - set(metadata))
    if missing:
        raise ValueError("Metadata missing eval LoRAs: {}".format(missing[:3]))
    categories = {}
    for model_id in model_ids:
        tags = {str(tag).strip().lower() for tag in metadata[model_id].get("tags", ())}
        if "character" in tags:
            categories[model_id] = "character"
        elif "style" in tags:
            categories[model_id] = "style"
        else:
            categories[model_id] = "other"
    return categories


def main() -> None:
    args = build_parser().parse_args()
    paths = {
        method: {
            seed: args.root / "seed{}".format(seed) / directory
            for seed in SEEDS
        }
        for method, directory in METHOD_DIRS.items()
    }
    seed_rows = {}
    summaries = {}
    for method, method_paths in paths.items():
        rows = []
        for seed, directory in method_paths.items():
            row = {"seed": seed, **_metric_row(directory / "metrics.json")}
            rows.append(row)
        seed_rows[method] = rows
        summaries[method] = _summary(rows)

    standardizers = [
        TargetStandardizer.load(directory / "target_standardizer.json")
        for method_paths in paths.values()
        for directory in method_paths.values()
    ]
    reference_scale = standardizers[0].scale
    if any(not np.array_equal(item.scale, reference_scale) for item in standardizers[1:]):
        raise ValueError("Target standardizers differ across methods or seeds")

    proposed = [paths["weight_first_111"][seed] / "predictions.jsonl" for seed in SEEDS]
    baseline = [paths["glnet_conditioned"][seed] / "predictions.jsonl" for seed in SEEDS]
    first_rows = list(iter_jsonl(proposed[0]))
    model_ids = sorted({str(row["model_id"]) for row in first_rows})
    categories = _broad_categories(args.metadata, model_ids)

    common = {
        "bootstrap_replicates": args.bootstrap_replicates,
        "permutation_replicates": args.permutation_replicates,
        "seed": args.inference_seed,
    }
    unstratified = compare_prediction_file_sets(
        proposed, baseline, reference_scale, **common
    )
    stratified = compare_prediction_file_sets(
        proposed,
        baseline,
        reference_scale,
        strata_by_model=categories,
        **common,
    )
    report = {
        "schema_version": "bigcomp-primary-three-seed-summary-v1",
        "training_seeds": list(SEEDS),
        "fixed_epochs": {
            "weight_first_phase1": 13,
            "weight_first_joint_111": 7,
            "glnet_conditioned": 19,
        },
        "seed_results": seed_rows,
        "mean_and_sample_std": summaries,
        "paired_lora_cluster_bootstrap": unstratified,
        "stratified_paired_lora_cluster_bootstrap": {
            "category_rule": (
                "metadata tags: exact 'character' -> character; otherwise exact "
                "'style' -> style; remaining LoRAs -> other"
            ),
            **stratified,
        },
    }
    output = args.root / "summary.json"
    write_json(output, report)
    print(json.dumps(report["mean_and_sample_std"], ensure_ascii=False, indent=2))
    print("unstratified aggregate:")
    print(json.dumps(unstratified["results"][0], ensure_ascii=False, indent=2))
    print("stratified aggregate:")
    print(json.dumps(stratified["results"][0], ensure_ascii=False, indent=2))
    print("Saved {}".format(output))


if __name__ == "__main__":
    main()
