#!/usr/bin/env python3
"""Run the fixed Train1000/Test500 experiments using an external dataset."""

import argparse
import json
import shlex
import subprocess
import sys
from pathlib import Path


REPO = Path(__file__).resolve().parents[1]
BASELINES = (
    "global_mean",
    "prompt_only",
    "icmr_weight_only",
    "joint_transformer",
    "prompt_first_residual",
    "cross_residual",
    "glnet_weight_only",
    "lwle_conditioned",
)
STEPS = ("pca128", "clip", "primary", "baselines", "ablations", "summary")


def read_config(path):
    with path.open(encoding="utf-8") as handle:
        return json.load(handle)


def resolve_paths(path):
    settings = read_config(path)
    dataset_root = (path.parent / settings["dataset_root"]).resolve()
    work_root = (path.parent / settings["work_root"]).resolve()
    paths = {
        key: (dataset_root / settings[key]).resolve()
        for key in ("train_curves", "test_curves", "prompts", "split", "metadata", "train_loras", "test_loras")
    }
    for split in ("train", "test"):
        for dim in (512, 128):
            key = f"{split}_pca{dim}"
            paths[key] = (work_root / settings[key]).resolve()
        for kind in ("tokens", "eos"):
            paths[f"{split}_{kind}"] = work_root / "clip" / f"{split}_{kind}.npz"
    paths["category_order"] = REPO / "configs/category_order264.json"
    return work_root / "test500", paths


def plan(step, config, root, paths, device, requested_seed):
    def run(name, seed, *, suite="primary", variant=None):
        entry = config["runs"][name]
        primary = root / "primary" / f"seed{seed}"
        baseline = root / "baselines" / f"seed{seed}"
        directory = root / suite / f"seed{seed}" / (variant or name)
        values = {
            **paths,
            "output": directory,
            "phase1": primary / "weight_first_phase1",
            "prompt_only": baseline / "prompt_only",
            "icmr_weight_only": baseline / "icmr_weight_only",
            "device": device,
            "seed": seed,
        }
        arguments = [item.format_map(values) for item in entry["args"]]
        if variant is not None:
            overrides = iter(config["ablations"][variant])
            for flag in overrides:
                if flag.startswith("--lambda-"):
                    arguments[arguments.index(flag) + 1] = next(overrides)
                else:
                    arguments.append(flag)
        return entry["module"], arguments

    seeds = [requested_seed] if requested_seed is not None else config["seeds"]
    if step == "pca128":
        train_output = paths["train_pca128"]
        test_output = paths["test_pca128"]
        if train_output.name != "scores" or test_output.name != "scores":
            raise ValueError("PCA128 paths must end with 'scores'")
        yield "bigcomp.cli.reduce_pca_scores", [
            "--train-scores", paths["train_pca512"], "--test-scores", paths["test_pca512"],
            "--train-output", train_output.parent, "--test-output", test_output.parent,
            "--category-order", paths["category_order"],
            "--layout", REPO / "configs/pca512_to_128.json",
        ]
    elif step == "clip":
        clip = config["clip"]
        for kind, module in (("tokens", "cache_clip_tokens"), ("eos", "cache_clip")):
            yield f"bigcomp.cli.{module}", [
                "--train-curves", paths["train_curves"], "--test-curves", paths["test_curves"],
                "--prompts", paths["prompts"],
                "--train-output", paths[f"train_{kind}"], "--test-output", paths[f"test_{kind}"],
                "--model-name", clip["model"], "--revision", clip["revision"],
                "--device", device, "--encoder-dtype", clip["dtype"],
                "--batch-size", clip["token_batch_size" if kind == "tokens" else "eos_batch_size"],
            ]
    elif step == "primary":
        for seed in seeds:
            for name in ("weight_first_phase1", "weight_first_111", "glnet_conditioned"):
                yield run(name, seed)
    elif step == "baselines":
        for name in BASELINES:
            yield run(name, config["baseline_seed"] if requested_seed is None else requested_seed, suite="baselines")
    elif step == "ablations":
        for seed in seeds:
            for variant in config["ablations"]:
                yield run("weight_first_111", seed, suite="ablations", variant=variant)
    elif step == "summary":
        summary = config["summary"]
        yield "bigcomp.cli.summarize_primary_three_seed", [
            "--root", root / "primary", "--metadata", paths["metadata"],
            "--bootstrap-replicates", summary["bootstrap_replicates"],
            "--permutation-replicates", summary["permutation_replicates"],
            "--inference-seed", summary["inference_seed"],
        ]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--paths", type=Path, required=True)
    parser.add_argument("--step", choices=STEPS, action="append", help="Repeat to run several steps in order")
    parser.add_argument("--seed", type=int, choices=(42, 123, 456), help="Run one training seed")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()

    config = read_config(REPO / "configs/test500.json")
    root, paths = resolve_paths(args.paths.resolve())
    steps = args.step or (STEPS if args.seed is None else STEPS[:-1])
    if args.seed is not None and "summary" in steps:
        parser.error("The summary needs all three seeds. Run it separately without --seed.")
    for step in steps:
        for module, arguments in plan(step, config, root, paths, args.device, args.seed):
            command = [sys.executable, "-m", module, *map(str, arguments)]
            print(shlex.join(command), flush=True)
            if not args.dry_run:
                subprocess.run(command, check=True)


if __name__ == "__main__":
    main()
