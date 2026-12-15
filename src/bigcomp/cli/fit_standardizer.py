"""Recompute the target standardizer from the training teacher curves."""

import argparse
from pathlib import Path

from ..data import load_curve_dataset, load_lora_split, select_model_ids, stack_targets
from ..normalization import TargetStandardizer


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--train-curves", type=Path, required=True)
    parser.add_argument("--prompts", type=Path, required=True)
    parser.add_argument("--split", type=Path, help="Fit on the training side of this split for validation runs")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    samples = load_curve_dataset(args.train_curves, args.prompts)
    if args.split is not None:
        split = load_lora_split(args.split, samples)
        samples = select_model_ids(samples, split.train_model_ids)
    TargetStandardizer.fit(stack_targets(samples)).save(args.output)


if __name__ == "__main__":
    main()
