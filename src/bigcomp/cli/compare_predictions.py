"""Compare two prediction files with LoRA-clustered paired inference."""

import argparse
import json
from pathlib import Path

from ..io_utils import write_json
from ..normalization import TargetStandardizer
from ..statistical_comparison import compare_prediction_files


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--proposed", type=Path, required=True)
    parser.add_argument("--baseline", type=Path, required=True)
    parser.add_argument("--standardizer", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--bootstrap-replicates", type=int, default=20_000)
    parser.add_argument("--permutation-replicates", type=int, default=50_000)
    parser.add_argument("--seed", type=int, default=42)
    return parser


def main() -> None:
    args = build_parser().parse_args()
    standardizer = TargetStandardizer.load(args.standardizer)
    report = compare_prediction_files(
        args.proposed,
        args.baseline,
        standardizer.scale,
        bootstrap_replicates=args.bootstrap_replicates,
        permutation_replicates=args.permutation_replicates,
        seed=args.seed,
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    write_json(args.output, report)
    aggregate = report["results"][0]
    print(json.dumps(aggregate, ensure_ascii=False, indent=2))
    print("Saved {}".format(args.output))


if __name__ == "__main__":
    main()
