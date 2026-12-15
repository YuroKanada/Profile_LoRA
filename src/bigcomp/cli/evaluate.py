import argparse
from pathlib import Path

from ..io_utils import write_json
from ..metrics import evaluate_arrays
from ..normalization import TargetStandardizer
from ..predictions import read_prediction_arrays


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Evaluate a BigComp prediction JSONL")
    parser.add_argument("--predictions", type=Path, required=True)
    parser.add_argument("--standardizer", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    return parser


def main() -> None:
    args = build_parser().parse_args()
    targets, predictions = read_prediction_arrays(args.predictions)
    standardizer = TargetStandardizer.load(args.standardizer)
    report = evaluate_arrays(targets, predictions, standardizer.scale)
    write_json(args.output, report)
    section, name = report["primary_metric"].split(".", 1)
    print("{}={:.6f}".format(report["primary_metric"], report[section][name]))
    print("Saved metrics to {}".format(args.output))


if __name__ == "__main__":
    main()
