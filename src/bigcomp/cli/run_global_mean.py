import argparse
from pathlib import Path

from ..data import (
    load_curve_dataset,
    load_lora_split,
    select_model_ids,
    stack_targets,
)
from ..io_utils import write_json
from ..metrics import evaluate_arrays
from ..models import GlobalMeanModel
from ..normalization import TargetStandardizer
from ..predictions import write_predictions


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Fit and evaluate the Global Mean baseline")
    parser.add_argument("--train-curves", type=Path, required=True)
    parser.add_argument("--prompts", type=Path, required=True)
    parser.add_argument("--split", type=Path, required=True)
    parser.add_argument("--stage", choices=("validation", "test"), required=True)
    parser.add_argument(
        "--test-curves",
        type=Path,
        help="Required for --stage test; ignored for validation",
    )
    parser.add_argument("--output-dir", type=Path, required=True)
    return parser


def main() -> None:
    args = build_parser().parse_args()
    if args.stage == "test" and args.test_curves is None:
        raise SystemExit("--test-curves is required when --stage test")

    all_train = load_curve_dataset(args.train_curves, args.prompts)
    split = load_lora_split(args.split, all_train)
    if args.stage == "validation":
        fit_samples = select_model_ids(all_train, split.train_model_ids)
        evaluation_samples = select_model_ids(all_train, split.validation_model_ids)
        evaluation_source = args.train_curves
    else:
        fit_samples = all_train
        evaluation_samples = load_curve_dataset(args.test_curves, args.prompts)
        train_ids = {sample.model_id for sample in all_train}
        test_ids = {sample.model_id for sample in evaluation_samples}
        overlap = sorted(train_ids & test_ids)
        if overlap:
            raise ValueError("Train/test LoRA overlap detected: {}".format(overlap))
        evaluation_source = args.test_curves

    output_dir = args.output_dir
    output_dir.mkdir(parents=True, exist_ok=True)
    model = GlobalMeanModel.fit(fit_samples)
    standardizer = TargetStandardizer.fit(stack_targets(fit_samples))
    predictions = model.predict(len(evaluation_samples))
    targets = stack_targets(evaluation_samples)
    report = evaluate_arrays(targets, predictions, standardizer.scale)
    primary_section, primary_name = report["primary_metric"].split(".", 1)
    primary_value = report[primary_section][primary_name]

    model.save(output_dir / "model.json")
    standardizer.save(output_dir / "target_standardizer.json")
    write_predictions(
        output_dir / "predictions.jsonl",
        evaluation_samples,
        predictions,
        method="global_mean",
    )
    write_json(output_dir / "metrics.json", report)
    write_json(
        output_dir / "run_config.json",
        {
            "schema_version": "bigcomp-run-config-v1",
            "method": "global_mean",
            "stage": args.stage,
            "train_curves": str(args.train_curves.resolve()),
            "evaluation_curves": str(evaluation_source.resolve()),
            "prompts": str(args.prompts.resolve()),
            "split": str(args.split.resolve()),
            "fit_sample_count": len(fit_samples),
            "fit_model_count": len({sample.model_id for sample in fit_samples}),
            "evaluation_sample_count": len(evaluation_samples),
            "evaluation_model_count": len({sample.model_id for sample in evaluation_samples}),
            "primary_metric": report["primary_metric"],
        },
    )
    print(
        "{}: fit {} samples, evaluated {} samples, {}={:.6f}".format(
            args.stage,
            len(fit_samples),
            len(evaluation_samples),
            report["primary_metric"],
            primary_value,
        )
    )
    print("Saved artifacts to {}".format(output_dir))


if __name__ == "__main__":
    main()
