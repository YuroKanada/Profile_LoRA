import argparse
from pathlib import Path

from ..data import load_curve_dataset, load_lora_split, select_model_ids, stack_targets
from ..features.clip_text import load_clip_features
from ..io_utils import write_json
from ..metrics import evaluate_arrays
from ..normalization import TargetStandardizer
from ..predictions import write_predictions
from ..prompt_training import (
    predict_standardized,
    save_prompt_model,
    train_prompt_mlp,
)
from ..targets import enforce_structural_targets
from ..tracking import init_wandb_run, update_regression_summary


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Train and evaluate the frozen-CLIP Prompt-only baseline"
    )
    parser.add_argument("--train-curves", type=Path, required=True)
    parser.add_argument("--test-curves", type=Path)
    parser.add_argument("--prompts", type=Path, required=True)
    parser.add_argument("--train-features", type=Path, required=True)
    parser.add_argument("--test-features", type=Path)
    parser.add_argument("--split", type=Path, required=True)
    parser.add_argument("--stage", choices=("validation", "test"), required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--learning-rate", type=float, default=1e-3)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--dropout", type=float, default=0.1)
    parser.add_argument("--max-epochs", type=int, default=300)
    parser.add_argument("--patience", type=int, default=25)
    parser.add_argument(
        "--epochs", type=int, help="Required for test stage: fixed full-train epoch count"
    )
    parser.add_argument("--device", default="auto")
    parser.add_argument("--wandb-project", default="bigcomp-lora")
    parser.add_argument("--wandb-entity")
    parser.add_argument(
        "--wandb-mode", choices=("online", "offline", "disabled"), default="disabled"
    )
    parser.add_argument("--wandb-run-name")
    parser.add_argument("--wandb-group", default="prompt-only-dreamshaper8")
    return parser


def _metric_value(report):
    section, name = report["primary_metric"].split(".", 1)
    return float(report[section][name])


def main() -> None:
    args = build_parser().parse_args()
    if args.stage == "test":
        missing = []
        if args.test_curves is None:
            missing.append("--test-curves")
        if args.test_features is None:
            missing.append("--test-features")
        if args.epochs is None:
            missing.append("--epochs")
        if missing:
            raise SystemExit("{} required for --stage test".format(", ".join(missing)))

    all_train = load_curve_dataset(args.train_curves, args.prompts)
    split = load_lora_split(args.split, all_train)
    if args.stage == "validation":
        fit_samples = select_model_ids(all_train, split.train_model_ids)
        evaluation_samples = select_model_ids(all_train, split.validation_model_ids)
        fit_features, clip_metadata = load_clip_features(args.train_features, fit_samples)
        evaluation_features, evaluation_clip_metadata = load_clip_features(
            args.train_features, evaluation_samples
        )
        evaluation_source = args.train_curves
        fixed_epochs = None
    else:
        fit_samples = all_train
        evaluation_samples = load_curve_dataset(args.test_curves, args.prompts)
        overlap = sorted(
            {sample.model_id for sample in fit_samples}
            & {sample.model_id for sample in evaluation_samples}
        )
        if overlap:
            raise ValueError("Train/test LoRA overlap detected: {}".format(overlap))
        fit_features, clip_metadata = load_clip_features(args.train_features, fit_samples)
        evaluation_features, evaluation_clip_metadata = load_clip_features(
            args.test_features, evaluation_samples
        )
        evaluation_source = args.test_curves
        fixed_epochs = args.epochs

    identity_fields = ("model_name", "revision", "pooling", "max_length", "hidden_size")
    for field in identity_fields:
        if clip_metadata.get(field) != evaluation_clip_metadata.get(field):
            raise ValueError("Train/evaluation CLIP cache mismatch for {}".format(field))

    fit_targets = stack_targets(fit_samples)
    evaluation_targets = stack_targets(evaluation_samples)
    standardizer = TargetStandardizer.fit(fit_targets)
    standardized_fit_targets = standardizer.transform(fit_targets)
    standardized_evaluation_targets = standardizer.transform(evaluation_targets)

    output_dir = args.output_dir
    output_dir.mkdir(parents=True, exist_ok=True)
    run_name = args.wandb_run_name or "prompt-only-{}-seed{}".format(args.stage, args.seed)
    tracking_config = {
        "method": "prompt_only",
        "stage": args.stage,
        "seed": args.seed,
        "architecture": [768, 256, 128, 20],
        "activation": "GELU",
        "dropout": args.dropout,
        "batch_size": args.batch_size,
        "learning_rate": args.learning_rate,
        "weight_decay": args.weight_decay,
        "max_epochs": args.max_epochs,
        "patience": args.patience,
        "fixed_epochs": fixed_epochs,
        "fit_sample_count": len(fit_samples),
        "fit_model_count": len({sample.model_id for sample in fit_samples}),
        "evaluation_sample_count": len(evaluation_samples),
        "evaluation_model_count": len({sample.model_id for sample in evaluation_samples}),
        "clip_model": clip_metadata["model_name"],
        "clip_revision": clip_metadata["revision"],
        "clip_pooling": clip_metadata["pooling"],
        "clip_max_length": clip_metadata["max_length"],
        "target_shape": [5, 4],
        "loss": "masked standardized MSE",
        "excluded_loss_cell": "scale=0.0,dinov3_effect_to_scale0",
        "split": str(args.split.resolve()),
    }
    wandb_run = init_wandb_run(
        project=args.wandb_project,
        entity=args.wandb_entity,
        mode=args.wandb_mode,
        name=run_name,
        group=args.wandb_group,
        job_type=args.stage,
        config=tracking_config,
        output_dir=output_dir / "wandb",
    )
    run_url = getattr(wandb_run, "url", None) if wandb_run is not None else None

    try:
        training = train_prompt_mlp(
            fit_features,
            standardized_fit_targets,
            None if fixed_epochs is not None else evaluation_features,
            None if fixed_epochs is not None else standardized_evaluation_targets,
            seed=args.seed,
            batch_size=args.batch_size,
            learning_rate=args.learning_rate,
            weight_decay=args.weight_decay,
            dropout=args.dropout,
            max_epochs=args.max_epochs,
            patience=args.patience,
            fixed_epochs=fixed_epochs,
            device=args.device,
            wandb_run=wandb_run,
        )
        standardized_predictions = predict_standardized(
            training.model,
            evaluation_features,
            batch_size=max(args.batch_size, 256),
            device=args.device,
        )
        predictions = enforce_structural_targets(
            standardizer.inverse_transform(standardized_predictions)
        )
        report = evaluate_arrays(evaluation_targets, predictions, standardizer.scale)
        primary_value = _metric_value(report)

        save_prompt_model(
            output_dir,
            training.model,
            training_sample_count=len(fit_samples),
            training_model_count=len({sample.model_id for sample in fit_samples}),
            seed=args.seed,
            epochs=training.best_epoch,
        )
        standardizer.save(output_dir / "target_standardizer.json")
        write_predictions(
            output_dir / "predictions.jsonl",
            evaluation_samples,
            predictions,
            method="prompt_only",
        )
        write_json(output_dir / "metrics.json", report)
        write_json(output_dir / "training_history.json", training.history)
        run_config = dict(tracking_config)
        run_config.update(
            {
                "schema_version": "bigcomp-run-config-v1",
                "train_curves": str(args.train_curves.resolve()),
                "evaluation_curves": str(evaluation_source.resolve()),
                "prompts": str(args.prompts.resolve()),
                "train_features": str(args.train_features.resolve()),
                "evaluation_features": str(
                    (args.train_features if args.stage == "validation" else args.test_features).resolve()
                ),
                "epochs_trained": len(training.history),
                "best_epoch": training.best_epoch,
                "best_validation_loss": training.best_validation_loss,
                "primary_metric": report["primary_metric"],
                "wandb_mode": args.wandb_mode,
                "wandb_run_url": run_url,
            }
        )
        write_json(output_dir / "run_config.json", run_config)

        update_regression_summary(
            wandb_run,
            report=report,
            best_epoch=training.best_epoch,
            best_validation_loss=training.best_validation_loss,
            artifact_dir=output_dir,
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
        print("best_epoch={}, epochs_trained={}".format(training.best_epoch, len(training.history)))
        if run_url:
            print("W&B: {}".format(run_url))
        print("Saved artifacts to {}".format(output_dir))
    except Exception:
        if wandb_run is not None:
            wandb_run.finish(exit_code=1)
        raise
    else:
        if wandb_run is not None:
            wandb_run.finish()


if __name__ == "__main__":
    main()
