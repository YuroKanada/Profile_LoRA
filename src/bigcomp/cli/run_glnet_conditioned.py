"""CLI for the raw-factor, prompt/scale-conditioned GLNet baseline."""

import argparse
from pathlib import Path

from ..data import load_curve_dataset, load_lora_split, select_model_ids, stack_targets
from ..features.clip_text import load_clip_features
from ..features.lora_factors import RawLoraRepository, load_category_order
from ..glnet_training import (
    group_lora_samples,
    predict_glnet_conditioned,
    save_glnet_model,
    train_glnet_conditioned,
)
from ..io_utils import write_json
from ..metrics import evaluate_arrays
from ..models.glnet_conditioned import GLNetConditionedConfig
from ..normalization import TargetStandardizer
from ..predictions import write_predictions
from ..targets import enforce_structural_targets
from ..tracking import init_wandb_run, update_regression_summary


CLIP_IDENTITY_FIELDS = (
    "schema_version",
    "model_name",
    "revision",
    "text_encoder_class",
    "tokenizer_class",
    "pooling",
    "max_length",
    "hidden_size",
)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Train/evaluate GLNet on raw LoRA A/B factors and pooled CLIP prompts"
    )
    parser.add_argument("--train-curves", type=Path, required=True)
    parser.add_argument("--test-curves", type=Path)
    parser.add_argument("--prompts", type=Path, required=True)
    parser.add_argument("--train-features", type=Path, required=True)
    parser.add_argument("--test-features", type=Path)
    parser.add_argument("--train-lora-dir", type=Path, required=True)
    parser.add_argument("--test-lora-dir", type=Path)
    parser.add_argument("--train-lora-manifest", type=Path)
    parser.add_argument("--test-lora-manifest", type=Path)
    parser.add_argument("--category-order", type=Path, required=True)
    parser.add_argument("--split", type=Path, required=True)
    parser.add_argument("--stage", choices=("validation", "test"), required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--model-batch-size", type=int, default=4)
    parser.add_argument("--learning-rate", type=float, default=1e-3)
    parser.add_argument("--weight-decay", type=float, default=0.0)
    parser.add_argument("--gradient-clip-norm", type=float, default=1.0)
    parser.add_argument("--dropout", type=float, default=0.1)
    parser.add_argument("--equivariant-hidden-dim", type=int, default=16)
    parser.add_argument("--invariant-hidden-dim", type=int, default=64)
    parser.add_argument("--head-hidden-dims", type=int, nargs=2, default=(256, 128))
    parser.add_argument("--max-epochs", type=int, default=50)
    parser.add_argument("--patience", type=int, default=10)
    parser.add_argument(
        "--no-early-stopping",
        action="store_true",
        help="Run every validation epoch and evaluate the final model",
    )
    parser.add_argument(
        "--epochs", type=int, help="Required for test: fixed full-training epoch count"
    )
    parser.add_argument("--device", default="auto")
    parser.add_argument("--wandb-project", default="bigcomp-lora")
    parser.add_argument("--wandb-entity")
    parser.add_argument(
        "--wandb-mode", choices=("online", "offline", "disabled"), default="disabled"
    )
    parser.add_argument("--wandb-run-name")
    parser.add_argument("--wandb-group", default="glnet-conditioned-raw-lora")
    parser.add_argument(
        "--skip-intermediate-train-curve-eval",
        action="store_true",
        help=(
            "For fixed-epoch test retraining, compute train curve NRMSE only after "
            "the last epoch. This changes logging only, not optimization."
        ),
    )
    parser.add_argument(
        "--trust-lora-finiteness",
        action="store_true",
        help="Skip repeated source-tensor finiteness validation for a trusted dataset.",
    )
    parser.add_argument(
        "--factor-prefetch",
        type=int,
        default=0,
        help="Number of upcoming LoRAs loaded in background during training.",
    )
    return parser


def _validate_args(args: argparse.Namespace) -> None:
    positive = {
        "--model-batch-size": args.model_batch_size,
        "--learning-rate": args.learning_rate,
        "--gradient-clip-norm": args.gradient_clip_norm,
        "--invariant-hidden-dim": args.invariant_hidden_dim,
        "--equivariant-hidden-dim": args.equivariant_hidden_dim,
        "--max-epochs": args.max_epochs,
        "--patience": args.patience,
    }
    invalid = [name for name, value in positive.items() if value <= 0]
    if invalid:
        raise SystemExit("These arguments must be positive: {}".format(", ".join(invalid)))
    if args.weight_decay < 0 or not 0.0 <= args.dropout < 1.0:
        raise SystemExit("weight decay must be non-negative and dropout must be in [0, 1)")
    if args.factor_prefetch < 0:
        raise SystemExit("--factor-prefetch must be non-negative")
    if any(value <= 0 for value in args.head_hidden_dims):
        raise SystemExit("--head-hidden-dims values must be positive")
    if args.stage == "test":
        required = {
            "--test-curves": args.test_curves,
            "--test-features": args.test_features,
            "--test-lora-dir": args.test_lora_dir,
            "--epochs": args.epochs,
        }
        missing = [name for name, value in required.items() if value is None]
        if missing:
            raise SystemExit("{} required for --stage test".format(", ".join(missing)))
        if args.epochs is not None and args.epochs <= 0:
            raise SystemExit("--epochs must be positive")
        if args.no_early_stopping:
            raise SystemExit("--no-early-stopping only applies to validation")


def _validate_clip_identity(train: dict, evaluation: dict) -> None:
    for field in CLIP_IDENTITY_FIELDS:
        if train.get(field) != evaluation.get(field):
            raise ValueError("Train/evaluation CLIP cache mismatch for {}".format(field))
    if train.get("pooling") != "eos" or train.get("hidden_size") != 768:
        raise ValueError("GLNet-conditioned requires 768-dimensional EOS CLIP features")


def _primary_value(report: dict) -> float:
    section, name = report["primary_metric"].split(".", 1)
    return float(report[section][name])


def main() -> None:
    args = build_parser().parse_args()
    _validate_args(args)
    if args.output_dir.exists():
        if not args.output_dir.is_dir():
            raise SystemExit("--output-dir is not a directory")
        if any(args.output_dir.iterdir()):
            raise SystemExit("--output-dir must be empty: {}".format(args.output_dir))

    all_train = load_curve_dataset(args.train_curves, args.prompts)
    split = load_lora_split(args.split, all_train)
    if args.stage == "validation":
        fit_samples = select_model_ids(all_train, split.train_model_ids)
        evaluation_samples = select_model_ids(all_train, split.validation_model_ids)
        fit_features, train_clip_metadata = load_clip_features(
            args.train_features, fit_samples
        )
        evaluation_features, evaluation_clip_metadata = load_clip_features(
            args.train_features, evaluation_samples
        )
        evaluation_source = args.train_curves
        evaluation_feature_source = args.train_features
        evaluation_lora_dir = args.train_lora_dir
        evaluation_lora_manifest = args.train_lora_manifest
        fixed_epochs = None
    else:
        fit_samples = all_train
        evaluation_samples = load_curve_dataset(args.test_curves, args.prompts)
        overlap = {sample.model_id for sample in fit_samples} & {
            sample.model_id for sample in evaluation_samples
        }
        if overlap:
            raise ValueError("Train/test LoRA overlap detected: {}".format(sorted(overlap)))
        fit_features, train_clip_metadata = load_clip_features(
            args.train_features, fit_samples
        )
        evaluation_features, evaluation_clip_metadata = load_clip_features(
            args.test_features, evaluation_samples
        )
        evaluation_source = args.test_curves
        evaluation_feature_source = args.test_features
        evaluation_lora_dir = args.test_lora_dir
        evaluation_lora_manifest = args.test_lora_manifest
        fixed_epochs = args.epochs
    _validate_clip_identity(train_clip_metadata, evaluation_clip_metadata)

    categories = load_category_order(args.category_order)
    train_repository = RawLoraRepository(
        args.train_lora_dir,
        categories,
        args.train_lora_manifest,
        validate_finite_once=not args.trust_lora_finiteness,
    )
    evaluation_repository = RawLoraRepository(
        evaluation_lora_dir,
        categories,
        evaluation_lora_manifest,
        validate_finite_once=not args.trust_lora_finiteness,
    )
    fit_model_ids = sorted({sample.model_id for sample in fit_samples})
    evaluation_model_ids = sorted({sample.model_id for sample in evaluation_samples})
    train_repository.validate_model_ids(fit_model_ids)
    evaluation_repository.validate_model_ids(evaluation_model_ids)
    layer_shapes = train_repository.infer_layer_shapes(fit_model_ids)
    config = GLNetConditionedConfig(
        layer_names=categories,
        output_dims=tuple(shape[0] for shape in layer_shapes),
        input_dims=tuple(shape[1] for shape in layer_shapes),
        equivariant_hidden_dim=args.equivariant_hidden_dim,
        invariant_hidden_dim=args.invariant_hidden_dim,
        conditioned_hidden_dims=tuple(args.head_hidden_dims),
        dropout=args.dropout,
    )

    fit_targets = stack_targets(fit_samples)
    evaluation_targets = stack_targets(evaluation_samples)
    standardizer = TargetStandardizer.fit(fit_targets)
    standardized_fit = standardizer.transform(fit_targets).astype("float32")
    standardized_evaluation = standardizer.transform(evaluation_targets).astype("float32")
    fit_groups = group_lora_samples(fit_samples, fit_features, standardized_fit)
    evaluation_groups = group_lora_samples(
        evaluation_samples, evaluation_features, standardized_evaluation
    )

    args.output_dir.mkdir(parents=True, exist_ok=True)
    run_name = args.wandb_run_name or "glnet-{}-seed{}".format(args.stage, args.seed)
    tracking_config = {
        "method": "glnet_conditioned",
        "stage": args.stage,
        "seed": args.seed,
        "raw_factor_input": True,
        "factor_convention": "delta_W=(alpha/rank)*U@V.T",
        "missing_alpha_policy": "alpha_equals_rank",
        "glnet_equivariant_layers": 1,
        "equivariant_hidden_dim": args.equivariant_hidden_dim,
        "layer_invariant": "mean of compressed U@V.T (one scalar per layer)",
        "layer_count": len(categories),
        "invariant_hidden_dim": args.invariant_hidden_dim,
        "conditioned_hidden_dims": list(args.head_hidden_dims),
        "dropout": args.dropout,
        "model_batch_size": args.model_batch_size,
        "learning_rate": args.learning_rate,
        "weight_decay": args.weight_decay,
        "max_epochs": args.max_epochs,
        "patience": args.patience,
        "early_stopping": not args.no_early_stopping,
        "fixed_epochs": fixed_epochs,
        "evaluate_train_curve_every_epoch": not args.skip_intermediate_train_curve_eval,
        "trusted_lora_finiteness": args.trust_lora_finiteness,
        "factor_prefetch": args.factor_prefetch,
        "fit_sample_count": len(fit_samples),
        "fit_model_count": len(fit_model_ids),
        "evaluation_sample_count": len(evaluation_samples),
        "evaluation_model_count": len(evaluation_model_ids),
        "clip_model": train_clip_metadata["model_name"],
        "clip_revision": train_clip_metadata["revision"],
        "clip_pooling": train_clip_metadata["pooling"],
        "loss": "19-cell masked standardized MSE",
        "split": str(args.split.resolve()),
        "reference_paper": "https://arxiv.org/abs/2410.04207",
        "reference_code": "https://github.com/moeputt/LoL",
    }
    wandb_run = init_wandb_run(
        project=args.wandb_project,
        entity=args.wandb_entity,
        mode=args.wandb_mode,
        name=run_name,
        group=args.wandb_group,
        job_type=args.stage,
        config=tracking_config,
        output_dir=args.output_dir / "wandb",
        tags=["glnet", "raw-lora", "dreamshaper-8", args.stage],
    )
    run_url = getattr(wandb_run, "url", None) if wandb_run is not None else None
    try:
        training = train_glnet_conditioned(
            fit_groups,
            train_repository,
            None if fixed_epochs is not None else evaluation_groups,
            None if fixed_epochs is not None else evaluation_repository,
            model_config=config,
            seed=args.seed,
            model_batch_size=args.model_batch_size,
            learning_rate=args.learning_rate,
            weight_decay=args.weight_decay,
            gradient_clip_norm=args.gradient_clip_norm,
            max_epochs=args.max_epochs,
            patience=args.patience,
            early_stopping=not args.no_early_stopping,
            fixed_epochs=fixed_epochs,
            device=args.device,
            wandb_run=wandb_run,
            evaluate_train_curve_every_epoch=(
                not args.skip_intermediate_train_curve_eval
            ),
            factor_prefetch=args.factor_prefetch,
        )
        standardized_predictions = predict_glnet_conditioned(
            training.model,
            evaluation_repository,
            evaluation_groups,
            sample_count=len(evaluation_samples),
            device=args.device,
        )
        predictions = enforce_structural_targets(
            standardizer.inverse_transform(standardized_predictions)
        )
        report = evaluate_arrays(evaluation_targets, predictions, standardizer.scale)
        selected_epoch = (
            training.best_epoch
            if fixed_epochs is None and not args.no_early_stopping
            else len(training.history)
        )
        save_glnet_model(
            args.output_dir,
            training.model,
            training_sample_count=len(fit_samples),
            training_model_count=len(fit_model_ids),
            seed=args.seed,
            epochs=selected_epoch,
        )
        standardizer.save(args.output_dir / "target_standardizer.json")
        write_predictions(
            args.output_dir / "predictions.jsonl",
            evaluation_samples,
            predictions,
            method="glnet_conditioned",
        )
        write_json(args.output_dir / "metrics.json", report)
        write_json(args.output_dir / "training_history.json", training.history)
        run_config = dict(tracking_config)
        run_config.update(
            {
                "schema_version": "bigcomp-run-config-v1",
                "train_curves": str(args.train_curves.resolve()),
                "evaluation_curves": str(evaluation_source.resolve()),
                "prompts": str(args.prompts.resolve()),
                "train_features": str(args.train_features.resolve()),
                "evaluation_features": str(evaluation_feature_source.resolve()),
                "train_lora_dir": str(args.train_lora_dir.resolve()),
                "evaluation_lora_dir": str(evaluation_lora_dir.resolve()),
                "category_order": str(args.category_order.resolve()),
                "parameter_count": training.model.parameter_count,
                "epochs_trained": len(training.history),
                "selected_epoch": selected_epoch,
                "best_epoch": training.best_epoch,
                "best_validation_curve_nrmse": training.best_validation_curve_nrmse,
                "primary_metric": report["primary_metric"],
                "wandb_mode": args.wandb_mode,
                "wandb_run_url": run_url,
            }
        )
        write_json(args.output_dir / "run_config.json", run_config)
        update_regression_summary(
            wandb_run,
            report=report,
            best_epoch=training.best_epoch,
            best_validation_loss=None,
            artifact_dir=args.output_dir,
        )
        if wandb_run is not None and training.best_validation_curve_nrmse is not None:
            wandb_run.summary["selection/best_validation_curve_nrmse"] = float(
                training.best_validation_curve_nrmse
            )
        print(
            "{}: fit {} LoRAs, evaluated {} LoRAs, {}={:.6f}".format(
                args.stage,
                len(fit_model_ids),
                len(evaluation_model_ids),
                report["primary_metric"],
                _primary_value(report),
            )
        )
        print(
            "selected_epoch={}, best_epoch={}, epochs_trained={}".format(
                selected_epoch, training.best_epoch, len(training.history)
            )
        )
        if run_url:
            print("W&B: {}".format(run_url))
        print("Saved artifacts to {}".format(args.output_dir))
    except Exception:
        if wandb_run is not None:
            wandb_run.finish(exit_code=1)
        raise
    else:
        if wandb_run is not None:
            wandb_run.finish()


if __name__ == "__main__":
    main()
