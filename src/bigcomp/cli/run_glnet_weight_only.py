"""CLI for the paper-faithful, prompt-agnostic GLNet baseline."""

import argparse
from pathlib import Path

from ..constants import METRICS, SCALES
from ..data import load_curve_dataset, load_lora_split, select_model_ids, stack_targets
from ..features.lora_factors import RawLoraRepository, load_category_order
from ..glnet_weight_training import (
    expand_mean_predictions,
    group_weight_only_targets,
    mean_target_array,
    predict_glnet_weight_only,
    save_glnet_weight_only_model,
    train_glnet_weight_only,
)
from ..io_utils import write_json, write_jsonl
from ..metrics import evaluate_arrays
from ..models.glnet_conditioned import GLNetWeightOnlyConfig
from ..normalization import TargetStandardizer
from ..predictions import write_predictions
from ..targets import enforce_structural_targets
from ..tracking import init_wandb_run, update_regression_summary


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Train/evaluate prompt-agnostic GLNet on four-prompt mean curves"
    )
    parser.add_argument("--train-curves", type=Path, required=True)
    parser.add_argument("--test-curves", type=Path)
    parser.add_argument("--prompts", type=Path, required=True)
    parser.add_argument("--train-lora-dir", type=Path, required=True)
    parser.add_argument("--test-lora-dir", type=Path)
    parser.add_argument("--train-lora-manifest", type=Path)
    parser.add_argument("--test-lora-manifest", type=Path)
    parser.add_argument("--category-order", type=Path, required=True)
    parser.add_argument("--split", type=Path, required=True)
    parser.add_argument("--stage", choices=("validation", "test"), required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--model-batch-size", type=int, default=8)
    parser.add_argument("--learning-rate", type=float, default=1e-3)
    parser.add_argument("--weight-decay", type=float, default=0.0)
    parser.add_argument("--gradient-clip-norm", type=float, default=1.0)
    parser.add_argument("--equivariant-hidden-dim", type=int, default=16)
    parser.add_argument("--invariant-hidden-dim", type=int, default=64)
    parser.add_argument("--max-epochs", type=int, default=20)
    parser.add_argument("--patience", type=int, default=5)
    parser.add_argument("--no-early-stopping", action="store_true")
    parser.add_argument("--epochs", type=int, help="Required for fixed-epoch test")
    parser.add_argument("--device", default="auto")
    parser.add_argument("--wandb-project", default="bigcomp-lora")
    parser.add_argument("--wandb-entity")
    parser.add_argument(
        "--wandb-mode", choices=("online", "offline", "disabled"), default="disabled"
    )
    parser.add_argument("--wandb-run-name")
    parser.add_argument("--wandb-group", default="glnet-weight-only-raw-lora")
    return parser


def _validate_args(args: argparse.Namespace) -> None:
    positive = {
        "--model-batch-size": args.model_batch_size,
        "--learning-rate": args.learning_rate,
        "--gradient-clip-norm": args.gradient_clip_norm,
        "--equivariant-hidden-dim": args.equivariant_hidden_dim,
        "--invariant-hidden-dim": args.invariant_hidden_dim,
        "--max-epochs": args.max_epochs,
        "--patience": args.patience,
    }
    invalid = [name for name, value in positive.items() if value <= 0]
    if invalid:
        raise SystemExit("These arguments must be positive: {}".format(", ".join(invalid)))
    if args.weight_decay < 0:
        raise SystemExit("--weight-decay must be non-negative")
    if args.stage == "test":
        required = {
            "--test-curves": args.test_curves,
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


def _primary(report: dict) -> float:
    section, key = report["primary_metric"].split(".", 1)
    return float(report[section][key])


def _write_lora_average_predictions(
    path: Path, groups, targets, predictions
) -> None:
    rows = []
    for group, target, prediction in zip(groups, targets, predictions):
        rows.append(
            {
                "schema_version": "bigcomp-lora-average-prediction-v1",
                "method": "glnet_weight_only",
                "model_id": group.model_id,
                "scales": list(SCALES),
                "metrics": list(METRICS),
                "target": target.tolist(),
                "prediction": prediction.tolist(),
            }
        )
    write_jsonl(path, rows)


def main() -> None:
    args = build_parser().parse_args()
    _validate_args(args)
    if args.output_dir.exists():
        if not args.output_dir.is_dir() or any(args.output_dir.iterdir()):
            raise SystemExit("--output-dir must be a new or empty directory")

    all_train = load_curve_dataset(args.train_curves, args.prompts)
    split = load_lora_split(args.split, all_train)
    if args.stage == "validation":
        fit_samples = select_model_ids(all_train, split.train_model_ids)
        evaluation_samples = select_model_ids(all_train, split.validation_model_ids)
        evaluation_source = args.train_curves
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
        evaluation_source = args.test_curves
        evaluation_lora_dir = args.test_lora_dir
        evaluation_lora_manifest = args.test_lora_manifest
        fixed_epochs = args.epochs

    categories = load_category_order(args.category_order)
    train_repository = RawLoraRepository(
        args.train_lora_dir, categories, args.train_lora_manifest
    )
    evaluation_repository = RawLoraRepository(
        evaluation_lora_dir, categories, evaluation_lora_manifest
    )
    fit_model_ids = sorted({sample.model_id for sample in fit_samples})
    evaluation_model_ids = sorted({sample.model_id for sample in evaluation_samples})
    train_repository.validate_model_ids(fit_model_ids)
    evaluation_repository.validate_model_ids(evaluation_model_ids)
    shapes = train_repository.infer_layer_shapes(fit_model_ids)
    config = GLNetWeightOnlyConfig(
        layer_names=categories,
        output_dims=tuple(shape[0] for shape in shapes),
        input_dims=tuple(shape[1] for shape in shapes),
        equivariant_hidden_dim=args.equivariant_hidden_dim,
        invariant_hidden_dim=args.invariant_hidden_dim,
    )

    fit_targets = stack_targets(fit_samples)
    evaluation_targets = stack_targets(evaluation_samples)
    standardizer = TargetStandardizer.fit(fit_targets)
    standardized_fit = standardizer.transform(fit_targets).astype("float32")
    standardized_evaluation = standardizer.transform(evaluation_targets).astype("float32")
    fit_groups = group_weight_only_targets(fit_samples, standardized_fit)
    evaluation_groups = group_weight_only_targets(
        evaluation_samples, standardized_evaluation
    )
    raw_evaluation_groups = group_weight_only_targets(
        evaluation_samples, evaluation_targets
    )
    evaluation_mean_targets = mean_target_array(raw_evaluation_groups)

    args.output_dir.mkdir(parents=True, exist_ok=True)
    run_name = args.wandb_run_name or "glnet-weight-only-{}-seed{}".format(
        args.stage, args.seed
    )
    tracking_config = {
        "method": "glnet_weight_only",
        "stage": args.stage,
        "seed": args.seed,
        "raw_factor_input": True,
        "prompt_input": False,
        "training_target": "four-prompt mean curve per LoRA",
        "factor_convention": "delta_W=(alpha/rank)*U@V.T",
        "missing_alpha_policy": "alpha_equals_rank",
        "glnet_equivariant_layers": 1,
        "equivariant_hidden_dim": args.equivariant_hidden_dim,
        "invariant_hidden_dim": args.invariant_hidden_dim,
        "invariant_pooling": "one mean scalar per LoRA layer",
        "head": "Linear-LayerNorm-ReLU-Linear(20)",
        "model_batch_size": args.model_batch_size,
        "learning_rate": args.learning_rate,
        "weight_decay": args.weight_decay,
        "max_epochs": args.max_epochs,
        "patience": args.patience,
        "early_stopping": not args.no_early_stopping,
        "fixed_epochs": fixed_epochs,
        "fit_model_count": len(fit_model_ids),
        "evaluation_model_count": len(evaluation_model_ids),
        "selection_metric": "LoRA-average meaningful macro-cell NRMSE",
        "common_metric": "per-prompt meaningful macro-cell NRMSE",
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
        tags=["glnet", "weight-only", "raw-lora", args.stage],
    )
    run_url = getattr(wandb_run, "url", None) if wandb_run is not None else None

    def save_best(epoch, model):
        save_glnet_weight_only_model(
            args.output_dir / "best",
            model,
            training_model_count=len(fit_model_ids),
            seed=args.seed,
            epochs=epoch,
        )

    try:
        training = train_glnet_weight_only(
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
            best_checkpoint_callback=None if fixed_epochs is not None else save_best,
        )
        standardized_mean_predictions = predict_glnet_weight_only(
            training.model,
            evaluation_repository,
            evaluation_groups,
            device=args.device,
        )
        mean_predictions = enforce_structural_targets(
            standardizer.inverse_transform(standardized_mean_predictions)
        )
        expanded_predictions = expand_mean_predictions(
            evaluation_groups, mean_predictions, len(evaluation_samples)
        )
        lora_average_report = evaluate_arrays(
            evaluation_mean_targets, mean_predictions, standardizer.scale
        )
        common_report = evaluate_arrays(
            evaluation_targets, expanded_predictions, standardizer.scale
        )
        selected_epoch = (
            training.best_epoch if fixed_epochs is None else len(training.history)
        )
        save_glnet_weight_only_model(
            args.output_dir,
            training.model,
            training_model_count=len(fit_model_ids),
            seed=args.seed,
            epochs=selected_epoch,
        )
        standardizer.save(args.output_dir / "target_standardizer.json")
        write_predictions(
            args.output_dir / "predictions.jsonl",
            evaluation_samples,
            expanded_predictions,
            method="glnet_weight_only",
        )
        _write_lora_average_predictions(
            args.output_dir / "lora_average_predictions.jsonl",
            raw_evaluation_groups,
            evaluation_mean_targets,
            mean_predictions,
        )
        write_json(args.output_dir / "metrics.json", common_report)
        write_json(
            args.output_dir / "metrics_lora_average.json", lora_average_report
        )
        write_json(args.output_dir / "training_history.json", training.history)
        run_config = dict(tracking_config)
        run_config.update(
            {
                "schema_version": "bigcomp-run-config-v1",
                "train_curves": str(args.train_curves.resolve()),
                "evaluation_curves": str(evaluation_source.resolve()),
                "prompts": str(args.prompts.resolve()),
                "train_lora_dir": str(args.train_lora_dir.resolve()),
                "evaluation_lora_dir": str(evaluation_lora_dir.resolve()),
                "category_order": str(args.category_order.resolve()),
                "parameter_count": training.model.parameter_count,
                "epochs_trained": len(training.history),
                "selected_epoch": selected_epoch,
                "best_epoch": training.best_epoch,
                "best_validation_curve_nrmse": training.best_validation_curve_nrmse,
                "lora_average_primary_value": _primary(lora_average_report),
                "per_prompt_primary_value": _primary(common_report),
                "wandb_mode": args.wandb_mode,
                "wandb_run_url": run_url,
            }
        )
        write_json(args.output_dir / "run_config.json", run_config)
        update_regression_summary(
            wandb_run,
            report=lora_average_report,
            best_epoch=training.best_epoch,
            best_validation_loss=None,
            artifact_dir=args.output_dir,
        )
        if wandb_run is not None:
            wandb_run.summary["result/lora_average_macro_cell_nrmse"] = _primary(
                lora_average_report
            )
            wandb_run.summary["result/per_prompt_macro_cell_nrmse"] = _primary(
                common_report
            )
            if training.best_validation_curve_nrmse is not None:
                wandb_run.summary["selection/best_validation_curve_nrmse"] = float(
                    training.best_validation_curve_nrmse
                )
        print(
            "{}: LoRA-average NRMSE={:.6f}, per-prompt NRMSE={:.6f}".format(
                args.stage, _primary(lora_average_report), _primary(common_report)
            )
        )
        print(
            "selected_epoch={}, epochs_trained={}".format(
                selected_epoch, len(training.history)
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
