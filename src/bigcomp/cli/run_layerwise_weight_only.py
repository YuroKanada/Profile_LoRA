"""CLI for PCA Layer-wise LoRA Encoder weight-only baseline."""

import argparse
from dataclasses import asdict
from pathlib import Path

from ..data import load_curve_dataset, load_lora_split, select_model_ids, stack_targets
from ..features.lora_pca import (
    load_lora_pca_tokens,
    load_pca_artifact_metadata,
    validate_train_eval_pca_pair,
)
from ..glnet_weight_training import (
    expand_mean_predictions,
    group_weight_only_targets,
    mean_target_array,
)
from ..io_utils import write_json, write_jsonl
from ..layerwise_weight_training import (
    LayerWiseWeightDataset,
    predict_layerwise_weight_only,
    save_layerwise_weight_only_model,
    train_layerwise_weight_only,
)
from ..metrics import evaluate_arrays
from ..models.layerwise_weight_only import LayerWiseWeightOnlyConfig
from ..normalization import TargetStandardizer
from ..predictions import write_predictions
from ..targets import enforce_structural_targets
from ..tracking import init_wandb_run, update_regression_summary
from ..constants import METRICS, SCALES


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Layer-wise PCA LoRA Encoder weight-only baseline"
    )
    parser.add_argument("--train-curves", type=Path, required=True)
    parser.add_argument("--test-curves", type=Path)
    parser.add_argument("--prompts", type=Path, required=True)
    parser.add_argument("--train-weight-scores", type=Path, required=True)
    parser.add_argument("--test-weight-scores", type=Path)
    parser.add_argument("--category-order", type=Path, required=True)
    parser.add_argument("--split", type=Path, required=True)
    parser.add_argument("--stage", choices=("validation", "test"), required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--inference-batch-size", type=int, default=16)
    parser.add_argument("--learning-rate", type=float, default=1e-4)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--gradient-clip-norm", type=float, default=1.0)
    parser.add_argument(
        "--weight-dim",
        type=int,
        default=512,
        help="PCA dimensions per layer; also used as the Transformer width",
    )
    parser.add_argument("--weight-encoder-layers", type=int, default=2)
    parser.add_argument("--attention-heads", type=int, default=8)
    parser.add_argument("--feedforward-dim", type=int, default=2048)
    parser.add_argument("--regression-hidden-dim", type=int, default=512)
    parser.add_argument("--dropout", type=float, default=0.1)
    parser.add_argument("--max-epochs", type=int, default=50)
    parser.add_argument("--patience", type=int, default=10)
    parser.add_argument("--no-early-stopping", action="store_true")
    parser.add_argument("--epochs", type=int)
    parser.add_argument("--device", default="auto")
    parser.add_argument(
        "--amp", choices=("auto", "none", "float16", "bfloat16"), default="auto"
    )
    parser.add_argument("--wandb-project", default="bigcomp-lora")
    parser.add_argument("--wandb-entity")
    parser.add_argument(
        "--wandb-mode", choices=("online", "offline", "disabled"), default="disabled"
    )
    parser.add_argument("--wandb-run-name")
    parser.add_argument("--wandb-group")
    return parser


def _primary(report: dict) -> float:
    section, key = report["primary_metric"].split(".", 1)
    return float(report[section][key])


def _model_ids(samples) -> tuple:
    return tuple(sorted({sample.model_id for sample in samples}))


def _write_mean_predictions(path, groups, targets, predictions) -> None:
    rows = []
    for group, target, prediction in zip(groups, targets, predictions):
        rows.append(
            {
                "schema_version": "bigcomp-lora-average-prediction-v1",
                "method": "layerwise_weight_only",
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
    if args.output_dir.exists() and (
        not args.output_dir.is_dir() or any(args.output_dir.iterdir())
    ):
        raise SystemExit("--output-dir must be a new or empty directory")
    if args.stage == "test" and (args.test_curves is None or args.test_weight_scores is None or args.epochs is None):
        raise SystemExit("--test-curves, --test-weight-scores and --epochs are required for test")
    if args.stage == "test" and args.epochs <= 0:
        raise SystemExit("--epochs must be positive")

    cfg = LayerWiseWeightOnlyConfig(
        weight_input_dim=args.weight_dim,
        hidden_dim=args.weight_dim,
        weight_encoder_layers=args.weight_encoder_layers,
        num_attention_heads=args.attention_heads,
        feedforward_dim=args.feedforward_dim,
        regression_hidden_dim=args.regression_hidden_dim,
        dropout=args.dropout,
    )
    all_train = load_curve_dataset(args.train_curves, args.prompts)
    split = load_lora_split(args.split, all_train)
    train_ids = _model_ids(all_train)
    train_weights, loaded_train_ids = load_lora_pca_tokens(
        args.train_weight_scores,
        args.category_order,
        requested_model_ids=train_ids,
        expected_dim=args.weight_dim,
    )
    if loaded_train_ids != train_ids:
        raise RuntimeError("Training PCA model order mismatch")

    if args.stage == "validation":
        fit_samples = select_model_ids(all_train, split.train_model_ids)
        evaluation_samples = select_model_ids(all_train, split.validation_model_ids)
        evaluation_weights = train_weights
        evaluation_ids = train_ids
        fixed_epochs = None
        train_pca, evaluation_pca = (
            load_pca_artifact_metadata(
                args.train_weight_scores,
                args.category_order,
                expected_dim=args.weight_dim,
            ),
        ) * 2
    else:
        fit_samples = all_train
        evaluation_samples = load_curve_dataset(args.test_curves, args.prompts)
        if set(_model_ids(fit_samples)) & set(_model_ids(evaluation_samples)):
            raise ValueError("Train/test LoRA overlap detected")
        evaluation_ids = _model_ids(evaluation_samples)
        evaluation_weights, loaded_evaluation_ids = load_lora_pca_tokens(
            args.test_weight_scores,
            args.category_order,
            requested_model_ids=evaluation_ids,
            expected_dim=args.weight_dim,
        )
        if loaded_evaluation_ids != evaluation_ids:
            raise RuntimeError("Evaluation PCA model order mismatch")
        fixed_epochs = args.epochs
        train_pca, evaluation_pca = validate_train_eval_pca_pair(
            args.train_weight_scores,
            args.test_weight_scores,
            args.category_order,
            expected_dim=args.weight_dim,
        )

    fit_targets = stack_targets(fit_samples)
    evaluation_targets = stack_targets(evaluation_samples)
    standardizer = TargetStandardizer.fit(fit_targets)
    fit_groups = group_weight_only_targets(
        fit_samples, standardizer.transform(fit_targets).astype("float32")
    )
    evaluation_groups = group_weight_only_targets(
        evaluation_samples,
        standardizer.transform(evaluation_targets).astype("float32"),
    )
    raw_groups = group_weight_only_targets(evaluation_samples, evaluation_targets)
    mean_targets = mean_target_array(raw_groups)
    fit_data = LayerWiseWeightDataset(
        train_weights, train_ids, fit_groups, model_config=cfg
    )
    evaluation_data = LayerWiseWeightDataset(
        evaluation_weights, evaluation_ids, evaluation_groups, model_config=cfg
    )

    args.output_dir.mkdir(parents=True, exist_ok=True)
    run_name = args.wandb_run_name or "layerwise-weight-only-{}-seed{}".format(
        args.stage, args.seed
    )
    tracking_config = {
        "method": "layerwise_weight_only",
        "stage": args.stage,
        "seed": args.seed,
        "architecture": {**asdict(cfg), "scales": list(cfg.scales)},
        "prompt_input": False,
        "weight_input": "per-layer PCA{} tokens".format(args.weight_dim),
        "aggregation": "ICMR token-wise MLP attention pooling",
        "weight_output_norm": cfg.use_output_norm,
        "magnitude_bypass_hidden_dim": cfg.magnitude_bypass_hidden_dim,
        "training_target": "four-prompt mean curve per LoRA",
        "batch_size": args.batch_size,
        "learning_rate": args.learning_rate,
        "weight_decay": args.weight_decay,
        "max_epochs": args.max_epochs,
        "patience": args.patience,
        "fixed_epochs": fixed_epochs,
        "fit_model_count": len(fit_groups),
        "evaluation_model_count": len(evaluation_groups),
        "selection_metric": "LoRA-average meaningful macro-cell NRMSE",
        "common_metric": "per-prompt meaningful macro-cell NRMSE",
        "pca_category_sha256": train_pca["category_sha256"],
        "evaluation_pca_schema": evaluation_pca["schema_version"],
    }
    run = init_wandb_run(
        project=args.wandb_project,
        entity=args.wandb_entity,
        mode=args.wandb_mode,
        name=run_name,
        group=args.wandb_group or "layerwise-weight-only-pca{}".format(args.weight_dim),
        job_type=args.stage,
        config=tracking_config,
        output_dir=args.output_dir / "wandb",
        tags=["layerwise", "weight-only", "pca{}".format(args.weight_dim), args.stage],
    )
    run_url = getattr(run, "url", None) if run is not None else None

    def save_best(epoch, model) -> None:
        save_layerwise_weight_only_model(
            args.output_dir / "best",
            model,
            training_model_count=len(fit_groups),
            seed=args.seed,
            epochs=epoch,
        )

    try:
        training = train_layerwise_weight_only(
            fit_data,
            None if fixed_epochs is not None else evaluation_data,
            seed=args.seed,
            batch_size=args.batch_size,
            learning_rate=args.learning_rate,
            weight_decay=args.weight_decay,
            gradient_clip_norm=args.gradient_clip_norm,
            max_epochs=args.max_epochs,
            patience=args.patience,
            early_stopping=not args.no_early_stopping,
            fixed_epochs=fixed_epochs,
            device=args.device,
            amp_mode=args.amp,
            wandb_run=run,
            best_checkpoint_callback=None if fixed_epochs is not None else save_best,
        )
        standardized_predictions = predict_layerwise_weight_only(
            training.model,
            evaluation_data,
            batch_size=args.inference_batch_size,
            device=args.device,
            amp_mode=args.amp,
        )
        mean_predictions = enforce_structural_targets(
            standardizer.inverse_transform(standardized_predictions)
        )
        expanded = expand_mean_predictions(
            evaluation_groups, mean_predictions, len(evaluation_samples)
        )
        mean_report = evaluate_arrays(
            mean_targets, mean_predictions, standardizer.scale
        )
        common_report = evaluate_arrays(
            evaluation_targets, expanded, standardizer.scale
        )
        selected_epoch = (
            len(training.history) if fixed_epochs is not None else training.best_epoch
        )
        save_layerwise_weight_only_model(
            args.output_dir,
            training.model,
            training_model_count=len(fit_groups),
            seed=args.seed,
            epochs=selected_epoch,
        )
        standardizer.save(args.output_dir / "target_standardizer.json")
        write_predictions(
            args.output_dir / "predictions.jsonl",
            evaluation_samples,
            expanded,
            method="layerwise_weight_only",
        )
        _write_mean_predictions(
            args.output_dir / "lora_average_predictions.jsonl",
            raw_groups,
            mean_targets,
            mean_predictions,
        )
        write_json(args.output_dir / "metrics.json", common_report)
        write_json(args.output_dir / "metrics_lora_average.json", mean_report)
        write_json(args.output_dir / "training_history.json", training.history)
        run_config = dict(tracking_config)
        run_config.update(
            {
                "schema_version": "bigcomp-run-config-v1",
                "parameter_count": training.model.parameter_count,
                "epochs_trained": len(training.history),
                "selected_epoch": selected_epoch,
                "best_epoch": training.best_epoch,
                "best_validation_curve_nrmse": training.best_validation_curve_nrmse,
                "lora_average_primary_value": _primary(mean_report),
                "per_prompt_primary_value": _primary(common_report),
                "wandb_run_url": run_url,
            }
        )
        write_json(args.output_dir / "run_config.json", run_config)
        update_regression_summary(
            run,
            report=mean_report,
            best_epoch=training.best_epoch,
            best_validation_loss=None,
            artifact_dir=args.output_dir,
        )
        if run is not None:
            run.summary["result/lora_average_macro_cell_nrmse"] = _primary(mean_report)
            run.summary["result/per_prompt_macro_cell_nrmse"] = _primary(common_report)
        print(
            "{}: LoRA-average NRMSE={:.6f}, per-prompt NRMSE={:.6f}".format(
                args.stage, _primary(mean_report), _primary(common_report)
            )
        )
        print("selected_epoch={}, epochs_trained={}".format(selected_epoch, len(training.history)))
        if run_url:
            print("W&B: {}".format(run_url))
        print("Saved artifacts to {}".format(args.output_dir))
    except Exception:
        if run is not None:
            run.finish(exit_code=1)
        raise
    else:
        if run is not None:
            run.finish()


if __name__ == "__main__":
    main()
