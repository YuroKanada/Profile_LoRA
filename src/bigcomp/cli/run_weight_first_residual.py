"""Train the Weight-first Residual model with joint optimization."""

import argparse
import hashlib
from dataclasses import asdict
from pathlib import Path

import numpy as np

from ..data import load_curve_dataset, load_lora_split, stack_targets
from ..features.clip_text import load_clip_token_features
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
from ..layerwise_weight_training import load_layerwise_weight_only_model
from ..metrics import evaluate_arrays
from ..models.weight_first_residual import (
    WeightFirstResidualConfig,
    WeightFirstResidualRegressor,
)
from ..normalization import TargetStandardizer
from ..predictions import write_predictions
from ..prompt_training import seed_everything
from ..targets import enforce_structural_targets
from ..tracking import init_wandb_run, update_regression_summary
from ..weight_first_residual_training import (
    WeightFirstResidualDataset,
    predict_weight_first_residual,
    save_weight_first_residual_model,
    train_weight_first_joint_finetune,
)
from .run_joint_transformer import (
    _ordered_model_ids,
    _pca_summary,
    _primary_value,
    _sample_weight_indices,
    _split_samples_with_positions,
    _validate_clip_identity,
)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Train the weight-first prompt residual decoder with joint optimization"
    )
    parser.add_argument("--train-curves", type=Path, required=True)
    parser.add_argument("--test-curves", type=Path)
    parser.add_argument("--prompts", type=Path, required=True)
    parser.add_argument("--train-text-features", type=Path, required=True)
    parser.add_argument("--test-text-features", type=Path)
    parser.add_argument("--train-weight-scores", type=Path, required=True)
    parser.add_argument("--test-weight-scores", type=Path)
    parser.add_argument("--category-order", type=Path, required=True)
    parser.add_argument("--base-model", type=Path, required=True)
    parser.add_argument("--base-standardizer", type=Path)
    parser.add_argument(
        "--freeze-base-branch",
        action="store_true",
        help="Keep the Phase-1 encoder, aggregator, and base head frozen during joint loss training.",
    )
    parser.add_argument("--joint-from-base", action="store_true", help="Use joint initialization from Phase 1 (the default)")
    parser.add_argument("--split", type=Path, required=True)
    parser.add_argument("--stage", choices=("validation", "test"), required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--epochs", type=int)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--gradient-accumulation-steps", type=int, default=4)
    parser.add_argument("--inference-batch-size", type=int, default=16)
    parser.add_argument("--learning-rate", type=float, default=1e-4)
    parser.add_argument("--base-learning-rate", type=float, default=3e-6)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--gradient-clip-norm", type=float, default=1.0)
    parser.add_argument("--hidden-dim", type=int, default=256)
    parser.add_argument("--decoder-blocks", type=int, default=2)
    parser.add_argument("--attention-heads", type=int, default=8)
    parser.add_argument("--feedforward-dim", type=int, default=1024)
    parser.add_argument("--regression-hidden-dim", type=int, default=128)
    parser.add_argument("--dropout", type=float, default=0.1)
    parser.add_argument(
        "--disable-prompt-cross-attention",
        action="store_true",
        help="Ablation: omit prompt-to-scale-query cross-attention in every decoder block.",
    )
    parser.add_argument(
        "--disable-weight-cross-attention",
        action="store_true",
        help="Ablation: omit weight-to-scale-query cross-attention in every decoder block.",
    )
    parser.add_argument("--lambda-final", type=float, default=1.0)
    parser.add_argument("--lambda-base", type=float, default=1.0)
    parser.add_argument("--lambda-residual", type=float, default=1.0)
    parser.add_argument("--lr-scheduler", choices=("none",), default="none")
    parser.add_argument("--max-epochs", type=int, default=50)
    parser.add_argument("--patience", type=int, default=10)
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
    parser.add_argument("--wandb-group", default="weight-first-residual")
    return parser


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _same_standardizer(left: TargetStandardizer, right: TargetStandardizer) -> bool:
    return (
        left.epsilon == right.epsilon
        and np.array_equal(left.mean, right.mean)
        and np.array_equal(left.scale, right.scale)
    )


def _exact_prompt_means(samples, targets: np.ndarray) -> np.ndarray:
    groups = group_weight_only_targets(samples, targets)
    return expand_mean_predictions(groups, mean_target_array(groups), len(samples))


def _component_rows(samples, base, residual_target, residual, final):
    rows = []
    for sample, base_value, target_value, residual_value, final_value in zip(
        samples, base, residual_target, residual, final
    ):
        rows.append(
            {
                "schema_version": "bigcomp-weight-first-components-v1",
                "model_id": sample.model_id,
                "prompt_type": sample.prompt_type,
                "base_prediction": base_value.tolist(),
                "residual_target": target_value.tolist(),
                "residual_prediction": residual_value.tolist(),
                "final_prediction": final_value.tolist(),
            }
        )
    return rows


def main() -> None:
    args = build_parser().parse_args()
    if args.output_dir.exists() and (
        not args.output_dir.is_dir() or any(args.output_dir.iterdir())
    ):
        raise SystemExit("--output-dir must be a new or empty directory")
    if args.stage == "validation" and args.epochs is not None:
        raise SystemExit("--epochs is only valid for test")
    if args.stage == "test":
        required = {
            "--test-curves": args.test_curves,
            "--test-text-features": args.test_text_features,
            "--test-weight-scores": args.test_weight_scores,
            "--epochs": args.epochs,
        }
        missing = [name for name, value in required.items() if value is None]
        if missing:
            raise SystemExit("{} required for test".format(", ".join(missing)))
        if args.epochs <= 0:
            raise SystemExit("--epochs must be positive")
    if min(
        args.batch_size,
        args.gradient_accumulation_steps,
        args.inference_batch_size,
        args.max_epochs,
        args.patience,
    ) <= 0:
        raise SystemExit("Training sizes must be positive")
    if args.base_learning_rate <= 0:
        raise SystemExit("--base-learning-rate must be positive")
    if min(args.lambda_final, args.lambda_base, args.lambda_residual) < 0:
        raise SystemExit("Loss weights must be non-negative")
    if args.lambda_final + args.lambda_base + args.lambda_residual <= 0:
        raise SystemExit("At least one loss weight must be positive")

    base_model, base_metadata = load_layerwise_weight_only_model(args.base_model)
    base_cfg = base_model.config
    if base_cfg.weight_input_dim != 128 or base_cfg.hidden_dim != 128:
        raise ValueError("Phase-1 checkpoint must be the PCA128 ICMR model")
    config = WeightFirstResidualConfig(
        weight_input_dim=base_cfg.weight_input_dim,
        weight_token_dim=base_cfg.hidden_dim,
        num_weight_tokens=base_cfg.num_weight_tokens,
        scales=base_cfg.scales,
        num_metrics=base_cfg.num_metrics,
        hidden_dim=args.hidden_dim,
        decoder_blocks=args.decoder_blocks,
        num_attention_heads=args.attention_heads,
        feedforward_dim=args.feedforward_dim,
        regression_hidden_dim=args.regression_hidden_dim,
        dropout=args.dropout,
        use_prompt_cross_attention=not args.disable_prompt_cross_attention,
        use_weight_cross_attention=not args.disable_weight_cross_attention,
    )

    all_train = load_curve_dataset(args.train_curves, args.prompts)
    split = load_lora_split(args.split, all_train)
    train_text, train_text_mask, train_clip_metadata = load_clip_token_features(
        args.train_text_features, all_train
    )
    train_weight_ids = _ordered_model_ids(all_train)
    train_weights, loaded_ids = load_lora_pca_tokens(
        args.train_weight_scores,
        args.category_order,
        requested_model_ids=train_weight_ids,
        expected_dim=base_cfg.weight_input_dim,
    )
    if loaded_ids != train_weight_ids:
        raise RuntimeError("Training PCA loader changed model order")

    if args.stage == "validation":
        fit_samples, fit_positions = _split_samples_with_positions(
            all_train, split.train_model_ids
        )
        evaluation_samples, evaluation_positions = _split_samples_with_positions(
            all_train, split.validation_model_ids
        )
        fit_text = train_text
        fit_text_mask = train_text_mask
        fit_text_indices = fit_positions
        evaluation_text = train_text
        evaluation_text_mask = train_text_mask
        evaluation_text_indices = evaluation_positions
        evaluation_weights = train_weights
        evaluation_weight_ids = train_weight_ids
        evaluation_clip_metadata = train_clip_metadata
        evaluation_source = args.train_curves
        train_pca = load_pca_artifact_metadata(
            args.train_weight_scores,
            args.category_order,
            expected_dim=base_cfg.weight_input_dim,
        )
        evaluation_pca = train_pca
        fixed_epochs = None
    else:
        fit_samples = list(all_train)
        fit_text = train_text
        fit_text_mask = train_text_mask
        fit_text_indices = None
        evaluation_samples = load_curve_dataset(args.test_curves, args.prompts)
        if {sample.model_id for sample in fit_samples} & {
            sample.model_id for sample in evaluation_samples
        }:
            raise ValueError("Train/test LoRA overlap detected")
        evaluation_text, evaluation_text_mask, evaluation_clip_metadata = (
            load_clip_token_features(args.test_text_features, evaluation_samples)
        )
        evaluation_text_indices = None
        evaluation_weight_ids = _ordered_model_ids(evaluation_samples)
        evaluation_weights, loaded_ids = load_lora_pca_tokens(
            args.test_weight_scores,
            args.category_order,
            requested_model_ids=evaluation_weight_ids,
            expected_dim=base_cfg.weight_input_dim,
        )
        if loaded_ids != evaluation_weight_ids:
            raise RuntimeError("Evaluation PCA loader changed model order")
        train_pca, evaluation_pca = validate_train_eval_pca_pair(
            args.train_weight_scores,
            args.test_weight_scores,
            args.category_order,
            expected_dim=base_cfg.weight_input_dim,
        )
        evaluation_source = args.test_curves
        fixed_epochs = args.epochs

    clip_identity = _validate_clip_identity(
        train_clip_metadata, evaluation_clip_metadata
    )
    fit_targets = stack_targets(fit_samples)
    evaluation_targets = stack_targets(evaluation_samples)
    standardizer = TargetStandardizer.fit(fit_targets)
    standardizer_path = args.base_standardizer
    if standardizer_path is None:
        candidates = (
            args.base_model / "target_standardizer.json",
            args.base_model.parent / "target_standardizer.json",
        )
        standardizer_path = next((path for path in candidates if path.is_file()), None)
    if standardizer_path is None or not standardizer_path.is_file():
        raise FileNotFoundError("Could not locate Phase-1 target_standardizer.json")
    base_standardizer = TargetStandardizer.load(standardizer_path)
    if not _same_standardizer(standardizer, base_standardizer):
        raise ValueError("Phase-1 checkpoint and Phase-2 fit standardizers differ")

    fit_model_count = len({sample.model_id for sample in fit_samples})
    if int(base_metadata.get("training_model_count", -1)) != fit_model_count:
        raise ValueError("Phase-1 checkpoint was trained on a different LoRA count")

    fit_means = _exact_prompt_means(fit_samples, fit_targets)
    evaluation_means = _exact_prompt_means(evaluation_samples, evaluation_targets)
    fit_residual_raw = fit_targets - fit_means
    evaluation_residual_raw = evaluation_targets - evaluation_means
    fit_residual_std = (fit_residual_raw / standardizer.scale).astype(np.float32)
    evaluation_residual_std = (
        evaluation_residual_raw / standardizer.scale
    ).astype(np.float32)
    fit_final_std = standardizer.transform(fit_targets).astype(np.float32)
    evaluation_final_std = standardizer.transform(evaluation_targets).astype(np.float32)

    fit_data = WeightFirstResidualDataset(
        train_weights,
        _sample_weight_indices(fit_samples, train_weight_ids),
        fit_text,
        fit_text_mask,
        fit_residual_std,
        final_targets=fit_final_std,
        model_config=config,
        sample_text_indices=fit_text_indices,
    )
    evaluation_data = WeightFirstResidualDataset(
        evaluation_weights,
        _sample_weight_indices(evaluation_samples, evaluation_weight_ids),
        evaluation_text,
        evaluation_text_mask,
        evaluation_residual_std,
        final_targets=evaluation_final_std,
        model_config=config,
        sample_text_indices=evaluation_text_indices,
    )

    args.output_dir.mkdir(parents=True, exist_ok=True)
    base_state_path = args.base_model / "model.safetensors"
    base_hash = _sha256(base_state_path)
    training_scheme = "phase1_then_joint_from_fresh_phase2"
    tracking_config = {
        "method": "weight_first_residual_joint_from_base",
        "training_scheme": training_scheme,
        "stage": args.stage,
        "seed": args.seed,
        "architecture": {**asdict(config), "scales": list(config.scales)},
        "base_model": str(args.base_model.resolve()),
        "base_model_sha256": base_hash,
        "base_frozen": args.freeze_base_branch,
        "base_encoder_tokens_shared": True,
        "residual_teacher": (
            "Y_prompt - exact_prompt_mean_Y"
            if args.lambda_residual > 0
            else "none (residual branch receives final-loss gradients only)"
        ),
        "residual_output_initialization": "zeros",
        "selection_metric": "final individual-prompt curve NRMSE",
        "batch_size": args.batch_size,
        "gradient_accumulation_steps": args.gradient_accumulation_steps,
        "effective_batch_size": args.batch_size * args.gradient_accumulation_steps,
        "learning_rate": args.learning_rate,
        "base_learning_rate": args.base_learning_rate,
        "lr_scheduler": args.lr_scheduler,
        "weight_decay": args.weight_decay,
        "joint_from_base": True,
        "freeze_base_branch": args.freeze_base_branch,
        "loss_weights": {
            "final": args.lambda_final,
            "base": args.lambda_base,
            "residual": args.lambda_residual,
        },
        "max_epochs": args.max_epochs,
        "patience": args.patience,
        "fixed_epochs": fixed_epochs,
        "fit_sample_count": len(fit_samples),
        "fit_model_count": fit_model_count,
        "evaluation_sample_count": len(evaluation_samples),
        "evaluation_model_count": len({s.model_id for s in evaluation_samples}),
        "clip_identity": clip_identity,
    }
    run_name = args.wandb_run_name or "weight-first-residual-{}-seed{}".format(
        args.stage, args.seed
    )
    run = init_wandb_run(
        project=args.wandb_project,
        entity=args.wandb_entity,
        mode=args.wandb_mode,
        name=run_name,
        group=args.wandb_group,
        job_type=args.stage,
        config=tracking_config,
        output_dir=args.output_dir / "wandb",
        tags=[
            "weight-first-residual",
            "joint-from-base",
            "pca128",
            args.stage,
        ],
    )
    run_url = getattr(run, "url", None) if run is not None else None

    try:
        seed_everything(args.seed)
        model = WeightFirstResidualRegressor(base_model, config)
        training = train_weight_first_joint_finetune(
            model,
            fit_data,
            None if fixed_epochs is not None else evaluation_data,
            seed=args.seed,
            batch_size=args.batch_size,
            residual_learning_rate=args.learning_rate,
            base_learning_rate=args.base_learning_rate,
            weight_decay=args.weight_decay,
            gradient_clip_norm=args.gradient_clip_norm,
            gradient_accumulation_steps=args.gradient_accumulation_steps,
            lambda_final=args.lambda_final,
            lambda_base=args.lambda_base,
            lambda_residual=args.lambda_residual,
            freeze_base_branch=args.freeze_base_branch,
            max_epochs=args.max_epochs,
            patience=args.patience,
            fixed_epochs=fixed_epochs,
            device=args.device,
            amp_mode=args.amp,
            wandb_run=run,
        )
        base_std, residual_std, final_std = predict_weight_first_residual(
            training.model,
            evaluation_data,
            batch_size=args.inference_batch_size,
            device=args.device,
            amp_mode=args.amp,
        )
        base_prediction = enforce_structural_targets(
            standardizer.inverse_transform(base_std)
        )
        residual_prediction = residual_std * standardizer.scale
        residual_prediction[:, 0, len(standardizer.scale[0]) - 1] = 0.0
        final_prediction = enforce_structural_targets(
            standardizer.inverse_transform(final_std)
        )
        final_report = evaluate_arrays(
            evaluation_targets, final_prediction, standardizer.scale
        )
        base_report = evaluate_arrays(
            evaluation_targets, base_prediction, standardizer.scale
        )
        residual_report = evaluate_arrays(
            evaluation_residual_raw, residual_prediction, standardizer.scale
        )
        selected_epoch = (
            len(training.history) if fixed_epochs is not None else training.best_epoch
        )
        save_weight_first_residual_model(
            args.output_dir,
            training.model,
            training_sample_count=len(fit_samples),
            training_model_count=fit_model_count,
            seed=args.seed,
            epochs=selected_epoch,
            base_checkpoint=args.base_model,
            base_checkpoint_sha256=base_hash,
            training_scheme=training_scheme,
            loss_weights={
                "final": args.lambda_final,
                "base": args.lambda_base,
                "residual": args.lambda_residual,
            },
        )
        standardizer.save(args.output_dir / "target_standardizer.json")
        write_predictions(
            args.output_dir / "predictions.jsonl",
            evaluation_samples,
            final_prediction,
            method="weight_first_residual",
        )
        write_jsonl(
            args.output_dir / "component_predictions.jsonl",
            _component_rows(
                evaluation_samples,
                base_prediction,
                evaluation_residual_raw,
                residual_prediction,
                final_prediction,
            ),
        )
        write_json(args.output_dir / "metrics.json", final_report)
        write_json(args.output_dir / "metrics_base.json", base_report)
        write_json(args.output_dir / "metrics_residual.json", residual_report)
        write_json(args.output_dir / "training_history.json", training.history)
        run_config = dict(tracking_config)
        run_config.update(
            {
                "schema_version": "bigcomp-weight-first-residual-run-v1",
                "train_curves": str(args.train_curves.resolve()),
                "evaluation_curves": str(Path(evaluation_source).resolve()),
                "train_pca": _pca_summary(train_pca),
                "evaluation_pca": _pca_summary(evaluation_pca),
                "parameter_count": training.model.parameter_count,
                "trainable_parameter_count": training.model.trainable_parameter_count,
                "epochs_trained": len(training.history),
                "best_epoch": training.best_epoch,
                "best_validation_curve_nrmse": training.best_validation_curve_nrmse,
                "selected_epoch": selected_epoch,
                "final_primary_value": _primary_value(final_report),
                "base_primary_value": _primary_value(base_report),
                "residual_primary_value": _primary_value(residual_report),
                "amp_resolved": training.amp_mode,
                "wandb_run_url": run_url,
            }
        )
        write_json(args.output_dir / "run_config.json", run_config)
        update_regression_summary(
            run,
            report=final_report,
            best_epoch=training.best_epoch,
            best_validation_loss=None,
            artifact_dir=args.output_dir,
            amp_mode=training.amp_mode,
        )
        print(
            "{}: final NRMSE={:.6f}, base={:.6f}, residual={:.6f}".format(
                args.stage,
                _primary_value(final_report),
                _primary_value(base_report),
                _primary_value(residual_report),
            )
        )
        print(
            "best_epoch={}, epochs_trained={}".format(
                training.best_epoch, len(training.history)
            )
        )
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
