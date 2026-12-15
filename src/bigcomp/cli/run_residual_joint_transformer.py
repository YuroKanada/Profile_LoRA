"""Train a Joint Transformer as a residual over a frozen Prompt-only model."""

import argparse
import hashlib
from dataclasses import asdict
from pathlib import Path

import numpy as np

from ..data import load_curve_dataset, load_lora_split, stack_targets
from ..features.clip_text import load_clip_features, load_clip_token_features
from ..features.lora_pca import (
    load_lora_pca_tokens,
    load_pca_artifact_metadata,
    validate_train_eval_pca_pair,
)
from ..io_utils import write_json
from ..joint_training import (
    IndexedJointDataset,
    predict_joint_transformer,
    save_joint_model,
    train_joint_transformer,
)
from ..metrics import evaluate_arrays
from ..models.joint_transformer import JointTransformerConfig
from ..models.residual_joint_transformer import ResidualJointTransformerRegressor
from ..normalization import TargetStandardizer
from ..predictions import write_predictions
from ..prompt_training import load_prompt_model, predict_standardized
from ..targets import enforce_structural_targets
from ..tracking import init_wandb_run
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
        description="Train a frozen-Prompt residual Joint Transformer"
    )
    parser.add_argument("--train-curves", type=Path, required=True)
    parser.add_argument("--test-curves", type=Path)
    parser.add_argument("--prompts", type=Path, required=True)
    parser.add_argument("--train-text-features", type=Path, required=True)
    parser.add_argument("--test-text-features", type=Path)
    parser.add_argument("--train-eos-features", type=Path, required=True)
    parser.add_argument("--test-eos-features", type=Path)
    parser.add_argument("--train-weight-scores", type=Path, required=True)
    parser.add_argument("--test-weight-scores", type=Path)
    parser.add_argument("--category-order", type=Path, required=True)
    parser.add_argument("--prompt-model", type=Path, required=True)
    parser.add_argument("--split", type=Path, required=True)
    parser.add_argument("--stage", choices=("validation", "test"), required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--epochs", type=int)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--gradient-accumulation-steps", type=int, default=4)
    parser.add_argument("--inference-batch-size", type=int, default=16)
    parser.add_argument("--learning-rate", type=float, default=1e-4)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--gradient-clip-norm", type=float, default=1.0)
    parser.add_argument("--dropout", type=float, default=0.1)
    parser.add_argument("--weight-encoder-layers", type=int, default=2)
    parser.add_argument("--joint-encoder-layers", type=int, default=2)
    parser.add_argument("--attention-heads", type=int, default=8)
    parser.add_argument("--feedforward-dim", type=int, default=2048)
    parser.add_argument("--regression-hidden-dim", type=int, default=512)
    parser.add_argument("--max-epochs", type=int, default=50)
    parser.add_argument("--patience", type=int, default=20)
    parser.add_argument("--no-early-stopping", action="store_true")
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
    parser.add_argument("--wandb-group", default="residual-joint-transformer")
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


def _save_branch_artifacts(
    directory: Path,
    model: ResidualJointTransformerRegressor,
    standardized_base: np.ndarray,
    data: IndexedJointDataset,
    targets: np.ndarray,
    samples,
    standardizer: TargetStandardizer,
    *,
    training_sample_count: int,
    training_model_count: int,
    seed: int,
    epoch: int,
    inference_batch_size: int,
    device: str,
    amp: str,
    save_model=save_joint_model,
    method: str = "residual_joint_transformer",
    branch_directory_name: str = "residual_branch",
):
    residual = predict_joint_transformer(
        model,
        data,
        batch_size=inference_batch_size,
        device=device,
        amp_mode=amp,
    )
    standardized_prediction = standardized_base + residual
    prediction = enforce_structural_targets(
        standardizer.inverse_transform(standardized_prediction)
    )
    report = evaluate_arrays(targets, prediction, standardizer.scale)
    branch_dir = directory / branch_directory_name
    save_model(
        branch_dir,
        model,
        training_sample_count=training_sample_count,
        training_model_count=training_model_count,
        seed=seed,
        epochs=epoch,
    )
    standardizer.save(directory / "target_standardizer.json")
    write_predictions(
        directory / "predictions.jsonl",
        samples,
        prediction,
        method=method,
    )
    write_json(directory / "metrics.json", report)
    return report


def run_residual_experiment(
    args,
    *,
    config=None,
    model_factory=ResidualJointTransformerRegressor,
    save_model=save_joint_model,
    method: str = "residual_joint_transformer",
    run_schema: str = "bigcomp-residual-joint-run-v1",
    branch_directory_name: str = "residual_branch",
    tags_prefix: str = "residual-joint",
) -> None:
    """Run the shared frozen-Prompt residual experiment pipeline.

    The data, target and optimization paths are common to residual models.
    ``model_factory`` and ``save_model`` keep architecture-specific model and
    checkpoint schemas isolated while avoiding a second copy of the loader.
    """

    if args.output_dir.exists() and any(args.output_dir.iterdir()):
        raise SystemExit("Output directory is not empty: {}".format(args.output_dir))
    if args.stage == "test":
        required = {
            "--test-curves": args.test_curves,
            "--test-text-features": args.test_text_features,
            "--test-eos-features": args.test_eos_features,
            "--test-weight-scores": args.test_weight_scores,
            "--epochs": args.epochs,
        }
        missing = [name for name, value in required.items() if value is None]
        if missing:
            raise SystemExit("{} required for test".format(", ".join(missing)))
    if args.stage == "validation" and args.epochs is not None:
        raise SystemExit("--epochs is only valid for test")

    if config is None:
        config = JointTransformerConfig(
            weight_encoder_layers=args.weight_encoder_layers,
            joint_encoder_layers=args.joint_encoder_layers,
            num_attention_heads=args.attention_heads,
            feedforward_dim=args.feedforward_dim,
            regression_hidden_dim=args.regression_hidden_dim,
            dropout=args.dropout,
        )
    all_train = load_curve_dataset(args.train_curves, args.prompts)
    split = load_lora_split(args.split, all_train)
    train_tokens, train_token_mask, train_clip_metadata = load_clip_token_features(
        args.train_text_features, all_train
    )
    train_weight_ids = _ordered_model_ids(all_train)
    train_weights, loaded_ids = load_lora_pca_tokens(
        args.train_weight_scores,
        args.category_order,
        requested_model_ids=train_weight_ids,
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
        fit_tokens = train_tokens
        fit_token_mask = train_token_mask
        evaluation_tokens = train_tokens
        evaluation_token_mask = train_token_mask
        fit_token_indices = fit_positions
        evaluation_token_indices = evaluation_positions
        evaluation_weights = train_weights
        evaluation_weight_ids = train_weight_ids
        evaluation_clip_metadata = train_clip_metadata
        evaluation_source = args.train_curves
        train_pca_metadata = load_pca_artifact_metadata(
            args.train_weight_scores, args.category_order
        )
        evaluation_pca_metadata = train_pca_metadata
        transductive_validation_pca = True
        fixed_epochs = None
        fit_eos, fit_eos_metadata = load_clip_features(
            args.train_eos_features, fit_samples
        )
        evaluation_eos, evaluation_eos_metadata = load_clip_features(
            args.train_eos_features, evaluation_samples
        )
    else:
        fit_samples = list(all_train)
        fit_tokens = train_tokens
        fit_token_mask = train_token_mask
        fit_token_indices = None
        evaluation_samples = load_curve_dataset(args.test_curves, args.prompts)
        evaluation_tokens, evaluation_token_mask, evaluation_clip_metadata = (
            load_clip_token_features(args.test_text_features, evaluation_samples)
        )
        evaluation_token_indices = None
        evaluation_weight_ids = _ordered_model_ids(evaluation_samples)
        evaluation_weights, loaded_ids = load_lora_pca_tokens(
            args.test_weight_scores,
            args.category_order,
            requested_model_ids=evaluation_weight_ids,
        )
        if loaded_ids != evaluation_weight_ids:
            raise RuntimeError("Evaluation PCA loader changed model order")
        train_pca_metadata, evaluation_pca_metadata = validate_train_eval_pca_pair(
            args.train_weight_scores,
            args.test_weight_scores,
            args.category_order,
        )
        transductive_validation_pca = False
        evaluation_source = args.test_curves
        fixed_epochs = args.epochs
        fit_eos, fit_eos_metadata = load_clip_features(
            args.train_eos_features, fit_samples
        )
        evaluation_eos, evaluation_eos_metadata = load_clip_features(
            args.test_eos_features, evaluation_samples
        )

    _validate_clip_identity(train_clip_metadata, evaluation_clip_metadata)
    for field in ("model_name", "revision", "max_length", "hidden_size"):
        if fit_eos_metadata.get(field) != evaluation_eos_metadata.get(field):
            raise ValueError("EOS train/evaluation cache mismatch for {}".format(field))
        if fit_eos_metadata.get(field) != train_clip_metadata.get(field):
            raise ValueError("EOS/token cache mismatch for {}".format(field))

    fit_targets = stack_targets(fit_samples)
    evaluation_targets = stack_targets(evaluation_samples)
    standardizer = TargetStandardizer.fit(fit_targets)
    standardized_fit_targets = standardizer.transform(fit_targets).astype(np.float32)
    standardized_evaluation_targets = standardizer.transform(
        evaluation_targets
    ).astype(np.float32)

    prompt_model, prompt_model_metadata = load_prompt_model(args.prompt_model)
    prompt_standardizer = TargetStandardizer.load(
        args.prompt_model / "target_standardizer.json"
    )
    if not _same_standardizer(standardizer, prompt_standardizer):
        raise ValueError("Prompt-only and residual target standardizers differ")
    if prompt_model_metadata["training_sample_count"] != len(fit_samples):
        raise ValueError("Prompt-only checkpoint was trained on a different sample count")
    fit_base = predict_standardized(
        prompt_model, fit_eos, batch_size=256, device=args.device
    ).astype(np.float32)
    evaluation_base = predict_standardized(
        prompt_model, evaluation_eos, batch_size=256, device=args.device
    ).astype(np.float32)

    fit_data = IndexedJointDataset(
        train_weights,
        _sample_weight_indices(fit_samples, train_weight_ids),
        fit_tokens,
        fit_token_mask,
        standardized_fit_targets - fit_base,
        model_config=config,
        sample_text_indices=fit_token_indices,
    )
    evaluation_data = IndexedJointDataset(
        evaluation_weights,
        _sample_weight_indices(evaluation_samples, evaluation_weight_ids),
        evaluation_tokens,
        evaluation_token_mask,
        standardized_evaluation_targets - evaluation_base,
        model_config=config,
        sample_text_indices=evaluation_token_indices,
    )

    args.output_dir.mkdir(parents=True, exist_ok=True)
    run_name = args.wandb_run_name or "residual-joint-{}-seed{}".format(
        args.stage, args.seed
    )
    tracking_config = {
        "method": method,
        "stage": args.stage,
        "seed": args.seed,
        "architecture": {**asdict(config), "scales": list(config.scales)},
        "prompt_model": str(args.prompt_model.resolve()),
        "prompt_model_sha256": _sha256(args.prompt_model / "model.safetensors"),
        "prompt_frozen": True,
        "residual_output_initialization": "zeros",
        "loss": "19-cell masked standardized MSE on final prediction",
        "batch_size": args.batch_size,
        "gradient_accumulation_steps": args.gradient_accumulation_steps,
        "learning_rate": args.learning_rate,
        "weight_decay": args.weight_decay,
        "max_epochs": args.max_epochs,
        "fixed_epochs": fixed_epochs,
        "early_stopping": not args.no_early_stopping,
        "fit_sample_count": len(fit_samples),
        "fit_model_count": len({sample.model_id for sample in fit_samples}),
        "evaluation_sample_count": len(evaluation_samples),
        "evaluation_model_count": len({sample.model_id for sample in evaluation_samples}),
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
        tags=[tags_prefix, "frozen-prompt", "seed-{}".format(args.seed)],
    )
    try:
        initial_model = model_factory(config)
        training = train_joint_transformer(
            fit_data,
            None if fixed_epochs is not None else evaluation_data,
            model_config=config,
            initial_model=initial_model,
            seed=args.seed,
            batch_size=args.batch_size,
            learning_rate=args.learning_rate,
            weight_decay=args.weight_decay,
            gradient_clip_norm=args.gradient_clip_norm,
            gradient_accumulation_steps=args.gradient_accumulation_steps,
            max_epochs=args.max_epochs,
            patience=args.patience,
            early_stopping=not args.no_early_stopping,
            fixed_epochs=fixed_epochs,
            device=args.device,
            amp_mode=args.amp,
            wandb_run=wandb_run,
        )
        saved_epoch = len(training.history) if args.no_early_stopping else training.best_epoch
        final_report = _save_branch_artifacts(
            args.output_dir,
            training.model,
            evaluation_base,
            evaluation_data,
            evaluation_targets,
            evaluation_samples,
            standardizer,
            training_sample_count=len(fit_samples),
            training_model_count=len({sample.model_id for sample in fit_samples}),
            seed=args.seed,
            epoch=saved_epoch,
            inference_batch_size=args.inference_batch_size,
            device=args.device,
            amp=args.amp,
            save_model=save_model,
            method=method,
            branch_directory_name=branch_directory_name,
        )
        best_dir = None
        best_value = None
        if (
            args.no_early_stopping
            and training.best_state_dict is not None
            and training.best_epoch != saved_epoch
        ):
            best_model = model_factory(config)
            best_model.load_state_dict(training.best_state_dict, strict=True)
            best_dir = args.output_dir / "best"
            best_report = _save_branch_artifacts(
                best_dir,
                best_model,
                evaluation_base,
                evaluation_data,
                evaluation_targets,
                evaluation_samples,
                standardizer,
                training_sample_count=len(fit_samples),
                training_model_count=len({sample.model_id for sample in fit_samples}),
                seed=args.seed,
                epoch=training.best_epoch,
                inference_batch_size=args.inference_batch_size,
                device=args.device,
                amp=args.amp,
                save_model=save_model,
                method=method,
                branch_directory_name=branch_directory_name,
            )
            best_value = _primary_value(best_report)
        write_json(args.output_dir / "training_history.json", training.history)
        run_config = dict(tracking_config)
        run_config.update(
            {
                "schema_version": run_schema,
                "train_curves": str(args.train_curves.resolve()),
                "evaluation_curves": str(evaluation_source.resolve()),
                "train_pca": _pca_summary(train_pca_metadata),
                "evaluation_pca": _pca_summary(evaluation_pca_metadata),
                "transductive_validation_pca": transductive_validation_pca,
                "epochs_trained": len(training.history),
                "best_epoch": training.best_epoch,
                "best_validation_curve_nrmse": training.best_validation_curve_nrmse,
                "saved_model_epoch": saved_epoch,
                "best_checkpoint_dir": None if best_dir is None else str(best_dir.resolve()),
                "best_checkpoint_primary_value": best_value,
                "primary_metric": final_report["primary_metric"],
                "final_primary_value": _primary_value(final_report),
                "amp_resolved": training.amp_mode,
            }
        )
        write_json(args.output_dir / "run_config.json", run_config)
        print(
            "{}: final {}={:.6f}, best_epoch={}, best={}".format(
                args.stage,
                final_report["primary_metric"],
                _primary_value(final_report),
                training.best_epoch,
                "n/a" if best_value is None else "{:.6f}".format(best_value),
            )
        )
        print("Saved artifacts to {}".format(args.output_dir))
    except Exception:
        if wandb_run is not None:
            wandb_run.finish(exit_code=1)
        raise
    else:
        if wandb_run is not None:
            wandb_run.finish()


def main() -> None:
    args = build_parser().parse_args()
    run_residual_experiment(args)


if __name__ == "__main__":
    main()
