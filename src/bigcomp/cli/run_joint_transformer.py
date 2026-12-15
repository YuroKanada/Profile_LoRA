import argparse
import hashlib
from dataclasses import asdict
from pathlib import Path
from typing import Dict, Sequence, Tuple

import numpy as np

from ..data import CurveSample, load_curve_dataset, load_lora_split, stack_targets
from ..features.clip_text import CLIP_TOKEN_SCHEMA, load_clip_token_features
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
from ..models.joint_transformer import (
    EMBEDDING_INIT_STD,
    JointTransformerConfig,
    JointTransformerRegressor,
)
from ..normalization import TargetStandardizer
from ..predictions import write_predictions
from ..targets import enforce_structural_targets
from ..tracking import init_wandb_run


CLIP_IDENTITY_FIELDS = (
    "schema_version",
    "model_name",
    "revision",
    "text_encoder_class",
    "tokenizer_class",
    "pooling",
    "max_length",
    "hidden_size",
    "feature_layout",
    "stored_dtype",
    "attention_mask_semantics",
)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Train and evaluate the proposed prompt/LoRA Joint Transformer"
    )
    parser.add_argument("--train-curves", type=Path, required=True)
    parser.add_argument("--test-curves", type=Path)
    parser.add_argument("--prompts", type=Path, required=True)
    parser.add_argument("--train-text-features", type=Path, required=True)
    parser.add_argument("--test-text-features", type=Path)
    parser.add_argument("--train-weight-scores", type=Path, required=True)
    parser.add_argument("--test-weight-scores", type=Path)
    parser.add_argument("--category-order", type=Path, required=True)
    parser.add_argument("--split", type=Path, required=True)
    parser.add_argument("--stage", choices=("validation", "test"), required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--gradient-accumulation-steps", type=int, default=4)
    parser.add_argument("--inference-batch-size", type=int, default=16)
    parser.add_argument("--learning-rate", type=float, default=1e-4)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--gradient-clip-norm", type=float, default=1.0)
    parser.add_argument("--dropout", type=float, default=0.1)
    parser.add_argument(
        "--hidden-dim",
        type=int,
        default=512,
        help="Joint width; must remain 512 so PCA weight tokens need no projection",
    )
    parser.add_argument("--weight-encoder-layers", type=int, default=4)
    parser.add_argument("--joint-encoder-layers", type=int, default=3)
    parser.add_argument("--attention-heads", type=int, default=8)
    parser.add_argument("--feedforward-dim", type=int, default=2048)
    parser.add_argument("--regression-hidden-dim", type=int, default=512)
    parser.add_argument("--max-epochs", type=int, default=100)
    parser.add_argument("--patience", type=int, default=20)
    parser.add_argument(
        "--no-early-stopping",
        action="store_true",
        help="Run every validation epoch and save the final-epoch model",
    )
    parser.add_argument(
        "--epochs", type=int, help="Required for test stage: fixed full-train epoch count"
    )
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
    parser.add_argument(
        "--wandb-group", default="joint-transformer-dreamshaper8-pca512"
    )
    return parser


def _validate_args(args: argparse.Namespace) -> None:
    positive = {
        "--batch-size": args.batch_size,
        "--gradient-accumulation-steps": args.gradient_accumulation_steps,
        "--inference-batch-size": args.inference_batch_size,
        "--learning-rate": args.learning_rate,
        "--gradient-clip-norm": args.gradient_clip_norm,
        "--max-epochs": args.max_epochs,
        "--patience": args.patience,
    }
    invalid = [name for name, value in positive.items() if value <= 0]
    if invalid:
        raise SystemExit("These arguments must be positive: {}".format(", ".join(invalid)))
    if args.weight_decay < 0:
        raise SystemExit("--weight-decay must be non-negative")
    if not 0.0 <= args.dropout < 1.0:
        raise SystemExit("--dropout must be in [0, 1)")
    if args.stage == "test":
        if args.no_early_stopping:
            raise SystemExit("--no-early-stopping is only meaningful for validation")
        required = {
            "--test-curves": args.test_curves,
            "--test-text-features": args.test_text_features,
            "--test-weight-scores": args.test_weight_scores,
            "--epochs": args.epochs,
        }
        missing = [name for name, value in required.items() if value is None]
        if missing:
            raise SystemExit("{} required for --stage test".format(", ".join(missing)))
        if args.epochs <= 0:
            raise SystemExit("--epochs must be positive")


def _ordered_model_ids(samples: Sequence[CurveSample]) -> Tuple[str, ...]:
    return tuple(sorted({sample.model_id for sample in samples}))


def _sample_weight_indices(
    samples: Sequence[CurveSample], weight_model_ids: Sequence[str]
) -> np.ndarray:
    if len(set(weight_model_ids)) != len(weight_model_ids):
        raise ValueError("weight_model_ids must be unique")
    index = {str(model_id): row for row, model_id in enumerate(weight_model_ids)}
    missing = sorted({sample.model_id for sample in samples} - set(index))
    if missing:
        raise ValueError("Samples are missing PCA weights for model_ids: {}".format(missing))
    return np.fromiter(
        (index[sample.model_id] for sample in samples),
        dtype=np.int64,
        count=len(samples),
    )


def _split_samples_with_positions(
    samples: Sequence[CurveSample], selected_model_ids: Sequence[str]
) -> Tuple[list, np.ndarray]:
    selected = set(selected_model_ids)
    positions = np.asarray(
        [index for index, sample in enumerate(samples) if sample.model_id in selected],
        dtype=np.int64,
    )
    return [samples[int(index)] for index in positions], positions


def _validate_clip_identity(train: dict, evaluation: dict) -> Dict[str, object]:
    for field in CLIP_IDENTITY_FIELDS:
        if field not in train or field not in evaluation:
            raise ValueError("Missing CLIP cache identity field: {}".format(field))
        if train[field] != evaluation[field]:
            raise ValueError("Train/evaluation CLIP cache mismatch for {}".format(field))
    if train["schema_version"] != CLIP_TOKEN_SCHEMA:
        raise ValueError("Joint Transformer requires token-level CLIP features")
    expected = {
        "pooling": "none",
        "max_length": 77,
        "hidden_size": 768,
        "feature_layout": "sample,token,hidden",
        "stored_dtype": "float16",
        "attention_mask_semantics": "true_is_valid",
    }
    for field, value in expected.items():
        if train.get(field) != value:
            raise ValueError("Unexpected CLIP cache {}: {!r}".format(field, train.get(field)))
    return {field: train[field] for field in CLIP_IDENTITY_FIELDS}


def _architecture_dict(config: JointTransformerConfig) -> dict:
    value = asdict(config)
    value["scales"] = list(config.scales)
    return value


def _pca_summary(metadata: dict) -> dict:
    return {key: value for key, value in metadata.items() if key != "run_config"}


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _primary_value(report: dict) -> float:
    section, name = report["primary_metric"].split(".", 1)
    return float(report[section][name])


def main() -> None:
    args = build_parser().parse_args()
    _validate_args(args)
    if args.output_dir.exists():
        if not args.output_dir.is_dir():
            raise SystemExit("--output-dir is not a directory: {}".format(args.output_dir))
        if any(args.output_dir.iterdir()):
            raise SystemExit(
                "Output directory is not empty; choose a new path: {}".format(
                    args.output_dir
                )
            )

    config = JointTransformerConfig(
        hidden_dim=args.hidden_dim,
        weight_encoder_layers=args.weight_encoder_layers,
        joint_encoder_layers=args.joint_encoder_layers,
        num_attention_heads=args.attention_heads,
        feedforward_dim=args.feedforward_dim,
        regression_hidden_dim=args.regression_hidden_dim,
        dropout=args.dropout,
    )
    all_train = load_curve_dataset(args.train_curves, args.prompts)
    split = load_lora_split(args.split, all_train)

    train_text, train_text_mask, train_clip_metadata = load_clip_token_features(
        args.train_text_features, all_train
    )
    train_weight_ids = _ordered_model_ids(all_train)
    train_weights, loaded_train_weight_ids = load_lora_pca_tokens(
        args.train_weight_scores,
        args.category_order,
        requested_model_ids=train_weight_ids,
    )
    if loaded_train_weight_ids != train_weight_ids:
        raise RuntimeError("Training PCA loader did not preserve requested model order")

    if args.stage == "validation":
        fit_samples, fit_text_indices = _split_samples_with_positions(
            all_train, split.train_model_ids
        )
        evaluation_samples, evaluation_text_indices = _split_samples_with_positions(
            all_train, split.validation_model_ids
        )
        evaluation_text = train_text
        evaluation_text_mask = train_text_mask
        evaluation_weights = train_weights
        evaluation_weight_ids = train_weight_ids
        evaluation_clip_metadata = train_clip_metadata
        fit_text_base = train_text
        fit_text_mask_base = train_text_mask
        fixed_epochs = None
        evaluation_source = args.train_curves
        evaluation_text_source = args.train_text_features
        evaluation_weight_source = args.train_weight_scores
        train_pca_metadata = load_pca_artifact_metadata(
            args.train_weight_scores, args.category_order
        )
        if train_pca_metadata["schema_version"] != "anyrank-alpha-over-rank-pca-v1":
            raise ValueError(
                "Unexpected training PCA schema: {}".format(
                    train_pca_metadata["schema_version"]
                )
            )
        evaluation_pca_metadata = train_pca_metadata
        transductive_validation_pca = True
    else:
        fit_samples = list(all_train)
        fit_text_indices = None
        fit_text_base = train_text
        fit_text_mask_base = train_text_mask
        evaluation_samples = load_curve_dataset(args.test_curves, args.prompts)
        overlap = sorted(
            {sample.model_id for sample in fit_samples}
            & {sample.model_id for sample in evaluation_samples}
        )
        if overlap:
            raise ValueError("Train/test LoRA overlap detected: {}".format(overlap))
        evaluation_text, evaluation_text_mask, evaluation_clip_metadata = (
            load_clip_token_features(args.test_text_features, evaluation_samples)
        )
        evaluation_text_indices = None
        evaluation_weight_ids = _ordered_model_ids(evaluation_samples)
        evaluation_weights, loaded_evaluation_weight_ids = load_lora_pca_tokens(
            args.test_weight_scores,
            args.category_order,
            requested_model_ids=evaluation_weight_ids,
        )
        if loaded_evaluation_weight_ids != evaluation_weight_ids:
            raise RuntimeError("Evaluation PCA loader did not preserve requested model order")
        fixed_epochs = args.epochs
        evaluation_source = args.test_curves
        evaluation_text_source = args.test_text_features
        evaluation_weight_source = args.test_weight_scores
        train_pca_metadata, evaluation_pca_metadata = validate_train_eval_pca_pair(
            args.train_weight_scores,
            args.test_weight_scores,
            args.category_order,
        )
        transductive_validation_pca = False

    clip_identity = _validate_clip_identity(
        train_clip_metadata, evaluation_clip_metadata
    )
    if train_pca_metadata["model_count"] != len(train_weight_ids):
        raise ValueError("Training PCA metadata model_count does not match loaded IDs")
    if evaluation_pca_metadata["model_count"] != len(evaluation_weight_ids):
        raise ValueError("Evaluation PCA metadata model_count does not match loaded IDs")

    fit_targets = stack_targets(fit_samples)
    evaluation_targets = stack_targets(evaluation_samples)
    standardizer = TargetStandardizer.fit(fit_targets)
    standardized_fit_targets = standardizer.transform(fit_targets)
    standardized_evaluation_targets = standardizer.transform(evaluation_targets)

    fit_data = IndexedJointDataset(
        train_weights,
        _sample_weight_indices(fit_samples, train_weight_ids),
        fit_text_base,
        fit_text_mask_base,
        standardized_fit_targets,
        model_config=config,
        sample_text_indices=fit_text_indices,
    )
    evaluation_data = IndexedJointDataset(
        evaluation_weights,
        _sample_weight_indices(evaluation_samples, evaluation_weight_ids),
        evaluation_text,
        evaluation_text_mask,
        standardized_evaluation_targets,
        model_config=config,
        sample_text_indices=evaluation_text_indices,
    )

    args.output_dir.mkdir(parents=True, exist_ok=True)
    run_name = args.wandb_run_name or "joint-transformer-{}-seed{}".format(
        args.stage, args.seed
    )
    tracking_config = {
        "method": "joint_transformer",
        "stage": args.stage,
        "seed": args.seed,
        "architecture": _architecture_dict(config),
        "batch_size": args.batch_size,
        "gradient_accumulation_steps": args.gradient_accumulation_steps,
        "effective_batch_size": args.batch_size * args.gradient_accumulation_steps,
        "inference_batch_size": args.inference_batch_size,
        "learning_rate": args.learning_rate,
        "weight_decay": args.weight_decay,
        "gradient_clip_norm": args.gradient_clip_norm,
        "learned_embedding_initialization": {
            "distribution": "normal",
            "mean": 0.0,
            "std": EMBEDDING_INIT_STD,
            "parameters": [
                "weight_layer_position",
                "text_position",
                "modality_type",
                "scale_queries",
            ],
        },
        "max_epochs": args.max_epochs,
        "patience": args.patience,
        "early_stopping": not args.no_early_stopping,
        "fixed_epochs": fixed_epochs,
        "amp_requested": args.amp,
        "fit_sample_count": len(fit_samples),
        "fit_model_count": len({sample.model_id for sample in fit_samples}),
        "evaluation_sample_count": len(evaluation_samples),
        "evaluation_model_count": len({sample.model_id for sample in evaluation_samples}),
        "clip_identity": clip_identity,
        "pca_category_sha256": train_pca_metadata["category_sha256"],
        "transductive_validation_pca": transductive_validation_pca,
        "loss": "19-cell masked standardized MSE",
        "excluded_loss_cell": "scale=0.0,dinov3_effect_to_scale0",
        "split": str(args.split.resolve()),
        "split_sha256": _sha256(args.split),
    }
    tags = [
        "joint-transformer",
        "dreamshaper-8",
        "lora-pca512",
        "layer-wise",
        args.stage,
        "seed-{}".format(args.seed),
    ]
    if transductive_validation_pca:
        tags.append("transductive-pca")
    wandb_run = init_wandb_run(
        project=args.wandb_project,
        entity=args.wandb_entity,
        mode=args.wandb_mode,
        name=run_name,
        group=args.wandb_group,
        job_type=args.stage,
        config=tracking_config,
        output_dir=args.output_dir / "wandb",
        tags=tags,
    )
    run_url = getattr(wandb_run, "url", None) if wandb_run is not None else None

    try:
        training = train_joint_transformer(
            fit_data,
            None if fixed_epochs is not None else evaluation_data,
            model_config=config,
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
        standardized_predictions = predict_joint_transformer(
            training.model,
            evaluation_data,
            batch_size=args.inference_batch_size,
            device=args.device,
            amp_mode=args.amp,
        )
        predictions = enforce_structural_targets(
            standardizer.inverse_transform(standardized_predictions)
        )
        report = evaluate_arrays(evaluation_targets, predictions, standardizer.scale)
        primary_value = _primary_value(report)
        saved_model_epoch = (
            len(training.history) if args.no_early_stopping else training.best_epoch
        )

        save_joint_model(
            args.output_dir,
            training.model,
            training_sample_count=len(fit_samples),
            training_model_count=len({sample.model_id for sample in fit_samples}),
            seed=args.seed,
            epochs=saved_model_epoch,
        )
        standardizer.save(args.output_dir / "target_standardizer.json")
        write_predictions(
            args.output_dir / "predictions.jsonl",
            evaluation_samples,
            predictions,
            method="joint_transformer",
        )
        write_json(args.output_dir / "metrics.json", report)
        write_json(args.output_dir / "training_history.json", training.history)

        best_checkpoint_dir = None
        best_checkpoint_primary_value = None
        if (
            args.no_early_stopping
            and training.best_state_dict is not None
            and training.best_epoch != saved_model_epoch
        ):
            # Keep the root checkpoint backward-compatible as the final epoch,
            # while also retaining the best validation state from the complete
            # run.  This does not alter optimization or stop training early.
            best_checkpoint_dir = args.output_dir / "best"
            best_model = JointTransformerRegressor(config)
            best_model.load_state_dict(training.best_state_dict, strict=True)
            best_model.eval()
            best_standardized_predictions = predict_joint_transformer(
                best_model,
                evaluation_data,
                batch_size=args.inference_batch_size,
                device=args.device,
                amp_mode=args.amp,
            )
            best_predictions = enforce_structural_targets(
                standardizer.inverse_transform(best_standardized_predictions)
            )
            best_report = evaluate_arrays(
                evaluation_targets,
                best_predictions,
                standardizer.scale,
            )
            best_checkpoint_primary_value = _primary_value(best_report)
            save_joint_model(
                best_checkpoint_dir,
                best_model,
                training_sample_count=len(fit_samples),
                training_model_count=len({sample.model_id for sample in fit_samples}),
                seed=args.seed,
                epochs=training.best_epoch,
            )
            standardizer.save(best_checkpoint_dir / "target_standardizer.json")
            write_predictions(
                best_checkpoint_dir / "predictions.jsonl",
                evaluation_samples,
                best_predictions,
                method="joint_transformer",
            )
            write_json(best_checkpoint_dir / "metrics.json", best_report)

        import torch

        run_config = dict(tracking_config)
        run_config.update(
            {
                "schema_version": "bigcomp-joint-transformer-run-v1",
                "train_curves": str(args.train_curves.resolve()),
                "evaluation_curves": str(evaluation_source.resolve()),
                "prompts": str(args.prompts.resolve()),
                "train_text_features": str(args.train_text_features.resolve()),
                "evaluation_text_features": str(evaluation_text_source.resolve()),
                "train_weight_scores": str(args.train_weight_scores.resolve()),
                "evaluation_weight_scores": str(evaluation_weight_source.resolve()),
                "category_order": str(args.category_order.resolve()),
                "train_pca": _pca_summary(train_pca_metadata),
                "evaluation_pca": _pca_summary(evaluation_pca_metadata),
                "validation_pca_note": (
                    "The 1000-LoRA PCA basis includes the 200 validation LoRAs; "
                    "this is unsupervised transductive preprocessing."
                    if transductive_validation_pca
                    else None
                ),
                "epochs_trained": len(training.history),
                "best_epoch": training.best_epoch,
                "best_validation_curve_nrmse": training.best_validation_curve_nrmse,
                "saved_model_epoch": saved_model_epoch,
                "best_checkpoint_dir": (
                    str(best_checkpoint_dir.resolve())
                    if best_checkpoint_dir is not None
                    else None
                ),
                "best_checkpoint_primary_value": best_checkpoint_primary_value,
                "amp_resolved": training.amp_mode,
                "torch_version": torch.__version__,
                "cuda_version": torch.version.cuda,
                "determinism": "fixed RNG seeds; deterministic CUDA kernels not forced",
                "primary_metric": report["primary_metric"],
                "wandb_mode": args.wandb_mode,
                "wandb_run_url": run_url,
            }
        )
        write_json(args.output_dir / "run_config.json", run_config)

        print(
            "{}: fit {} samples, evaluated {} samples, {}={:.6f}".format(
                args.stage,
                len(fit_samples),
                len(evaluation_samples),
                report["primary_metric"],
                primary_value,
            )
        )
        print(
            "best_epoch={}, epochs_trained={}, amp={}".format(
                training.best_epoch, len(training.history), training.amp_mode
            )
        )
        if best_checkpoint_dir is not None:
            print(
                "best checkpoint: {}={:.6f} saved to {}".format(
                    report["primary_metric"],
                    best_checkpoint_primary_value,
                    best_checkpoint_dir,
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
