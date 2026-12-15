"""Train/test the LWLE-pooled + CLIP-EOS direct late-fusion baseline."""

import argparse
from pathlib import Path

from ..data import load_curve_dataset, load_lora_split, select_model_ids, stack_targets
from ..features.clip_text import load_clip_features
from ..features.lora_pca import load_lora_pca_tokens, load_pca_artifact_metadata, validate_train_eval_pca_pair
from ..glnet_training import group_lora_samples
from ..io_utils import write_json
from ..layerwise_weight_training import load_layerwise_weight_only_model
from ..lwle_conditioned_training import LWLEConditionedDataset, predict_lwle_conditioned, save_lwle_conditioned_model, train_lwle_conditioned
from ..metrics import evaluate_arrays
from ..models.lwle_conditioned import LWLEConditionedConfig, LWLEConditionedRegressor
from ..normalization import TargetStandardizer
from ..predictions import write_predictions
from ..targets import enforce_structural_targets
from ..tracking import init_wandb_run, update_regression_summary


def _primary(report: dict) -> float:
    section, name = report["primary_metric"].split(".", 1)
    return float(report[section][name])


def _model_ids(samples):
    return tuple(sorted({sample.model_id for sample in samples}))


def _validate_clip_identity(train_metadata: dict, evaluation_metadata: dict) -> None:
    identity = ("schema_version", "model_name", "revision", "text_encoder_class", "tokenizer_class", "pooling", "max_length", "hidden_size")
    if train_metadata.get("pooling") != "eos" or train_metadata.get("hidden_size") != 768:
        raise ValueError("LWLE-conditioned requires 768-dimensional CLIP EOS features")
    if any(train_metadata.get(key) != evaluation_metadata.get(key) for key in identity):
        raise ValueError("Train/evaluation CLIP feature identities differ")


def _flatten_group_predictions(groups, values, sample_count: int):
    import numpy as np
    output = np.empty((sample_count, 5, 4), dtype=np.float32); covered = np.zeros(sample_count, dtype=bool)
    for group, prediction in zip(groups, values):
        for row, index in enumerate(group.sample_indices):
            output[index] = prediction[row]; covered[index] = True
    if not covered.all():
        raise ValueError("Predictions do not cover all prompt samples")
    return output


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--train-curves", type=Path, required=True); p.add_argument("--test-curves", type=Path)
    p.add_argument("--prompts", type=Path, required=True); p.add_argument("--train-weight-scores", type=Path, required=True); p.add_argument("--test-weight-scores", type=Path)
    p.add_argument("--train-features", type=Path, required=True); p.add_argument("--test-features", type=Path)
    p.add_argument("--category-order", type=Path, required=True); p.add_argument("--split", type=Path, required=True)
    p.add_argument("--lwle-checkpoint", type=Path, required=True); p.add_argument("--stage", choices=("validation", "test"), required=True); p.add_argument("--output-dir", type=Path, required=True)
    p.add_argument("--epochs", type=int); p.add_argument("--max-epochs", type=int, default=50); p.add_argument("--patience", type=int, default=10)
    p.add_argument("--batch-size", type=int, default=4); p.add_argument("--inference-batch-size", type=int, default=8)
    p.add_argument("--encoder-learning-rate", type=float, default=1e-4); p.add_argument("--head-learning-rate", type=float, default=1e-3); p.add_argument("--weight-decay", type=float, default=0.0); p.add_argument("--gradient-clip-norm", type=float, default=1.0)
    p.add_argument("--head-hidden-dims", type=int, nargs=2, default=(512, 256)); p.add_argument("--dropout", type=float, default=0.1)
    p.add_argument("--seed", type=int, default=42); p.add_argument("--device", default="auto"); p.add_argument("--amp", choices=("auto", "none", "float16", "bfloat16"), default="auto")
    p.add_argument("--wandb-project", default="bigcomp-lora")
    p.add_argument("--wandb-entity")
    p.add_argument("--wandb-mode", choices=("online", "offline", "disabled"), default="disabled")
    p.add_argument("--wandb-run-name")
    p.add_argument("--wandb-group", default="lwle-conditioned")
    args = p.parse_args()
    if args.output_dir.exists() and (not args.output_dir.is_dir() or any(args.output_dir.iterdir())):
        raise SystemExit("--output-dir must be new or empty")
    if args.stage == "test" and (args.test_curves is None or args.test_weight_scores is None or args.test_features is None or args.epochs is None or args.epochs <= 0):
        raise SystemExit("test requires test curves/weights/features and positive --epochs")
    if min(args.batch_size, args.inference_batch_size, args.max_epochs, args.patience, args.encoder_learning_rate, args.head_learning_rate, *args.head_hidden_dims) <= 0 or args.weight_decay < 0 or args.gradient_clip_norm <= 0 or not 0 <= args.dropout < 1:
        raise SystemExit("Invalid training argument")

    all_train = load_curve_dataset(args.train_curves, args.prompts); split = load_lora_split(args.split, all_train)
    train_ids = _model_ids(all_train)
    pretrained, checkpoint_metadata = load_layerwise_weight_only_model(args.lwle_checkpoint)
    base_cfg = pretrained.config
    train_weights, loaded_train_ids = load_lora_pca_tokens(args.train_weight_scores, args.category_order, requested_model_ids=train_ids, expected_dim=base_cfg.weight_input_dim)
    if loaded_train_ids != train_ids: raise RuntimeError("Training PCA model order mismatch")
    if args.stage == "validation":
        fit_samples = select_model_ids(all_train, split.train_model_ids); evaluation_samples = select_model_ids(all_train, split.validation_model_ids)
        evaluation_weights, evaluation_ids = train_weights, train_ids; evaluation_scores = args.train_weight_scores; evaluation_features_path = args.train_features; fixed_epochs = None
    else:
        fit_samples = all_train; evaluation_samples = load_curve_dataset(args.test_curves, args.prompts)
        if set(_model_ids(fit_samples)) & set(_model_ids(evaluation_samples)):
            raise ValueError("Train/test LoRA overlap")
        evaluation_ids = _model_ids(evaluation_samples); evaluation_weights, loaded_ids = load_lora_pca_tokens(args.test_weight_scores, args.category_order, requested_model_ids=evaluation_ids, expected_dim=base_cfg.weight_input_dim)
        if loaded_ids != evaluation_ids: raise RuntimeError("Evaluation PCA model order mismatch")
        evaluation_scores = args.test_weight_scores; evaluation_features_path = args.test_features; fixed_epochs = args.epochs
    if args.stage == "validation":
        # Validation is a LoRA-level split of the one train1000 PCA artifact;
        # it is not a separately transformed evaluation artifact.
        train_pca = load_pca_artifact_metadata(
            args.train_weight_scores, args.category_order,
            expected_dim=base_cfg.weight_input_dim,
        )
        evaluation_pca = train_pca
    else:
        train_pca, evaluation_pca = validate_train_eval_pca_pair(
            args.train_weight_scores, evaluation_scores, args.category_order,
            expected_dim=base_cfg.weight_input_dim,
        )
    train_features, train_meta = load_clip_features(args.train_features, all_train); evaluation_features, evaluation_meta = load_clip_features(evaluation_features_path, evaluation_samples); _validate_clip_identity(train_meta, evaluation_meta)
    if args.stage == "validation":
        fit_index = [all_train.index(sample) for sample in fit_samples]; fit_features = train_features[fit_index]
    else:
        fit_features = train_features
    fit_targets, evaluation_targets = stack_targets(fit_samples), stack_targets(evaluation_samples)
    standardizer = TargetStandardizer.fit(fit_targets)
    fit_groups = group_lora_samples(fit_samples, fit_features, standardizer.transform(fit_targets).astype("float32"))
    evaluation_groups = group_lora_samples(evaluation_samples, evaluation_features, standardizer.transform(evaluation_targets).astype("float32"))
    config = LWLEConditionedConfig(weight_encoder=base_cfg, head_hidden_dims=tuple(args.head_hidden_dims), dropout=args.dropout)
    train_data = LWLEConditionedDataset(train_weights, train_ids, fit_groups, model_config=config)
    evaluation_data = LWLEConditionedDataset(evaluation_weights, evaluation_ids, evaluation_groups, model_config=config)
    model = LWLEConditionedRegressor(config); model.load_weight_encoder(pretrained)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    tracking_config = {"method": "lwle_conditioned", "stage": args.stage, "seed": args.seed, "lwle_checkpoint": str(args.lwle_checkpoint), "lwle_checkpoint_training_target": checkpoint_metadata.get("training_target"), "weight_initialization": "selected LWLE encoder and aggregator; fine-tuned", "prompt_features": "DreamShaper 8 frozen CLIP EOS", "fusion": "pooled LWLE + CLIP EOS + normalized scale -> MLP", "encoder_learning_rate": args.encoder_learning_rate, "head_learning_rate": args.head_learning_rate, "weight_decay": args.weight_decay, "fit_model_count": len(fit_groups), "evaluation_model_count": len(evaluation_groups), "pca_category_sha256": train_pca["category_sha256"], "evaluation_pca_schema": evaluation_pca["schema_version"]}
    run = init_wandb_run(project=args.wandb_project, entity=args.wandb_entity, mode=args.wandb_mode, name=args.wandb_run_name or "lwle-conditioned-{}-seed{}".format(args.stage, args.seed), group=args.wandb_group, job_type=args.stage, config=tracking_config, output_dir=args.output_dir / "wandb", tags=["lwle", "conditioned", args.stage])
    try:
        result = train_lwle_conditioned(model, train_data, None if fixed_epochs is not None else evaluation_data, seed=args.seed, batch_size=args.batch_size, encoder_learning_rate=args.encoder_learning_rate, head_learning_rate=args.head_learning_rate, weight_decay=args.weight_decay, gradient_clip_norm=args.gradient_clip_norm, max_epochs=args.max_epochs, patience=args.patience, fixed_epochs=fixed_epochs, device=args.device, amp_mode=args.amp, wandb_run=run)
        standardized = predict_lwle_conditioned(result.model, evaluation_data, batch_size=args.inference_batch_size, device=args.device, amp_mode=args.amp)
        predictions = enforce_structural_targets(standardizer.inverse_transform(_flatten_group_predictions(evaluation_groups, standardized, len(evaluation_samples))))
        report = evaluate_arrays(evaluation_targets, predictions, standardizer.scale)
        selected_epoch = len(result.history) if fixed_epochs is not None else result.best_epoch
        save_lwle_conditioned_model(args.output_dir, result.model, training_model_count=len(fit_groups), seed=args.seed, epochs=selected_epoch)
        standardizer.save(args.output_dir / "target_standardizer.json"); write_predictions(args.output_dir / "predictions.jsonl", evaluation_samples, predictions, method="lwle_conditioned"); write_json(args.output_dir / "metrics.json", report); write_json(args.output_dir / "training_history.json", result.history)
        run_config = dict(tracking_config); run_config.update({"schema_version": "bigcomp-run-config-v1", "parameter_count": result.model.parameter_count, "best_epoch": result.best_epoch, "selected_epoch": selected_epoch, "epochs_trained": len(result.history), "best_validation_curve_nrmse": result.best_validation_curve_nrmse, "primary_value": _primary(report), "amp": result.amp_mode})
        write_json(args.output_dir / "run_config.json", run_config); update_regression_summary(run, report=report, best_epoch=result.best_epoch, best_validation_loss=None, artifact_dir=args.output_dir, amp_mode=result.amp_mode)
        print("{}: {} LoRAs, NRMSE={:.6f}, best_epoch={}, epochs_trained={}".format(args.stage, len(evaluation_groups), _primary(report), result.best_epoch, len(result.history)))
        print("Saved artifacts to {}".format(args.output_dir))
    except Exception:
        if run is not None: run.finish(exit_code=1)
        raise
    else:
        if run is not None: run.finish()


if __name__ == "__main__": main()
