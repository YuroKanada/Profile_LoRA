import hashlib
import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

from bigcomp.cli.run_joint_transformer import main
from bigcomp.cli.run_layerwise_weight_only import main as train_base
from bigcomp.cli.run_weight_first_residual import main as train_weight_first
from bigcomp.constants import METRICS, PROMPT_TYPES, SCALES
from bigcomp.data import (
    create_lora_split,
    load_curve_dataset,
    save_lora_split,
)
from bigcomp.features.clip_text import save_clip_token_features
from bigcomp.predictions import read_prediction_arrays
from bigcomp.weight_first_residual_training import load_weight_first_residual_model


class JointTransformerCliTests(unittest.TestCase):
    def _write_dataset(self, root: Path):
        prompts_path = root / "prompts.jsonl"
        curves_path = root / "curves.jsonl"
        with prompts_path.open("w", encoding="utf-8") as prompts_handle, curves_path.open(
            "w", encoding="utf-8"
        ) as curves_handle:
            for model_index, model_id in enumerate(("m0", "m1")):
                prompts = {
                    prompt_type: "{} prompt {}".format(model_id, prompt_type)
                    for prompt_type in PROMPT_TYPES
                }
                prompts_handle.write(
                    json.dumps({"model_id": model_id, "prompts": prompts}) + "\n"
                )
                for prompt_index, prompt_type in enumerate(PROMPT_TYPES):
                    row = {
                        "model_id": model_id,
                        "prompt_type": prompt_type,
                        "scales": list(SCALES),
                    }
                    for metric_index, metric in enumerate(METRICS):
                        values = [
                            model_index + prompt_index * 0.1 + metric_index + scale
                            for scale in SCALES
                        ]
                        if metric == "dinov3_effect_to_scale0":
                            values[0] = 0.0
                        row["{}_mean".format(metric)] = values
                    curves_handle.write(json.dumps(row) + "\n")
        return curves_path, prompts_path

    def _write_pca(self, root: Path, category_order: Path, dim: int = 512):
        pca_root = root / "pca"
        scores = pca_root / "scores"
        scores.mkdir(parents=True)
        categories = ["layer_{:03d}.".format(index) for index in range(264)]
        category_order.write_text(json.dumps(categories), encoding="utf-8")
        model_ids = np.asarray(["m0", "m1"])
        for index, category in enumerate(categories):
            vectors = np.zeros((2, dim), dtype=np.float32)
            vectors[0, 0] = index / 264.0
            vectors[1, 0] = 1.0 + index / 264.0
            np.savez(
                scores / "{:03d}_{}.npz".format(index, category[:-1]),
                vectors=vectors,
                model_ids=model_ids,
                category=np.asarray(category),
            )
        category_hash = hashlib.sha256(category_order.read_bytes()).hexdigest()
        (pca_root / "run_config.json").write_text(
            json.dumps(
                {
                    "schema_version": "anyrank-alpha-over-rank-pca-v1",
                    "category_count": 264,
                    "category_sha256": category_hash,
                    "requested_components": dim,
                    "model_count": 2,
                    "ids_sha256": "synthetic",
                    "formula": "delta_W = (alpha / rank) * (B @ A)",
                }
            ),
            encoding="utf-8",
        )
        (pca_root / "manifest.jsonl").write_text("{}\n", encoding="utf-8")
        return scores

    def test_validation_stage_writes_common_artifacts(self):
        rng = np.random.default_rng(7)
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            curves, prompts = self._write_dataset(root)
            samples = load_curve_dataset(curves, prompts)
            split_path = root / "split.json"
            save_lora_split(
                split_path,
                create_lora_split(samples, validation_fraction=0.5, seed=42),
            )
            clip_path = root / "clip_tokens.npz"
            clip_tokens = rng.normal(size=(8, 77, 768)).astype(np.float16)
            clip_mask = np.zeros((8, 77), dtype=bool)
            clip_mask[:, :4] = True
            clip_metadata = {
                "schema_version": "bigcomp-clip-token-features-v1",
                "model_name": "synthetic-dreamshaper",
                "revision": "test",
                "text_encoder_class": "CLIPTextModel",
                "tokenizer_class": "CLIPTokenizer",
                "pooling": "none",
                "max_length": 77,
                "hidden_size": 768,
                "feature_layout": "sample,token,hidden",
                "stored_dtype": "float16",
                "attention_mask_semantics": "true_is_valid",
            }
            save_clip_token_features(
                clip_path, samples, clip_tokens, clip_mask, clip_metadata
            )
            category_order = root / "category_order.json"
            scores = self._write_pca(root, category_order)
            output = root / "output"
            arguments = [
                "bigcomp-joint-transformer",
                "--train-curves", str(curves),
                "--prompts", str(prompts),
                "--train-text-features", str(clip_path),
                "--train-weight-scores", str(scores),
                "--category-order", str(category_order),
                "--split", str(split_path),
                "--stage", "validation",
                "--output-dir", str(output),
                "--attention-heads", "2",
                "--feedforward-dim", "16",
                "--regression-hidden-dim", "8",
                "--weight-encoder-layers", "1",
                "--joint-encoder-layers", "1",
                "--dropout", "0",
                "--batch-size", "4",
                "--gradient-accumulation-steps", "1",
                "--inference-batch-size", "4",
                "--max-epochs", "1",
                "--patience", "1",
                "--device", "cpu",
                "--amp", "none",
                "--wandb-mode", "disabled",
            ]
            with patch.object(sys, "argv", arguments):
                main()

            expected_files = {
                "model.safetensors",
                "model_config.json",
                "target_standardizer.json",
                "predictions.jsonl",
                "metrics.json",
                "training_history.json",
                "run_config.json",
            }
            self.assertTrue(expected_files.issubset({path.name for path in output.iterdir()}))
            targets, predictions = read_prediction_arrays(output / "predictions.jsonl")
            self.assertEqual(targets.shape, (4, 5, 4))
            np.testing.assert_array_equal(predictions[:, 0, 3], 0.0)
            run_config = json.loads((output / "run_config.json").read_text())
            self.assertTrue(run_config["transductive_validation_pca"])
            self.assertEqual(run_config["best_epoch"], 1)

    def test_public_weight_first_training_workflow(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            curves, prompts = self._write_dataset(root)
            samples = load_curve_dataset(curves, prompts)
            split = root / "split.json"
            save_lora_split(split, create_lora_split(samples, validation_fraction=0.5, seed=42))
            categories = root / "categories.json"
            scores = self._write_pca(root, categories, dim=128)
            clip = root / "tokens.npz"
            save_clip_token_features(
                clip,
                samples,
                np.random.default_rng(7).normal(size=(8, 77, 768)).astype(np.float16),
                np.ones((8, 77), dtype=bool),
                {
                    "schema_version": "bigcomp-clip-token-features-v1",
                    "model_name": "synthetic-clip",
                    "revision": "test",
                    "text_encoder_class": "CLIPTextModel",
                    "tokenizer_class": "CLIPTokenizer",
                    "pooling": "none",
                    "max_length": 77,
                    "hidden_size": 768,
                    "feature_layout": "sample,token,hidden",
                    "stored_dtype": "float16",
                    "attention_mask_semantics": "true_is_valid",
                },
            )
            common = [
                "--train-curves", str(curves), "--prompts", str(prompts),
                "--train-weight-scores", str(scores), "--category-order", str(categories),
                "--split", str(split), "--stage", "validation", "--device", "cpu",
                "--max-epochs", "1", "--attention-heads", "2", "--feedforward-dim", "16",
                "--regression-hidden-dim", "8",
            ]
            base = root / "base"
            with patch.object(sys, "argv", [
                "bigcomp-train-base", *common, "--output-dir", str(base),
                "--weight-dim", "128", "--weight-encoder-layers", "1",
            ]):
                train_base()
            joint = root / "joint"
            with patch.object(sys, "argv", [
                "bigcomp-train-joint", *common, "--output-dir", str(joint),
                "--base-model", str(base), "--train-text-features", str(clip),
                "--joint-from-base", "--hidden-dim", "16", "--decoder-blocks", "1",
            ]):
                train_weight_first()
            _, metadata = load_weight_first_residual_model(joint)
            self.assertEqual(metadata["training_scheme"], "phase1_then_joint_from_fresh_phase2")
            self.assertEqual(metadata["epochs"], 1)
            self.assertFalse((joint / "wandb").exists())
            _, prediction = read_prediction_arrays(joint / "predictions.jsonl")
            self.assertEqual(prediction.shape, (4, 5, 4))
            np.testing.assert_array_equal(prediction[:, 0, 3], 0)


if __name__ == "__main__":
    unittest.main()
