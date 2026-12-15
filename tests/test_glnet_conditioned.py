import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch
from safetensors.torch import save_file

from bigcomp.constants import PROMPT_TYPES
from bigcomp.cli.run_glnet_conditioned import main as glnet_main
from bigcomp.cli.run_glnet_weight_only import main as weight_only_main
from bigcomp.data import CurveSample, create_lora_split, save_lora_split
from bigcomp.features.clip_text import save_clip_features
from bigcomp.features.lora_factors import RawLoraRepository
from bigcomp.glnet_training import (
    group_lora_samples,
    load_glnet_model,
    predict_glnet_conditioned,
    save_glnet_model,
    train_glnet_conditioned,
)
from bigcomp.glnet_weight_training import (
    expand_mean_predictions,
    group_weight_only_targets,
    load_glnet_weight_only_model,
    predict_glnet_weight_only,
    save_glnet_weight_only_model,
    train_glnet_weight_only,
)
from bigcomp.models.glnet_conditioned import (
    GLInvariantLayerScalars,
    GLNetConditionedConfig,
    GLNetConditionedRegressor,
    GLNetWeightOnlyConfig,
    GLNetWeightOnlyRegressor,
)


def tiny_config():
    return GLNetConditionedConfig(
        layer_names=("layer_a.", "layer_b."),
        output_dims=(3, 3),
        input_dims=(4, 4),
        equivariant_hidden_dim=3,
        invariant_hidden_dim=5,
        conditioned_hidden_dims=(8, 6),
        dropout=0.0,
    )


def factors(rank_a=2, rank_b=1):
    generator = torch.Generator().manual_seed(7)
    return [
        (
            torch.randn(3, rank_a, generator=generator),
            torch.randn(4, rank_a, generator=generator),
            0.5,
        ),
        (
            torch.randn(3, rank_b, generator=generator),
            torch.randn(4, rank_b, generator=generator),
            2.0,
        ),
    ]


def tiny_weight_config():
    return GLNetWeightOnlyConfig(
        layer_names=("layer_a.", "layer_b."),
        output_dims=(3, 3),
        input_dims=(4, 4),
        equivariant_hidden_dim=3,
        invariant_hidden_dim=5,
    )


class GLNetArchitectureTests(unittest.TestCase):
    def test_layer_scalars_are_gl_rank_basis_invariant(self):
        torch.manual_seed(3)
        encoder = GLInvariantLayerScalars(tiny_config()).eval()
        original = factors(rank_a=2, rank_b=3)
        transformed = []
        for u, v, scale in original:
            rank = u.shape[1]
            matrix = torch.randn(rank, rank) + torch.eye(rank) * 2.0
            transformed.append(
                (u @ matrix, v @ torch.linalg.inv(matrix).T, scale)
            )
        torch.testing.assert_close(
            encoder(original), encoder(transformed), rtol=2e-5, atol=2e-5
        )

    def test_factorized_pooling_matches_official_invariant_matrix_mean(self):
        encoder = GLInvariantLayerScalars(tiny_config()).eval()
        raw_factors = factors(rank_a=2, rank_b=3)
        actual = encoder(raw_factors)
        expected = []
        for index, (u, v, scale) in enumerate(raw_factors):
            compressed_u = encoder.left_transforms[index] @ u
            compressed_v = encoder.right_transforms[index] @ v
            expected.append((compressed_u @ compressed_v.T).mean() * scale)
        torch.testing.assert_close(actual, torch.stack(expected))

    def test_variable_rank_missing_layer_and_alpha_scaling(self):
        encoder = GLInvariantLayerScalars(tiny_config()).eval()
        value = encoder(factors(rank_a=1, rank_b=3))
        missing = encoder([factors(rank_a=1)[0], None])
        doubled = list(factors(rank_a=1, rank_b=3))
        u, v, scale = doubled[0]
        doubled[0] = (u, v, scale * 2.0)
        doubled_value = encoder(doubled)
        self.assertEqual(tuple(value.shape), (2,))
        self.assertEqual(float(missing[1]), 0.0)
        torch.testing.assert_close(doubled_value[0], value[0] * 2.0)

    def test_regressor_shape_and_finite_output(self):
        model = GLNetConditionedRegressor(tiny_config()).eval()
        prompts = torch.randn(4, 768)
        prediction = model(factors(rank_a=2, rank_b=3), prompts)
        self.assertEqual(tuple(prediction.shape), (4, 5, 4))
        self.assertTrue(torch.isfinite(prediction).all())

    def test_weight_only_uses_paper_head_and_outputs_one_curve(self):
        model = GLNetWeightOnlyRegressor(tiny_weight_config()).eval()
        prediction = model(factors(rank_a=2, rank_b=3))
        self.assertEqual(tuple(prediction.shape), (5, 4))
        self.assertEqual(
            [type(layer).__name__ for layer in model.invariant_head],
            ["Linear", "LayerNorm", "ReLU", "Linear"],
        )
        self.assertFalse(any("dropout" in name.lower() for name, _ in model.named_modules()))


class RawLoraRepositoryTests(unittest.TestCase):
    def test_loads_linear_and_convolution_factors_with_alpha(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            save_file(
                {
                    "linear.lora_down.weight": torch.arange(8).reshape(2, 4).float(),
                    "linear.lora_up.weight": torch.arange(6).reshape(3, 2).float(),
                    "linear.alpha": torch.tensor(1.0),
                    "conv.lora_down.weight": torch.arange(36).reshape(2, 2, 3, 3).float(),
                    "conv.lora_up.weight": torch.arange(6).reshape(3, 2, 1, 1).float(),
                },
                str(root / "model.safetensors"),
            )
            repository = RawLoraRepository(root, ("linear.", "conv."))
            loaded = repository.load("model")
            shapes = repository.infer_layer_shapes(("model",))

        self.assertEqual(shapes, ((3, 4), (3, 18)))
        self.assertEqual(tuple(loaded[0][0].shape), (3, 2))
        self.assertEqual(tuple(loaded[0][1].shape), (4, 2))
        self.assertEqual(loaded[0][2], 0.5)
        self.assertEqual(tuple(loaded[1][0].shape), (3, 2))
        self.assertEqual(tuple(loaded[1][1].shape), (18, 2))
        self.assertEqual(loaded[1][2], 1.0)

    def test_manifest_paths_and_missing_layers(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            nested = root / "nested"
            nested.mkdir()
            save_file(
                {
                    "layer_a.lora_A.weight": torch.ones(2, 4),
                    "layer_a.lora_B.weight": torch.ones(3, 2),
                },
                str(nested / "weights.safetensors"),
            )
            manifest = root / "manifest.jsonl"
            manifest.write_text(
                json.dumps(
                    {"model_id": "arbitrary/id", "path": "nested/weights.safetensors"}
                )
                + "\n",
                encoding="utf-8",
            )
            repository = RawLoraRepository(
                root, ("layer_a.", "layer_b."), manifest
            )
            loaded = repository.load("arbitrary/id")
        self.assertIsNotNone(loaded[0])
        self.assertIsNone(loaded[1])


class GLNetTrainingTests(unittest.TestCase):
    def _samples(self):
        samples = []
        for model_index, model_id in enumerate(("m0", "m1")):
            for prompt_index, prompt_type in enumerate(PROMPT_TYPES):
                target = np.full(
                    (5, 4), model_index + prompt_index * 0.1, dtype=np.float64
                )
                target[0, 3] = 0.0
                samples.append(
                    CurveSample(model_id, prompt_type, prompt_type, target)
                )
        return samples

    def _write_loras(self, root):
        for model_index, model_id in enumerate(("m0", "m1")):
            rank = model_index + 1
            save_file(
                {
                    "layer_a.lora_down.weight": torch.ones(rank, 4),
                    "layer_a.lora_up.weight": torch.ones(3, rank),
                    "layer_b.lora_down.weight": torch.ones(rank, 4) * 0.5,
                    "layer_b.lora_up.weight": torch.ones(3, rank) * 0.25,
                },
                str(root / (model_id + ".safetensors")),
            )

    def test_fixed_epoch_training_prediction_and_checkpoint_round_trip(self):
        rng = np.random.default_rng(11)
        samples = self._samples()
        features = rng.normal(size=(len(samples), 768)).astype(np.float32)
        targets = np.stack([sample.target for sample in samples]).astype(np.float32)
        groups = group_lora_samples(samples, features, targets)
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            self._write_loras(root)
            repository = RawLoraRepository(root, tiny_config().layer_names)
            result = train_glnet_conditioned(
                groups,
                repository,
                model_config=tiny_config(),
                fixed_epochs=1,
                model_batch_size=1,
                device="cpu",
            )
            prediction = predict_glnet_conditioned(
                result.model,
                repository,
                groups,
                sample_count=len(samples),
                device="cpu",
            )
            checkpoint = root / "checkpoint"
            save_glnet_model(
                checkpoint,
                result.model,
                training_sample_count=len(samples),
                training_model_count=2,
                seed=42,
                epochs=1,
            )
            loaded, metadata = load_glnet_model(checkpoint)
            loaded_prediction = predict_glnet_conditioned(
                loaded,
                repository,
                groups,
                sample_count=len(samples),
                device="cpu",
            )

        self.assertEqual(len(result.history), 1)
        self.assertEqual(prediction.shape, (8, 5, 4))
        np.testing.assert_array_equal(loaded_prediction, prediction)
        self.assertEqual(metadata["schema_version"], "bigcomp-glnet-conditioned-v1")

    def test_weight_only_averages_prompts_and_checkpoint_round_trip(self):
        samples = self._samples()
        targets = np.stack([sample.target for sample in samples]).astype(np.float32)
        groups = group_weight_only_targets(samples, targets)
        self.assertEqual(len(groups), 2)
        np.testing.assert_allclose(
            groups[0].mean_target,
            targets[[0, 1, 2, 3]].mean(axis=0),
        )
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            self._write_loras(root)
            repository = RawLoraRepository(root, tiny_weight_config().layer_names)
            seen_best = []
            result = train_glnet_weight_only(
                groups,
                repository,
                groups,
                repository,
                model_config=tiny_weight_config(),
                max_epochs=1,
                patience=1,
                model_batch_size=1,
                device="cpu",
                best_checkpoint_callback=lambda epoch, model: seen_best.append(epoch),
            )
            prediction = predict_glnet_weight_only(
                result.model, repository, groups, device="cpu"
            )
            expanded = expand_mean_predictions(groups, prediction, len(samples))
            checkpoint = root / "weight_checkpoint"
            save_glnet_weight_only_model(
                checkpoint,
                result.model,
                training_model_count=2,
                seed=42,
                epochs=1,
            )
            loaded, metadata = load_glnet_weight_only_model(checkpoint)
            loaded_prediction = predict_glnet_weight_only(
                loaded, repository, groups, device="cpu"
            )
        self.assertEqual(seen_best, [1])
        self.assertEqual(prediction.shape, (2, 5, 4))
        np.testing.assert_array_equal(expanded[0], expanded[1])
        np.testing.assert_array_equal(loaded_prediction, prediction)
        self.assertEqual(metadata["schema_version"], "bigcomp-glnet-weight-only-v1")


class GLNetCliTests(unittest.TestCase):
    def test_validation_cli_writes_common_artifacts(self):
        rng = np.random.default_rng(5)
        helper = GLNetTrainingTests()
        samples = helper._samples()
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            helper._write_loras(root)
            prompts_path = root / "prompts.jsonl"
            curves_path = root / "curves.jsonl"
            with prompts_path.open("w", encoding="utf-8") as prompt_handle:
                for model_id in ("m0", "m1"):
                    prompt_handle.write(
                        json.dumps(
                            {
                                "model_id": model_id,
                                "prompts": {
                                    name: name for name in PROMPT_TYPES
                                },
                            }
                        )
                        + "\n"
                    )
            with curves_path.open("w", encoding="utf-8") as curve_handle:
                from bigcomp.constants import METRICS, SCALES

                for sample in samples:
                    row = {
                        "model_id": sample.model_id,
                        "prompt_type": sample.prompt_type,
                        "scales": list(SCALES),
                    }
                    for metric_index, metric in enumerate(METRICS):
                        row[metric + "_mean"] = sample.target[:, metric_index].tolist()
                    curve_handle.write(json.dumps(row) + "\n")
            split_path = root / "split.json"
            save_lora_split(
                split_path,
                create_lora_split(samples, validation_fraction=0.5, seed=42),
            )
            features_path = root / "clip.npz"
            metadata = {
                "schema_version": "bigcomp-clip-features-v1",
                "model_name": "synthetic-dreamshaper",
                "revision": "test",
                "text_encoder_class": "CLIPTextModel",
                "tokenizer_class": "CLIPTokenizer",
                "pooling": "eos",
                "max_length": 77,
                "hidden_size": 768,
                "encoder_dtype": "float32",
                "stored_dtype": "float32",
                "truncated_prompt_count": 0,
                "maximum_untruncated_tokens": 2,
            }
            save_clip_features(
                features_path,
                samples,
                rng.normal(size=(8, 768)).astype(np.float32),
                metadata,
            )
            category_path = root / "category_order.json"
            category_path.write_text(
                json.dumps(list(tiny_config().layer_names)), encoding="utf-8"
            )
            output = root / "output"
            argv = [
                "bigcomp-glnet-conditioned",
                "--train-curves", str(curves_path),
                "--prompts", str(prompts_path),
                "--train-features", str(features_path),
                "--train-lora-dir", str(root),
                "--category-order", str(category_path),
                "--split", str(split_path),
                "--stage", "validation",
                "--output-dir", str(output),
                "--max-epochs", "1",
                "--patience", "1",
                "--invariant-hidden-dim", "5",
                "--head-hidden-dims", "8", "6",
                "--model-batch-size", "1",
                "--dropout", "0",
                "--device", "cpu",
                "--wandb-mode", "disabled",
            ]
            with patch.object(sys, "argv", argv):
                glnet_main()

            expected = {
                "model.safetensors",
                "model_config.json",
                "target_standardizer.json",
                "predictions.jsonl",
                "metrics.json",
                "training_history.json",
                "run_config.json",
            }
            self.assertTrue(expected.issubset({item.name for item in output.iterdir()}))
            run_config = json.loads((output / "run_config.json").read_text())
            self.assertTrue(run_config["raw_factor_input"])
            self.assertEqual(run_config["best_epoch"], 1)

    def test_weight_only_validation_cli_writes_both_evaluations(self):
        helper = GLNetTrainingTests()
        samples = helper._samples()
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            helper._write_loras(root)
            prompts_path = root / "prompts.jsonl"
            curves_path = root / "curves.jsonl"
            with prompts_path.open("w", encoding="utf-8") as prompt_handle:
                for model_id in ("m0", "m1"):
                    prompt_handle.write(
                        json.dumps(
                            {
                                "model_id": model_id,
                                "prompts": {name: name for name in PROMPT_TYPES},
                            }
                        )
                        + "\n"
                    )
            from bigcomp.constants import METRICS, SCALES

            with curves_path.open("w", encoding="utf-8") as curve_handle:
                for sample in samples:
                    row = {
                        "model_id": sample.model_id,
                        "prompt_type": sample.prompt_type,
                        "scales": list(SCALES),
                    }
                    for metric_index, metric in enumerate(METRICS):
                        row[metric + "_mean"] = sample.target[:, metric_index].tolist()
                    curve_handle.write(json.dumps(row) + "\n")
            split_path = root / "split.json"
            save_lora_split(
                split_path,
                create_lora_split(samples, validation_fraction=0.5, seed=42),
            )
            category_path = root / "category_order.json"
            category_path.write_text(
                json.dumps(list(tiny_weight_config().layer_names)), encoding="utf-8"
            )
            output = root / "weight_output"
            argv = [
                "bigcomp-glnet-weight-only",
                "--train-curves", str(curves_path),
                "--prompts", str(prompts_path),
                "--train-lora-dir", str(root),
                "--category-order", str(category_path),
                "--split", str(split_path),
                "--stage", "validation",
                "--output-dir", str(output),
                "--max-epochs", "1",
                "--patience", "1",
                "--model-batch-size", "1",
                "--equivariant-hidden-dim", "3",
                "--invariant-hidden-dim", "5",
                "--device", "cpu",
                "--wandb-mode", "disabled",
            ]
            with patch.object(sys, "argv", argv):
                weight_only_main()
            expected = {
                "model.safetensors",
                "model_config.json",
                "target_standardizer.json",
                "predictions.jsonl",
                "lora_average_predictions.jsonl",
                "metrics.json",
                "metrics_lora_average.json",
                "training_history.json",
                "run_config.json",
            }
            self.assertTrue(expected.issubset({item.name for item in output.iterdir()}))
            self.assertTrue((output / "best" / "model.safetensors").is_file())
            config = json.loads((output / "run_config.json").read_text())
            self.assertFalse(config["prompt_input"])
            self.assertEqual(config["best_epoch"], 1)


if __name__ == "__main__":
    unittest.main()
