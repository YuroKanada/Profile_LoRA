import json
import tempfile
import unittest
from pathlib import Path

import numpy as np

from bigcomp.constants import METRICS, PROMPT_TYPES, SCALES
from bigcomp.data import (
    CurveSample,
    create_lora_split,
    load_curve_dataset,
    load_lora_split,
    save_lora_split,
    select_model_ids,
    stack_targets,
)
from bigcomp.metrics import evaluate_arrays
from bigcomp.models import GlobalMeanModel
from bigcomp.models.prompt_mlp import PromptOnlyMLP
from bigcomp.normalization import TargetStandardizer
from bigcomp.predictions import read_prediction_arrays, write_predictions
from bigcomp.features.clip_text import load_clip_features, save_clip_features
from bigcomp.prompt_training import (
    load_prompt_model,
    predict_standardized,
    save_prompt_model,
    train_prompt_mlp,
)
from bigcomp.targets import enforce_structural_targets, meaningful_target_mask


def make_samples(model_count=10):
    samples = []
    for model_index in range(model_count):
        for prompt_index, prompt_type in enumerate(PROMPT_TYPES):
            target = np.full((len(SCALES), len(METRICS)), model_index + prompt_index)
            samples.append(
                CurveSample(
                    model_id=str(model_index),
                    prompt_type=prompt_type,
                    prompt="prompt {} {}".format(model_index, prompt_type),
                    target=target.astype(np.float64),
                )
            )
    return samples


class DataTests(unittest.TestCase):
    def test_lora_split_is_deterministic_and_grouped(self):
        samples = make_samples(10)
        first = create_lora_split(samples, validation_fraction=0.2, seed=7)
        second = create_lora_split(samples, validation_fraction=0.2, seed=7)
        self.assertEqual(first, second)
        self.assertEqual(len(first.train_model_ids), 8)
        self.assertEqual(len(first.validation_model_ids), 2)
        self.assertFalse(set(first.train_model_ids) & set(first.validation_model_ids))
        self.assertEqual(len(select_model_ids(samples, first.train_model_ids)), 8 * 4)

    def test_split_round_trip_and_dataset_validation(self):
        samples = make_samples(5)
        split = create_lora_split(samples, validation_fraction=0.2, seed=42)
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "split.json"
            save_lora_split(path, split)
            loaded = load_lora_split(path, samples)
        self.assertEqual(split, loaded)

    def test_jsonl_loader_joins_prompts_and_targets(self):
        with tempfile.TemporaryDirectory() as directory:
            directory = Path(directory)
            prompts_path = directory / "prompts.jsonl"
            curves_path = directory / "curves.jsonl"
            prompt_row = {
                "model_id": "123",
                "prompts": {name: "{} text".format(name) for name in PROMPT_TYPES},
            }
            with prompts_path.open("w", encoding="utf-8") as handle:
                handle.write(json.dumps(prompt_row) + "\n")
            with curves_path.open("w", encoding="utf-8") as handle:
                for prompt_type in PROMPT_TYPES:
                    row = {
                        "model_id": "123",
                        "prompt_type": prompt_type,
                        "scales": list(SCALES),
                    }
                    for metric_index, metric in enumerate(METRICS):
                        row["{}_mean".format(metric)] = [metric_index + value for value in SCALES]
                    handle.write(json.dumps(row) + "\n")
            samples = load_curve_dataset(curves_path, prompts_path)
        self.assertEqual(len(samples), 4)
        self.assertEqual(samples[0].target.shape, (5, 4))
        self.assertTrue(samples[0].prompt.endswith("text"))


class ModelAndEvaluationTests(unittest.TestCase):
    def test_standardizer_round_trip_and_constant_cell(self):
        targets = stack_targets(make_samples(4))
        targets[:, 0, 0] = 3.0
        standardizer = TargetStandardizer.fit(targets)
        self.assertEqual(standardizer.scale[0, 0], 1.0)
        np.testing.assert_allclose(
            standardizer.inverse_transform(standardizer.transform(targets)), targets
        )

    def test_global_mean(self):
        samples = make_samples(3)
        targets = stack_targets(samples)
        model = GlobalMeanModel.fit(samples)
        np.testing.assert_allclose(model.mean_curve, targets.mean(axis=0))
        predictions = model.predict(2)
        self.assertEqual(predictions.shape, (2, 5, 4))
        np.testing.assert_allclose(predictions[0], predictions[1])

    def test_metrics_and_prediction_round_trip(self):
        samples = make_samples(2)
        targets = stack_targets(samples)
        standardizer = TargetStandardizer.fit(targets)
        report = evaluate_arrays(targets, targets.copy(), standardizer.scale)
        self.assertEqual(report["aggregate"]["macro_cell_nrmse"], 0.0)
        self.assertEqual(report["aggregate"]["meaningful_macro_cell_nrmse"], 0.0)
        self.assertEqual(
            report["primary_metric"], "aggregate.meaningful_macro_cell_nrmse"
        )
        self.assertEqual(report["aggregate"]["rmse"], 0.0)
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "predictions.jsonl"
            write_predictions(path, samples, targets, method="test")
            loaded_targets, loaded_predictions = read_prediction_arrays(path)
        np.testing.assert_allclose(loaded_targets, targets)
        np.testing.assert_allclose(loaded_predictions, targets)

    def test_structural_target_mask(self):
        mask = meaningful_target_mask()
        self.assertEqual(mask.shape, (5, 4))
        self.assertEqual(int(mask.sum()), 19)
        values = np.ones((2, 5, 4), dtype=np.float64)
        fixed = enforce_structural_targets(values)
        self.assertEqual(fixed[0, 0, 3], 0.0)
        self.assertEqual(fixed[0, 1, 3], 1.0)

    def test_clip_feature_cache_reorders_and_validates_prompts(self):
        samples = make_samples(2)
        embeddings = np.arange(len(samples) * 768, dtype=np.float32).reshape(len(samples), 768)
        metadata = {
            "schema_version": "bigcomp-clip-features-v1",
            "hidden_size": 768,
            "model_name": "test",
            "revision": "test",
            "pooling": "eos",
            "max_length": 77,
        }
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "features.npz"
            save_clip_features(path, samples, embeddings, metadata)
            loaded, loaded_metadata = load_clip_features(path, list(reversed(samples)))
            np.testing.assert_allclose(loaded[0], embeddings[-1])
            self.assertEqual(loaded_metadata["pooling"], "eos")
            changed = list(samples)
            changed[0] = CurveSample(
                model_id=changed[0].model_id,
                prompt_type=changed[0].prompt_type,
                prompt="changed prompt",
                target=changed[0].target,
            )
            with self.assertRaisesRegex(ValueError, "Prompt hash mismatch"):
                load_clip_features(path, changed)

    def test_prompt_mlp_shape_and_short_training(self):
        import torch

        model = PromptOnlyMLP()
        self.assertEqual(tuple(model(torch.zeros(3, 768)).shape), (3, 20))
        rng = np.random.default_rng(4)
        features = rng.normal(size=(12, 768)).astype(np.float32)
        targets = rng.normal(size=(12, 5, 4)).astype(np.float32)
        result = train_prompt_mlp(
            features,
            targets,
            validation_features=None,
            validation_targets=None,
            fixed_epochs=2,
            batch_size=4,
            seed=3,
            device="cpu",
        )
        prediction = predict_standardized(result.model, features, device="cpu")
        self.assertEqual(prediction.shape, (12, 5, 4))
        self.assertEqual(result.best_epoch, 2)

    def test_selected_checkpoint_callback_and_round_trip(self):
        rng = np.random.default_rng(9)
        features = rng.normal(size=(8, 768)).astype(np.float32)
        targets = rng.normal(size=(8, 5, 4)).astype(np.float32)
        saved_epochs = []
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)

            def checkpoint_callback(epoch, model):
                if epoch != 2:
                    return
                saved_epochs.append(epoch)
                save_prompt_model(
                    root / "epoch_002",
                    model,
                    training_sample_count=8,
                    training_model_count=2,
                    seed=11,
                    epochs=epoch,
                )

            result = train_prompt_mlp(
                features,
                targets,
                validation_features=None,
                validation_targets=None,
                fixed_epochs=3,
                batch_size=4,
                seed=11,
                device="cpu",
                checkpoint_callback=checkpoint_callback,
            )
            loaded, config = load_prompt_model(root / "epoch_002")
            prediction = predict_standardized(loaded, features, device="cpu")
            self.assertTrue((root / "epoch_002" / "model.safetensors").exists())
            self.assertFalse((root / "epoch_001").exists())
            self.assertFalse((root / "epoch_003").exists())
        self.assertEqual(saved_epochs, [2])
        self.assertEqual(config["epochs"], 2)
        self.assertEqual(prediction.shape, (8, 5, 4))
        self.assertEqual(result.best_epoch, 3)

    def test_checkpoint_callback_does_not_change_training_trajectory(self):
        rng = np.random.default_rng(13)
        features = rng.normal(size=(8, 768)).astype(np.float32)
        targets = rng.normal(size=(8, 5, 4)).astype(np.float32)
        baseline = train_prompt_mlp(
            features,
            targets,
            validation_features=None,
            validation_targets=None,
            fixed_epochs=2,
            batch_size=4,
            seed=17,
            device="cpu",
        )
        with tempfile.TemporaryDirectory() as directory:
            directory = Path(directory)

            def checkpoint_callback(epoch, model):
                if epoch == 1:
                    save_prompt_model(
                        directory / "epoch_001",
                        model,
                        training_sample_count=8,
                        training_model_count=2,
                        seed=17,
                        epochs=epoch,
                    )

            checkpointed = train_prompt_mlp(
                features,
                targets,
                validation_features=None,
                validation_targets=None,
                fixed_epochs=2,
                batch_size=4,
                seed=17,
                device="cpu",
                checkpoint_callback=checkpoint_callback,
            )
        for name, baseline_value in baseline.model.state_dict().items():
            np.testing.assert_array_equal(
                baseline_value.detach().numpy(),
                checkpointed.model.state_dict()[name].detach().numpy(),
            )


if __name__ == "__main__":
    unittest.main()
