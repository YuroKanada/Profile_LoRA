import json
import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch

from bigcomp.joint_training import (
    IndexedJointDataset,
    load_joint_model,
    predict_joint_transformer,
    resolve_amp_mode,
    save_joint_model,
    train_joint_transformer,
)
from bigcomp.models import JointTransformerConfig, JointTransformerRegressor


def tiny_config():
    return JointTransformerConfig(
        weight_input_dim=16,
        text_input_dim=11,
        hidden_dim=16,
        num_weight_tokens=6,
        max_text_tokens=5,
        weight_encoder_layers=1,
        joint_encoder_layers=1,
        num_attention_heads=4,
        feedforward_dim=32,
        regression_hidden_dim=8,
        dropout=0.0,
    )


def arrays(seed=4, with_targets=True):
    rng = np.random.default_rng(seed)
    weights = rng.normal(size=(3, 6, 16)).astype(np.float32)
    indices = np.asarray([0, 0, 1, 1, 2, 2, 0, 2], dtype=np.int64)
    text = rng.normal(size=(len(indices), 5, 11)).astype(np.float16)
    text_mask = np.ones((len(indices), 5), dtype=bool)
    text_mask[0, -2:] = False
    targets = None
    if with_targets:
        targets = rng.normal(size=(len(indices), 5, 4)).astype(np.float32)
        targets[:, 0, 3] = 0.0
    return weights, indices, text, text_mask, targets


def dataset(seed=4, with_targets=True):
    return IndexedJointDataset(
        *arrays(seed, with_targets), model_config=tiny_config()
    )


class IndexedJointDatasetTests(unittest.TestCase):
    def test_weights_are_stored_once_and_indexed_by_prompt_samples(self):
        values = arrays()
        data = IndexedJointDataset(*values, model_config=tiny_config())
        weights, indices = values[:2]
        self.assertEqual(tuple(data.weight_features.shape), (3, 6, 16))
        self.assertEqual(len(data), len(indices))
        self.assertEqual(
            data.weight_features.untyped_storage().data_ptr(),
            torch.from_numpy(weights).untyped_storage().data_ptr(),
        )
        first = data[0]["weight_features"]
        second = data[1]["weight_features"]
        self.assertEqual(first.untyped_storage().data_ptr(), second.untyped_storage().data_ptr())
        torch.testing.assert_close(first, torch.from_numpy(weights[0]))

    def test_shape_dtype_mask_and_index_validation(self):
        weights, indices, text, text_mask, targets = arrays()
        config = tiny_config()
        with self.assertRaisesRegex(ValueError, "float32"):
            IndexedJointDataset(
                weights.astype(np.float16), indices, text, text_mask, targets,
                model_config=config,
            )
        with self.assertRaisesRegex(ValueError, "float16"):
            IndexedJointDataset(
                weights, indices, text.astype(np.float32), text_mask, targets,
                model_config=config,
            )
        with self.assertRaisesRegex(ValueError, "must be in"):
            IndexedJointDataset(
                weights, np.asarray([0, 3]), text[:2], text_mask[:2], targets[:2],
                model_config=config,
            )
        invalid_mask = text_mask.copy()
        invalid_mask[0] = False
        with self.assertRaisesRegex(ValueError, "at least one valid text token"):
            IndexedJointDataset(
                weights, indices, text, invalid_mask, targets, model_config=config,
            )
        with self.assertRaisesRegex(ValueError, "Expected targets"):
            IndexedJointDataset(
                weights, indices, text, text_mask, targets[:, :-1],
                model_config=config,
            )

    def test_text_tokens_can_be_shared_across_split_datasets(self):
        weights, indices, text, text_mask, targets = arrays()
        selected = np.asarray([7, 0, 3], dtype=np.int64)
        data = IndexedJointDataset(
            weights,
            indices[:3],
            text,
            text_mask,
            targets[:3],
            model_config=tiny_config(),
            sample_text_indices=selected,
        )
        self.assertEqual(
            data.text_tokens.untyped_storage().data_ptr(),
            torch.from_numpy(text).untyped_storage().data_ptr(),
        )
        torch.testing.assert_close(data[0]["text_tokens"], torch.from_numpy(text[7]))


class JointTrainingTests(unittest.TestCase):
    def test_short_fixed_epoch_training_and_prediction(self):
        data = dataset()
        result = train_joint_transformer(
            data,
            model_config=tiny_config(),
            seed=9,
            batch_size=4,
            learning_rate=1e-3,
            fixed_epochs=2,
            gradient_accumulation_steps=2,
            device="cpu",
            amp_mode="auto",
        )
        self.assertEqual(len(result.history), 2)
        self.assertEqual(result.best_epoch, 2)
        self.assertEqual(result.amp_mode, "none")
        self.assertEqual(
            set(result.history[-1]),
            {"epoch", "train_loss", "train_curve_nrmse"},
        )
        prediction_data = dataset(with_targets=False)
        prediction = predict_joint_transformer(
            result.model,
            prediction_data,
            batch_size=3,
            device="cpu",
            amp_mode="auto",
        )
        self.assertEqual(prediction.shape, (8, 5, 4))
        self.assertTrue(np.isfinite(prediction).all())

    def test_gradient_accumulation_validation(self):
        with self.assertRaisesRegex(ValueError, "gradient_accumulation_steps"):
            train_joint_transformer(
                dataset(),
                fixed_epochs=1,
                gradient_accumulation_steps=0,
                device="cpu",
            )

    def test_validation_can_run_all_epochs_without_early_stopping(self):
        result = train_joint_transformer(
            dataset(seed=4),
            dataset(seed=5),
            model_config=tiny_config(),
            seed=9,
            batch_size=4,
            learning_rate=1e-3,
            max_epochs=3,
            patience=1,
            early_stopping=False,
            device="cpu",
            amp_mode="none",
        )
        self.assertEqual(len(result.history), 3)
        self.assertIn("validation_curve_nrmse", result.history[-1])
        self.assertIsNotNone(result.best_state_dict)

    def test_training_requires_targets_and_validation_for_early_stopping(self):
        without_targets = dataset(with_targets=False)
        with self.assertRaisesRegex(ValueError, "standardized targets"):
            train_joint_transformer(without_targets, fixed_epochs=1, device="cpu")
        with self.assertRaisesRegex(ValueError, "validation_data is required"):
            train_joint_transformer(dataset(), device="cpu")

    def test_cpu_disables_amp_safely(self):
        cpu = torch.device("cpu")
        self.assertEqual(resolve_amp_mode("auto", cpu), "none")
        self.assertEqual(resolve_amp_mode("float16", cpu), "none")
        self.assertEqual(resolve_amp_mode("bfloat16", cpu), "none")
        with self.assertRaisesRegex(ValueError, "amp_mode"):
            resolve_amp_mode("invalid", cpu)

    def test_safetensors_checkpoint_round_trip_and_strict_architecture(self):
        torch.manual_seed(12)
        config = tiny_config()
        model = JointTransformerRegressor(config).eval()
        data = dataset(with_targets=False)
        expected = predict_joint_transformer(model, data, device="cpu")
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            save_joint_model(
                root,
                model,
                training_sample_count=8,
                training_model_count=3,
                seed=12,
                epochs=2,
            )
            loaded, metadata = load_joint_model(root, expected_config=config)
            actual = predict_joint_transformer(loaded, data, device="cpu")
            np.testing.assert_array_equal(actual, expected)
            self.assertEqual(metadata["schema_version"], "bigcomp-joint-transformer-v2")

            config_path = root / "model_config.json"
            with config_path.open("r", encoding="utf-8") as handle:
                tampered = json.load(handle)
            tampered["architecture"]["unexpected"] = 1
            with config_path.open("w", encoding="utf-8") as handle:
                json.dump(tampered, handle)
            with self.assertRaisesRegex(ValueError, "architecture keys differ"):
                load_joint_model(root)


if __name__ == "__main__":
    unittest.main()
