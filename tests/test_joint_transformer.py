import unittest

import torch

from bigcomp.constants import METRICS, SCALES
from bigcomp.models import (
    ICMRLayerWiseEncoder,
    JointTransformerConfig,
    JointTransformerRegressor,
)


def tiny_config(**overrides):
    values = {
        "weight_input_dim": 16,
        "text_input_dim": 11,
        "hidden_dim": 16,
        "num_weight_tokens": 6,
        "max_text_tokens": 5,
        "weight_encoder_layers": 1,
        "joint_encoder_layers": 1,
        "num_attention_heads": 4,
        "feedforward_dim": 32,
        "regression_hidden_dim": 8,
        "dropout": 0.0,
    }
    values.update(overrides)
    return JointTransformerConfig(**values)


class JointTransformerTests(unittest.TestCase):
    def test_default_config_matches_task_dimensions(self):
        config = JointTransformerConfig()
        self.assertEqual(config.weight_input_dim, 512)
        self.assertEqual(config.text_input_dim, 768)
        self.assertEqual(config.hidden_dim, 512)
        self.assertEqual(config.num_weight_tokens, 264)
        self.assertEqual(config.max_text_tokens, 77)
        self.assertEqual(config.weight_encoder_layers, 4)
        self.assertEqual(config.joint_encoder_layers, 3)
        self.assertEqual(config.feedforward_dim, 2048)
        self.assertEqual(config.regression_hidden_dim, 512)
        self.assertEqual(config.scales, SCALES)
        self.assertEqual(config.num_metrics, len(METRICS))

    def test_layerwise_encoder_preserves_weight_tokens(self):
        config = tiny_config()
        encoder = ICMRLayerWiseEncoder(config)
        self.assertFalse(hasattr(encoder, "input_projection"))
        weights = torch.randn(2, config.num_weight_tokens, config.weight_input_dim)
        mask = torch.tensor(
            [[True, True, True, True, False, False], [True] * 6]
        )
        output = encoder(weights, mask)
        self.assertEqual(
            tuple(output.shape),
            (2, config.num_weight_tokens, config.hidden_dim),
        )

    def test_joint_regression_shape_and_shared_head(self):
        torch.manual_seed(3)
        config = tiny_config()
        model = JointTransformerRegressor(config).eval()
        weights = torch.randn(2, config.num_weight_tokens, config.weight_input_dim)
        text = torch.randn(2, config.max_text_tokens, config.text_input_dim)
        with torch.no_grad():
            scale_features = model.forward_features(weights, text)
            prediction = model(weights, text)
            expected = model.regression_head(scale_features)
        self.assertEqual(
            tuple(scale_features.shape),
            (2, len(SCALES), config.hidden_dim),
        )
        self.assertEqual(tuple(prediction.shape), (2, len(SCALES), len(METRICS)))
        torch.testing.assert_close(prediction, expected)

    def test_learned_embeddings_start_at_small_scale(self):
        torch.manual_seed(11)
        model = JointTransformerRegressor(tiny_config())
        embeddings = (
            model.weight_encoder.layer_position_embedding.weight,
            model.text_position_embedding.weight,
            model.type_embedding.weight,
            model.scale_queries,
        )
        for embedding in embeddings:
            standard_deviation = float(embedding.detach().std(unbiased=False))
            self.assertGreater(standard_deviation, 0.005)
            self.assertLess(standard_deviation, 0.05)

    def test_masked_tokens_do_not_change_predictions(self):
        torch.manual_seed(5)
        config = tiny_config()
        model = JointTransformerRegressor(config).eval()
        weights = torch.randn(2, config.num_weight_tokens, config.weight_input_dim)
        text = torch.randn(2, config.max_text_tokens, config.text_input_dim)
        weight_mask = torch.tensor(
            [[True, True, True, False, False, False], [True] * 6]
        )
        text_mask = torch.tensor(
            [[True, True, False, False, False], [True] * 5]
        )
        changed_weights = weights.clone()
        changed_text = text.clone()
        changed_weights[~weight_mask] = 1000.0
        changed_text[~text_mask] = -1000.0
        with torch.no_grad():
            original = model(weights, text, weight_mask, text_mask)
            changed = model(
                changed_weights,
                changed_text,
                weight_mask,
                text_mask,
            )
        torch.testing.assert_close(original, changed, rtol=1e-5, atol=1e-6)

    def test_shape_and_mask_validation(self):
        config = tiny_config()
        model = JointTransformerRegressor(config)
        weights = torch.randn(2, config.num_weight_tokens, config.weight_input_dim)
        text = torch.randn(2, config.max_text_tokens, config.text_input_dim)
        with self.assertRaisesRegex(ValueError, "same batch size"):
            model(weights, text[:1])
        with self.assertRaisesRegex(ValueError, "text token dimension"):
            model(weights, text[:, :, :-1])
        with self.assertRaisesRegex(ValueError, "weight features"):
            model(weights[:, :-1], text)
        with self.assertRaisesRegex(ValueError, "weight_valid_mask"):
            model(weights, text, torch.ones(2, 5))
        with self.assertRaisesRegex(ValueError, "at least one valid text_attention_mask"):
            model(
                weights,
                text,
                text_attention_mask=torch.zeros(2, config.max_text_tokens),
            )

    def test_gradients_reach_both_modalities_and_scale_queries(self):
        torch.manual_seed(7)
        config = tiny_config()
        model = JointTransformerRegressor(config)
        weights = torch.randn(
            2,
            config.num_weight_tokens,
            config.weight_input_dim,
            requires_grad=True,
        )
        text = torch.randn(
            2,
            config.max_text_tokens,
            config.text_input_dim,
            requires_grad=True,
        )
        model(weights, text).square().mean().backward()
        self.assertIsNotNone(weights.grad)
        self.assertIsNotNone(text.grad)
        self.assertIsNotNone(model.scale_queries.grad)
        self.assertGreater(float(weights.grad.abs().sum()), 0.0)
        self.assertGreater(float(text.grad.abs().sum()), 0.0)
        self.assertGreater(float(model.scale_queries.grad.abs().sum()), 0.0)

    def test_config_validation(self):
        with self.assertRaisesRegex(ValueError, "divisible"):
            tiny_config(weight_input_dim=15, hidden_dim=15)
        with self.assertRaisesRegex(ValueError, "without projection"):
            tiny_config(weight_input_dim=7)
        with self.assertRaisesRegex(ValueError, "dropout"):
            tiny_config(dropout=1.0)
        with self.assertRaisesRegex(ValueError, "unique"):
            tiny_config(scales=(0.0, 0.0))


if __name__ == "__main__":
    unittest.main()
