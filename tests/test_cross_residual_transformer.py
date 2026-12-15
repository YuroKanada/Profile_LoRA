import tempfile
import unittest
from pathlib import Path

import torch

from bigcomp.cross_residual_training import (
    load_cross_residual_model,
    save_cross_residual_model,
)
from bigcomp.models.cross_residual_transformer import (
    CrossResidualTransformerConfig,
    CrossResidualTransformerRegressor,
)


def tiny_config():
    return CrossResidualTransformerConfig(
        weight_input_dim=16,
        text_input_dim=11,
        hidden_dim=16,
        num_weight_tokens=6,
        max_text_tokens=5,
        weight_encoder_layers=1,
        prompt_cross_layers=1,
        weight_cross_layers=1,
        num_attention_heads=4,
        feedforward_dim=32,
        regression_hidden_dim=8,
        dropout=0.0,
    )


class CrossResidualTransformerTests(unittest.TestCase):
    def test_zero_initialized_branch_starts_at_zero(self):
        torch.manual_seed(11)
        config = tiny_config()
        model = CrossResidualTransformerRegressor(config).eval()
        weights = torch.randn(3, config.num_weight_tokens, config.weight_input_dim)
        text = torch.randn(3, config.max_text_tokens, config.text_input_dim)
        with torch.no_grad():
            residual = model(weights, text)
        self.assertEqual(tuple(residual.shape), (3, config.num_scales, 4))
        torch.testing.assert_close(residual, torch.zeros_like(residual))

    def test_output_layer_receives_gradient(self):
        torch.manual_seed(12)
        config = tiny_config()
        model = CrossResidualTransformerRegressor(config)
        weights = torch.randn(2, config.num_weight_tokens, config.weight_input_dim)
        text = torch.randn(2, config.max_text_tokens, config.text_input_dim)
        loss = (model(weights, text) - 1.0).square().mean()
        loss.backward()
        output_layer = model.regression_head[-1]
        self.assertGreater(float(output_layer.weight.grad.abs().sum()), 0.0)
        self.assertGreater(float(output_layer.bias.grad.abs().sum()), 0.0)

    def test_masked_prompt_tokens_do_not_change_query_features(self):
        torch.manual_seed(13)
        config = tiny_config()
        model = CrossResidualTransformerRegressor(config).eval()
        weights = torch.randn(2, config.num_weight_tokens, config.weight_input_dim)
        text = torch.randn(2, config.max_text_tokens, config.text_input_dim)
        mask = torch.tensor([[True, True, False, False, False]]).expand(2, -1)
        changed = text.clone()
        changed[:, 2:] = torch.randn_like(changed[:, 2:]) * 100.0
        with torch.no_grad():
            expected = model.forward_features(weights, text, None, mask)
            actual = model.forward_features(weights, changed, None, mask)
        torch.testing.assert_close(actual, expected)

    def test_prompt_then_weight_stages_both_affect_features(self):
        torch.manual_seed(14)
        config = tiny_config()
        model = CrossResidualTransformerRegressor(config).eval()
        weights = torch.randn(1, config.num_weight_tokens, config.weight_input_dim)
        text = torch.randn(1, config.max_text_tokens, config.text_input_dim)
        with torch.no_grad():
            original = model.forward_features(weights, text)
            changed_prompt = model.forward_features(
                weights, text + torch.randn_like(text)
            )
            changed_weight = model.forward_features(
                weights + torch.randn_like(weights), text
            )
        self.assertFalse(torch.allclose(original, changed_prompt))
        self.assertFalse(torch.allclose(original, changed_weight))

    def test_checkpoint_round_trip_uses_separate_schema(self):
        torch.manual_seed(15)
        config = tiny_config()
        model = CrossResidualTransformerRegressor(config)
        with tempfile.TemporaryDirectory() as temporary_directory:
            directory = Path(temporary_directory)
            save_cross_residual_model(
                directory,
                model,
                training_sample_count=8,
                training_model_count=2,
                seed=42,
                epochs=3,
            )
            loaded, metadata = load_cross_residual_model(
                directory, expected_config=config
            )
        self.assertEqual(metadata["method"], "cross_residual_transformer")
        self.assertEqual(loaded.config, config)
        for name, tensor in model.state_dict().items():
            torch.testing.assert_close(loaded.state_dict()[name], tensor)


if __name__ == "__main__":
    unittest.main()
