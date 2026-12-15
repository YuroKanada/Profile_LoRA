import unittest

import torch

from bigcomp.models.joint_transformer import JointTransformerConfig
from bigcomp.models.residual_joint_transformer import (
    ResidualJointTransformerRegressor,
)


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


class ResidualJointTransformerTests(unittest.TestCase):
    def test_zero_initialized_branch_starts_at_zero(self):
        torch.manual_seed(4)
        config = tiny_config()
        model = ResidualJointTransformerRegressor(config).eval()
        weights = torch.randn(3, config.num_weight_tokens, config.weight_input_dim)
        text = torch.randn(3, config.max_text_tokens, config.text_input_dim)
        with torch.no_grad():
            residual = model(weights, text)
        torch.testing.assert_close(residual, torch.zeros_like(residual))

    def test_zero_initialized_output_layer_receives_gradient(self):
        torch.manual_seed(5)
        config = tiny_config()
        model = ResidualJointTransformerRegressor(config)
        weights = torch.randn(2, config.num_weight_tokens, config.weight_input_dim)
        text = torch.randn(2, config.max_text_tokens, config.text_input_dim)
        loss = (model(weights, text) - 1.0).square().mean()
        loss.backward()
        output_layer = model.regression_head[-1]
        self.assertGreater(float(output_layer.weight.grad.abs().sum()), 0.0)
        self.assertGreater(float(output_layer.bias.grad.abs().sum()), 0.0)


if __name__ == "__main__":
    unittest.main()
