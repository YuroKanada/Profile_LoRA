import tempfile
import unittest
from pathlib import Path

import torch

from bigcomp.models.layerwise_weight_only import (
    LayerWiseWeightOnlyConfig,
    LayerWiseWeightOnlyRegressor,
)
from bigcomp.models.weight_first_residual import (
    WeightFirstResidualConfig,
    WeightFirstResidualRegressor,
)
from bigcomp.weight_first_residual_training import (
    _joint_loss_components,
    load_weight_first_residual_model,
    save_weight_first_residual_model,
)


def tiny_base():
    config = LayerWiseWeightOnlyConfig(
        weight_input_dim=16,
        hidden_dim=16,
        num_weight_tokens=6,
        weight_encoder_layers=1,
        num_attention_heads=4,
        feedforward_dim=32,
        regression_hidden_dim=8,
        dropout=0.0,
        aggregator_hidden_dim=4,
        aggregator_dropout=0.0,
    )
    return LayerWiseWeightOnlyRegressor(config)


def tiny_config():
    return WeightFirstResidualConfig(
        weight_input_dim=16,
        weight_token_dim=16,
        text_input_dim=11,
        hidden_dim=16,
        num_weight_tokens=6,
        max_text_tokens=5,
        decoder_blocks=2,
        num_attention_heads=4,
        feedforward_dim=32,
        regression_hidden_dim=8,
        dropout=0.0,
    )


class WeightFirstResidualTests(unittest.TestCase):
    def test_zero_residual_starts_exactly_at_frozen_base(self):
        torch.manual_seed(21)
        model = WeightFirstResidualRegressor(tiny_base(), tiny_config()).eval()
        weights = torch.randn(3, 6, 16)
        text = torch.randn(3, 5, 11)
        with torch.no_grad():
            base, residual = model.forward_components(weights, text)
            final = model(weights, text)
        torch.testing.assert_close(residual, torch.zeros_like(residual))
        torch.testing.assert_close(final, base)
        torch.testing.assert_close(residual[:, 0, -1], torch.zeros(3))

    def test_base_stays_frozen_and_eval_during_phase_two(self):
        model = WeightFirstResidualRegressor(tiny_base(), tiny_config())
        model.train()
        self.assertFalse(model.base_model.training)
        self.assertTrue(model.decoder.training)
        self.assertTrue(all(not p.requires_grad for p in model.base_model.parameters()))
        weights = torch.randn(2, 6, 16)
        text = torch.randn(2, 5, 11)
        (model(weights, text) - 1.0).square().mean().backward()
        self.assertTrue(all(p.grad is None for p in model.base_model.parameters()))
        output_layer = model.residual_head[-1]
        self.assertGreater(float(output_layer.weight.grad.abs().sum()), 0.0)

    def test_phase_one_encoder_is_called_once_per_forward(self):
        model = WeightFirstResidualRegressor(tiny_base(), tiny_config()).eval()
        calls = []
        handle = model.base_model.weight_encoder.register_forward_hook(
            lambda *_: calls.append(1)
        )
        try:
            with torch.no_grad():
                model(torch.randn(2, 6, 16), torch.randn(2, 5, 11))
        finally:
            handle.remove()
        self.assertEqual(len(calls), 1)

    def test_cross_attention_stages_can_be_ablated(self):
        base = tiny_base()
        config = WeightFirstResidualConfig(
            **{
                **tiny_config().__dict__,
                "use_prompt_cross_attention": False,
                "use_weight_cross_attention": False,
            }
        )
        model = WeightFirstResidualRegressor(base, config).eval()
        self.assertIsNone(model.text_projection)
        self.assertIsNone(model.weight_projection)
        with torch.no_grad():
            output = model(torch.randn(2, 6, 16), torch.randn(2, 5, 11))
        self.assertEqual(tuple(output.shape), (2, 5, 4))

    def test_phase_three_unfreezes_base_and_propagates_gradients(self):
        model = WeightFirstResidualRegressor(tiny_base(), tiny_config())
        model.set_base_trainable(True)
        model.train()
        self.assertTrue(model.base_model.training)
        self.assertTrue(all(p.requires_grad for p in model.base_model.parameters()))
        weights = torch.randn(2, 6, 16)
        text = torch.randn(2, 5, 11)
        model(weights, text).square().mean().backward()
        base_gradients = [
            parameter.grad
            for parameter in model.base_model.parameters()
            if parameter.grad is not None
        ]
        self.assertTrue(base_gradients)
        self.assertGreater(
            sum(float(gradient.abs().sum()) for gradient in base_gradients), 0.0
        )

    def test_joint_loss_uses_true_mean_as_base_target(self):
        base = torch.tensor([[[1.0, 3.0], [5.0, 7.0]]])
        residual = torch.tensor([[[0.5, -0.5], [1.0, -1.0]]])
        residual_target = torch.tensor([[[0.0, -1.0], [2.0, -2.0]]])
        base_target = torch.tensor([[[2.0, 2.0], [4.0, 8.0]]])
        final_target = base_target + residual_target
        mask = torch.tensor([[True, False], [True, True]])
        final_loss, base_loss, residual_loss = _joint_loss_components(
            base, residual, final_target, residual_target, mask
        )
        expected_final = (((base + residual) - final_target) ** 2)[:, mask].mean()
        expected_base = ((base - base_target) ** 2)[:, mask].mean()
        expected_residual = ((residual - residual_target) ** 2)[:, mask].mean()
        torch.testing.assert_close(final_loss, expected_final)
        torch.testing.assert_close(base_loss, expected_base)
        torch.testing.assert_close(residual_loss, expected_residual)

    def test_checkpoint_round_trip_is_self_contained(self):
        torch.manual_seed(22)
        model = WeightFirstResidualRegressor(tiny_base(), tiny_config())
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            save_weight_first_residual_model(
                root,
                model,
                training_sample_count=8,
                training_model_count=2,
                seed=42,
                epochs=3,
                base_checkpoint=root / "source",
                base_checkpoint_sha256="abc",
            )
            loaded, metadata = load_weight_first_residual_model(root)
        self.assertEqual(metadata["method"], "weight_first_residual")
        self.assertEqual(loaded.config, model.config)
        for name, tensor in model.state_dict().items():
            torch.testing.assert_close(loaded.state_dict()[name], tensor)


if __name__ == "__main__":
    unittest.main()
