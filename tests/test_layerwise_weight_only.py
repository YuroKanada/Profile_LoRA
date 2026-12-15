import unittest

import torch
from torch import nn

from bigcomp.constants import METRICS, SCALES
from bigcomp.models.layerwise_weight_only import (
    LayerWiseWeightOnlyConfig,
    LayerWiseWeightOnlyRegressor,
)


def tiny_config(**overrides):
    values = {
        "weight_input_dim": 16,
        "hidden_dim": 16,
        "num_weight_tokens": 6,
        "weight_encoder_layers": 1,
        "num_attention_heads": 4,
        "feedforward_dim": 32,
        "regression_hidden_dim": 8,
        "dropout": 0.0,
        "aggregator_hidden_dim": 4,
        "aggregator_dropout": 0.0,
    }
    values.update(overrides)
    return LayerWiseWeightOnlyConfig(**values)


class LayerWiseWeightOnlyTests(unittest.TestCase):
    def test_output_shape_mask_and_normalization(self):
        torch.manual_seed(4)
        config = tiny_config()
        model = LayerWiseWeightOnlyRegressor(config).eval()
        self.assertIsInstance(model.weight_encoder.output_norm, nn.LayerNorm)
        weights = torch.randn(2, config.num_weight_tokens, config.weight_input_dim)
        mask = torch.tensor(
            [[True, True, True, False, False, False], [True] * 6]
        )
        changed = weights.clone()
        changed[~mask] = 1000.0
        with torch.no_grad():
            prediction = model(weights, mask)
            changed_prediction = model(changed, mask)
        self.assertEqual(
            tuple(prediction.shape), (2, len(SCALES), len(METRICS))
        )
        torch.testing.assert_close(prediction, changed_prediction)

if __name__ == "__main__":
    unittest.main()
