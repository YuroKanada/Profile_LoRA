"""Residual branch built from the existing Joint Transformer architecture."""

from typing import Optional

from torch import nn

from .joint_transformer import JointTransformerConfig, JointTransformerRegressor


class ResidualJointTransformerRegressor(JointTransformerRegressor):
    """Predict a standardized correction to a frozen Prompt-only prediction.

    The frozen Prompt-only branch is evaluated once outside this module. This
    module receives the ordinary prompt-token and LoRA-token inputs and returns
    only the residual. Its final layer is zero initialized, so the complete
    predictor starts exactly at the frozen Prompt-only predictor.
    """

    def __init__(self, config: Optional[JointTransformerConfig] = None) -> None:
        super().__init__(config)
        output_layer = self.regression_head[-1]
        if not isinstance(output_layer, nn.Linear):
            raise TypeError("Residual regression head must end in nn.Linear")
        nn.init.zeros_(output_layer.weight)
        nn.init.zeros_(output_layer.bias)
