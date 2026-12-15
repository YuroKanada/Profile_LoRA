from .global_mean import GlobalMeanModel

__all__ = [
    "GlobalMeanModel",
    "ICMRLayerWiseEncoder",
    "JointTransformerConfig",
    "JointTransformerRegressor",
    "ResidualJointTransformerRegressor",
    "CrossResidualTransformerConfig",
    "CrossResidualTransformerRegressor",
    "GLNetConditionedConfig",
    "GLNetConditionedRegressor",
    "GLNetWeightOnlyConfig",
    "GLNetWeightOnlyRegressor",
    "WeightFirstResidualConfig",
    "WeightFirstResidualRegressor",
]


def __getattr__(name):
    """Keep the NumPy-only Global Mean install independent of optional torch."""

    if name in {
        "ICMRLayerWiseEncoder",
        "JointTransformerConfig",
        "JointTransformerRegressor",
        "ResidualJointTransformerRegressor",
        "CrossResidualTransformerConfig",
        "CrossResidualTransformerRegressor",
        "GLNetConditionedConfig",
        "GLNetConditionedRegressor",
        "GLNetWeightOnlyConfig",
        "GLNetWeightOnlyRegressor",
        "WeightFirstResidualConfig",
        "WeightFirstResidualRegressor",
    }:
        from .joint_transformer import (
            ICMRLayerWiseEncoder,
            JointTransformerConfig,
            JointTransformerRegressor,
        )
        from .residual_joint_transformer import ResidualJointTransformerRegressor
        from .cross_residual_transformer import (
            CrossResidualTransformerConfig,
            CrossResidualTransformerRegressor,
        )
        from .glnet_conditioned import (
            GLNetConditionedConfig,
            GLNetConditionedRegressor,
            GLNetWeightOnlyConfig,
            GLNetWeightOnlyRegressor,
        )
        from .weight_first_residual import (
            WeightFirstResidualConfig,
            WeightFirstResidualRegressor,
        )

        values = {
            "ICMRLayerWiseEncoder": ICMRLayerWiseEncoder,
            "JointTransformerConfig": JointTransformerConfig,
            "JointTransformerRegressor": JointTransformerRegressor,
            "ResidualJointTransformerRegressor": ResidualJointTransformerRegressor,
            "CrossResidualTransformerConfig": CrossResidualTransformerConfig,
            "CrossResidualTransformerRegressor": CrossResidualTransformerRegressor,
            "GLNetConditionedConfig": GLNetConditionedConfig,
            "GLNetConditionedRegressor": GLNetConditionedRegressor,
            "GLNetWeightOnlyConfig": GLNetWeightOnlyConfig,
            "GLNetWeightOnlyRegressor": GLNetWeightOnlyRegressor,
            "WeightFirstResidualConfig": WeightFirstResidualConfig,
            "WeightFirstResidualRegressor": WeightFirstResidualRegressor,
        }
        return values[name]
    raise AttributeError("module {!r} has no attribute {!r}".format(__name__, name))
