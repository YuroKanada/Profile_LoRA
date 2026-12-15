"""Train the staged prompt-then-weight cross-attention residual model."""

import argparse

from ..cross_residual_training import save_cross_residual_model
from ..models.cross_residual_transformer import (
    CrossResidualTransformerConfig,
    CrossResidualTransformerRegressor,
)
from .run_residual_joint_transformer import (
    build_parser as build_residual_parser,
    run_residual_experiment,
)


def build_parser() -> argparse.ArgumentParser:
    # Data preparation, frozen Prompt-only inference and optimization are
    # intentionally identical to the residual Joint baseline.
    parser = build_residual_parser()
    parser.description = (
        "Train prompt-then-weight cross-attention as a frozen-Prompt residual"
    )
    # The inherited full-self-attention option is not part of this model.
    for action in parser._actions:
        if action.dest == "joint_encoder_layers":
            action.help = argparse.SUPPRESS
    parser.add_argument("--prompt-cross-layers", type=int, default=1)
    parser.add_argument("--weight-cross-layers", type=int, default=1)
    parser.set_defaults(wandb_group="cross-residual-transformer")
    return parser


def main() -> None:
    args = build_parser().parse_args()
    config = CrossResidualTransformerConfig(
        weight_encoder_layers=args.weight_encoder_layers,
        prompt_cross_layers=args.prompt_cross_layers,
        weight_cross_layers=args.weight_cross_layers,
        num_attention_heads=args.attention_heads,
        feedforward_dim=args.feedforward_dim,
        regression_hidden_dim=args.regression_hidden_dim,
        dropout=args.dropout,
    )
    run_residual_experiment(
        args,
        config=config,
        model_factory=CrossResidualTransformerRegressor,
        save_model=save_cross_residual_model,
        method="cross_residual_transformer",
        run_schema="bigcomp-cross-residual-run-v1",
        branch_directory_name="cross_residual_branch",
        tags_prefix="cross-residual",
    )


if __name__ == "__main__":
    main()
