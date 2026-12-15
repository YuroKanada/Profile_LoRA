import argparse
from pathlib import Path

from ..data import create_lora_split, load_curve_dataset, save_lora_split


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Create a deterministic LoRA-level split")
    parser.add_argument("--curves", type=Path, required=True)
    parser.add_argument("--prompts", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--validation-fraction", type=float, default=0.2)
    parser.add_argument("--seed", type=int, default=42)
    return parser


def main() -> None:
    args = build_parser().parse_args()
    samples = load_curve_dataset(args.curves, args.prompts)
    split = create_lora_split(samples, args.validation_fraction, args.seed)
    save_lora_split(args.output, split)
    print(
        "Saved {} train / {} validation LoRA IDs to {}".format(
            len(split.train_model_ids), len(split.validation_model_ids), args.output
        )
    )


if __name__ == "__main__":
    main()
