import argparse
from pathlib import Path

from ..data import load_curve_dataset
from ..features.clip_text import (
    DREAMSHAPER_8_REPO,
    DREAMSHAPER_8_REVISION,
    FrozenDreamShaperTextEncoder,
    build_clip_token_metadata,
    save_clip_token_features,
)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Cache frozen DreamShaper 8 CLIP 77-token prompt sequences"
    )
    parser.add_argument("--train-curves", type=Path, required=True)
    parser.add_argument("--test-curves", type=Path, required=True)
    parser.add_argument("--prompts", type=Path, required=True)
    parser.add_argument("--train-output", type=Path, required=True)
    parser.add_argument("--test-output", type=Path, required=True)
    parser.add_argument("--model-name", default=DREAMSHAPER_8_REPO)
    parser.add_argument("--revision", default=DREAMSHAPER_8_REVISION)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--device", default="auto")
    parser.add_argument(
        "--encoder-dtype", choices=("auto", "float16", "float32"), default="auto"
    )
    return parser


def _encode_and_save(encoder, samples, path, batch_size):
    embeddings, attention_mask, truncated_count, maximum_tokens = encoder.encode_tokens(
        [sample.prompt for sample in samples], batch_size=batch_size
    )
    metadata = build_clip_token_metadata(encoder, truncated_count, maximum_tokens)
    metadata["sample_count"] = len(samples)
    metadata["model_count"] = len({sample.model_id for sample in samples})
    save_clip_token_features(path, samples, embeddings, attention_mask, metadata)
    print(
        "Saved {} token sequences to {} (truncated prompts: {}, max tokens: {})".format(
            len(samples), path, truncated_count, maximum_tokens
        )
    )


def main() -> None:
    args = build_parser().parse_args()
    train_samples = load_curve_dataset(args.train_curves, args.prompts)
    test_samples = load_curve_dataset(args.test_curves, args.prompts)
    train_ids = {sample.model_id for sample in train_samples}
    test_ids = {sample.model_id for sample in test_samples}
    overlap = sorted(train_ids & test_ids)
    if overlap:
        raise ValueError("Train/test LoRA overlap detected: {}".format(overlap))

    encoder = FrozenDreamShaperTextEncoder(
        model_name=args.model_name,
        revision=args.revision,
        device=args.device,
        encoder_dtype=args.encoder_dtype,
    )
    _encode_and_save(encoder, train_samples, args.train_output, args.batch_size)
    _encode_and_save(encoder, test_samples, args.test_output, args.batch_size)


if __name__ == "__main__":
    main()
