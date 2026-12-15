"""Predict a scaling curve for a LoRA and one or more prompts."""

import argparse
import json
from pathlib import Path

import torch

from ..constants import METRICS, SCALES
from ..features.clip_text import DREAMSHAPER_8_REPO, FrozenDreamShaperTextEncoder
from ..features.lora_pca import load_lora_pca_tokens
from ..io_utils import write_json
from ..joint_training import AMP_MODES, resolve_amp_mode
from ..normalization import TargetStandardizer
from ..prompt_training import resolve_device
from ..targets import enforce_structural_targets
from ..weight_first_residual_training import _autocast_context, load_weight_first_residual_model


def predict(model, weight_tokens, prompts, encoder, standardizer, device, amp, batch_size):
    model.to(device).eval()
    weights = torch.as_tensor(weight_tokens, device=device, dtype=torch.float32)
    curves = []
    with torch.inference_mode():
        for start in range(0, len(prompts), batch_size):
            text, mask, _, _ = encoder.encode_tokens(prompts[start : start + batch_size], batch_size)
            text = torch.as_tensor(text, device=device, dtype=torch.float32)
            mask = torch.as_tensor(mask, device=device, dtype=torch.bool)
            with _autocast_context(amp):
                base, residual = model.forward_components(
                    weights.expand(len(text), -1, -1), text, text_attention_mask=mask
                )
            standardized = (base.float() + residual.float()).cpu().numpy()
            curves.extend(enforce_structural_targets(standardizer.inverse_transform(standardized)).tolist())
    return curves


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--standardizer", type=Path)
    parser.add_argument("--scores", type=Path, required=True, help="Directory of PCA128 per-layer NPZ files")
    parser.add_argument("--category-order", type=Path, required=True)
    parser.add_argument("--model-id", required=True)
    parser.add_argument("--prompt", action="append", required=True)
    parser.add_argument("--clip-model", default=DREAMSHAPER_8_REPO, help="Model ID or path to the frozen CLIP snapshot")
    parser.add_argument("--device", default="auto")
    parser.add_argument("--amp", choices=AMP_MODES, default="auto")
    parser.add_argument("--encoder-dtype", choices=("auto", "float16", "float32"), default="auto")
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--output", type=Path, help="Write JSON to this path instead of stdout")
    args = parser.parse_args()
    if args.batch_size < 1 or any(not prompt.strip() for prompt in args.prompt):
        parser.error("batch size must be positive and prompts must be non-empty")

    device = resolve_device(args.device)
    amp = resolve_amp_mode(args.amp, device)
    model, _ = load_weight_first_residual_model(args.checkpoint)
    standardizer = TargetStandardizer.load(args.standardizer or args.checkpoint / "target_standardizer.json")
    weights, _ = load_lora_pca_tokens(
        args.scores,
        args.category_order,
        requested_model_ids=[args.model_id],
        expected_num_layers=model.config.num_weight_tokens,
        expected_dim=model.config.weight_input_dim,
    )
    encoder = FrozenDreamShaperTextEncoder(
        model_name=args.clip_model, device=str(device), encoder_dtype=args.encoder_dtype
    )
    curves = predict(model, weights, args.prompt, encoder, standardizer, device, amp, args.batch_size)
    report = {
        "model_id": args.model_id,
        "scales": list(SCALES),
        "metrics": list(METRICS),
        "predictions": [{"prompt": prompt, "curve": curve} for prompt, curve in zip(args.prompt, curves)],
    }
    if args.output is None:
        print(json.dumps(report, ensure_ascii=False, indent=2))
    else:
        write_json(args.output, report)


if __name__ == "__main__":
    main()
