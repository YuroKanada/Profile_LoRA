#!/usr/bin/env python3
"""Compute DINOv3 embeddings and within-group distance from scale zero."""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import torch
import torch.nn.functional as F
from PIL import Image
from transformers import AutoImageProcessor, AutoModel

from pilot_scoring_common import append_jsonl, group_rows, image_path, load_completed, read_jsonl


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--manifest", required=True)
    parser.add_argument("--image-root", required=True)
    parser.add_argument("--output", required=True)
    # This is the public timm packaging of Meta's DINOv3 ViT-L/16 LVD-1689M
    # weights.  The equivalent facebook/* Hub repository requires accepting a
    # gated license and authentication, which is undesirable for reproducible
    # unattended Slurm jobs.
    parser.add_argument("--model", default="timm/vit_large_patch16_dinov3.lvd1689m")
    parser.add_argument("--revision", default=None)
    parser.add_argument("--batch-groups", type=int, default=4)
    parser.add_argument("--limit-groups", type=int)
    parser.add_argument("--device", default="cuda")
    return parser.parse_args()


def pooled_features(model, inputs: dict[str, torch.Tensor]) -> torch.Tensor:
    output = model(**inputs)
    pooled = getattr(output, "pooler_output", None)
    if pooled is None:
        pooled = output.last_hidden_state[:, 0]
    return F.normalize(pooled.float(), dim=-1)


def main() -> int:
    args = parse_args()
    groups = group_rows(read_jsonl(args.manifest))
    if args.limit_groups is not None:
        groups = groups[: args.limit_groups]
    completed = load_completed(args.output, "generation_id")
    original_group_count = len(groups)
    groups = [
        members
        for members in groups
        if any(str(row["generation_id"]) not in completed for row in members)
    ]
    print(
        f"DINOv3 pending_groups={len(groups)} completed_groups={original_group_count - len(groups)}",
        flush=True,
    )

    print(f"loading model={args.model} revision={args.revision or 'main'}", flush=True)
    processor = AutoImageProcessor.from_pretrained(args.model, revision=args.revision)
    model = AutoModel.from_pretrained(
        args.model,
        revision=args.revision,
        dtype=torch.bfloat16,
    ).to(args.device).eval()
    resolved_revision = getattr(model.config, "_commit_hash", None)
    print(f"loaded revision={resolved_revision}", flush=True)

    start = time.time()
    total_groups = len(groups)
    for batch_start in range(0, total_groups, args.batch_groups):
        batch_groups = groups[batch_start : batch_start + args.batch_groups]
        flat_rows = [row for members in batch_groups for row in members]
        images = []
        for row in flat_rows:
            with Image.open(image_path(row, args.image_root)) as image:
                images.append(image.convert("RGB"))
        inputs = processor(images=images, return_tensors="pt")
        inputs = {key: value.to(args.device) for key, value in inputs.items()}
        with torch.inference_mode():
            features = pooled_features(model, inputs).cpu()

        output_rows = []
        cursor = 0
        for members in batch_groups:
            group_features = features[cursor : cursor + len(members)]
            cursor += len(members)
            base_index = next(i for i, row in enumerate(members) if float(row["scale"]) == 0.0)
            cosines = group_features @ group_features[base_index]
            for row, cosine in zip(members, cosines.tolist()):
                generation_id = str(row["generation_id"])
                if generation_id in completed:
                    continue
                output_rows.append(
                    {
                        "schema_version": "pilot-dinov3-score-v1",
                        "generation_id": generation_id,
                        "group_id": row["group_id"],
                        "model_id": str(row["model_id"]),
                        "prompt_type": row["prompt_type"],
                        "seed": int(row["seed"]),
                        "scale": float(row["scale"]),
                        "dinov3_cosine_to_scale0": float(cosine),
                        "dinov3_effect_to_scale0": float(1.0 - cosine),
                        "scorer_model": args.model,
                        "scorer_revision": resolved_revision or args.revision or "main",
                    }
                )
        append_jsonl(args.output, output_rows)
        done = min(batch_start + len(batch_groups), total_groups)
        print(f"DINOv3 groups {done}/{total_groups} rows_written={len(output_rows)}", flush=True)

    print(f"DINOv3 complete elapsed_seconds={time.time() - start:.2f}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
