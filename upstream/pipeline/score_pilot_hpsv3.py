#!/usr/bin/env python3
"""Score pilot images with HPSv3, resumably."""

from __future__ import annotations

import argparse
import time

import torch

from hpsv3 import HPSv3RewardInferencer

from pilot_scoring_common import append_jsonl, image_path, load_completed, read_jsonl


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--manifest", required=True)
    parser.add_argument("--image-root", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--limit-images", type=int)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--checkpoint")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    rows = read_jsonl(args.manifest)
    if args.limit_images is not None:
        rows = rows[: args.limit_images]
    completed = load_completed(args.output, "generation_id")
    pending = [row for row in rows if str(row["generation_id"]) not in completed]
    print(f"HPSv3 loading; pending={len(pending)} completed={len(completed)}", flush=True)
    inferencer = HPSv3RewardInferencer(
        checkpoint_path=args.checkpoint,
        device=args.device,
    )
    base_revision = getattr(inferencer.model.config, "_commit_hash", None)

    start = time.time()
    for offset in range(0, len(pending), args.batch_size):
        batch = pending[offset : offset + args.batch_size]
        prompts = [str(row["prompt"]) for row in batch]
        paths = [str(image_path(row, args.image_root)) for row in batch]
        with torch.inference_mode():
            rewards = inferencer.reward(prompts, paths)
        rewards = rewards.detach().float().cpu()
        if rewards.ndim == 1:
            rewards = rewards[:, None]

        output_rows = []
        for index, row in enumerate(batch):
            result = {
                "schema_version": "pilot-hpsv3-score-v1",
                "generation_id": str(row["generation_id"]),
                "group_id": row["group_id"],
                "model_id": str(row["model_id"]),
                "prompt_type": row["prompt_type"],
                "seed": int(row["seed"]),
                "scale": float(row["scale"]),
                "hpsv3": float(rewards[index, 0].item()),
                "scorer_model": "MizzenAI/HPSv3",
                "scorer_revision": "4f81e3e09edd82fe3c5f636444c721b592a735ca",
                "base_model_revision": base_revision or "resolved-from-cache",
            }
            if rewards.shape[1] > 1:
                result["hpsv3_uncertainty_raw"] = float(rewards[index, 1].item())
            output_rows.append(result)
        append_jsonl(args.output, output_rows)
        print(f"HPSv3 images {min(offset + len(batch), len(pending))}/{len(pending)}", flush=True)

    print(f"HPSv3 complete elapsed_seconds={time.time() - start:.2f}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
