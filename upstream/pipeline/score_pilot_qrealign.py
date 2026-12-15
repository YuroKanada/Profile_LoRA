#!/usr/bin/env python3
"""Score image quality and aesthetics with Q-ReAlign-Pro."""

from __future__ import annotations

import argparse
import time

import torch
from PIL import Image
from torchvision.transforms.functional import pil_to_tensor

import pyiqa

from pilot_scoring_common import append_jsonl, image_path, load_completed, read_jsonl


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--manifest", required=True)
    parser.add_argument("--image-root", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--metric", default="qrealign-pro")
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--limit-images", type=int)
    parser.add_argument("--device", default="cuda")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    rows = read_jsonl(args.manifest)
    if args.limit_images is not None:
        rows = rows[: args.limit_images]
    completed = load_completed(args.output, "generation_id")
    pending = [row for row in rows if str(row["generation_id"]) not in completed]
    print(f"Q-ReAlign loading metric={args.metric}; pending={len(pending)}", flush=True)
    metric = pyiqa.create_metric(args.metric, device=args.device)
    model_config = getattr(getattr(metric, "net", None), "model", None)
    resolved_revision = getattr(getattr(model_config, "config", None), "_commit_hash", None)

    start = time.time()
    for offset in range(0, len(pending), args.batch_size):
        batch = pending[offset : offset + args.batch_size]
        tensors = []
        for row in batch:
            with Image.open(image_path(row, args.image_root)) as image:
                tensors.append(pil_to_tensor(image.convert("RGB")).float().div_(255.0))
        images = torch.stack(tensors).to(args.device)
        with torch.inference_mode():
            quality = metric(images, task_="quality").detach().float().cpu().reshape(-1)
            aesthetic = metric(images, task_="aesthetic").detach().float().cpu().reshape(-1)
        output_rows = []
        for index, row in enumerate(batch):
            output_rows.append(
                {
                    "schema_version": "pilot-qrealign-score-v1",
                    "generation_id": str(row["generation_id"]),
                    "group_id": row["group_id"],
                    "model_id": str(row["model_id"]),
                    "prompt_type": row["prompt_type"],
                    "seed": int(row["seed"]),
                    "scale": float(row["scale"]),
                    "qrealign_quality": float(quality[index].item()),
                    "qrealign_aesthetic": float(aesthetic[index].item()),
                    "scorer_model": "q-future/Q-ReAlign-Pro-9B",
                    "scorer_revision": resolved_revision or "resolved-from-cache",
                }
            )
        append_jsonl(args.output, output_rows)
        print(f"Q-ReAlign images {min(offset + len(batch), len(pending))}/{len(pending)}", flush=True)

    print(f"Q-ReAlign complete elapsed_seconds={time.time() - start:.2f}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
