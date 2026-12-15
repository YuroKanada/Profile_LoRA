#!/usr/bin/env python3
"""Generate the fixed 50-LoRA/4-prompt/5-scale SD1.5 txt2img pilot."""

from __future__ import annotations

import argparse
import gc
import hashlib
import json
import os
import sys
import time
import types
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import diffusers
import numpy as np
import torch
import transformers
from diffusers import DPMSolverMultistepScheduler, StableDiffusionPipeline
from diffusers.loaders import single_file_utils
from diffusers.models import model_loading_utils
from PIL import PngImagePlugin


DEFAULT_NEGATIVE_PROMPT = (
    "worst quality, low quality, blurry, jpeg artifacts, watermark, signature, "
    "text, cropped, deformed, bad anatomy, bad proportions, extra limbs, extra fingers"
)
ORIGINAL_LOAD_STATE_DICT = model_loading_utils.load_state_dict


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--plan", type=Path, required=True)
    parser.add_argument("--base-model", type=Path, required=True)
    parser.add_argument("--lora-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--results", type=Path, required=True)
    parser.add_argument("--width", type=int, default=512)
    parser.add_argument("--height", type=int, default=512)
    parser.add_argument("--steps", type=int, default=30)
    parser.add_argument("--cfg", type=float, default=7.0)
    parser.add_argument("--negative-prompt", default=DEFAULT_NEGATIVE_PROMPT)
    parser.add_argument("--limit-loras", type=int)
    parser.add_argument("--fail-fast", action="store_true")
    parser.add_argument(
        "--allow-row-failures",
        action="store_true",
        help="Return success after recording row failures; intended only for screening runs.",
    )
    return parser.parse_args()


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def load_plan(path: Path) -> list[dict[str, Any]]:
    rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
    generation_ids = [str(row["generation_id"]) for row in rows]
    if len(generation_ids) != len(set(generation_ids)):
        raise ValueError("generation plan contains duplicate generation_id values")
    return rows


def install_checkpoint_compatibility() -> None:
    try:
        from pytorch_lightning.callbacks.model_checkpoint import ModelCheckpoint  # type: ignore
    except ModuleNotFoundError:
        pl_module = types.ModuleType("pytorch_lightning")
        callbacks_module = types.ModuleType("pytorch_lightning.callbacks")
        checkpoint_module = types.ModuleType("pytorch_lightning.callbacks.model_checkpoint")

        class ModelCheckpoint:  # type: ignore[no-redef]
            pass

        checkpoint_module.ModelCheckpoint = ModelCheckpoint
        callbacks_module.model_checkpoint = checkpoint_module
        pl_module.callbacks = callbacks_module
        sys.modules["pytorch_lightning"] = pl_module
        sys.modules["pytorch_lightning.callbacks"] = callbacks_module
        sys.modules["pytorch_lightning.callbacks.model_checkpoint"] = checkpoint_module
    if hasattr(torch.serialization, "add_safe_globals"):
        torch.serialization.add_safe_globals([ModelCheckpoint])


def load_state_dict_compat(checkpoint_file: Any, variant: str | None = None) -> Any:
    if isinstance(checkpoint_file, dict):
        return checkpoint_file
    extension = os.path.basename(str(checkpoint_file)).rsplit(".", 1)[-1]
    if extension in {"safetensors", "gguf"}:
        return ORIGINAL_LOAD_STATE_DICT(checkpoint_file, variant=variant)
    return torch.load(checkpoint_file, map_location="cpu", weights_only=False)


def build_pipeline(args: argparse.Namespace, device: torch.device) -> StableDiffusionPipeline:
    install_checkpoint_compatibility()
    model_loading_utils.load_state_dict = load_state_dict_compat
    single_file_utils.load_state_dict = load_state_dict_compat
    dtype = torch.float16 if device.type == "cuda" else torch.float32
    pipe = StableDiffusionPipeline.from_single_file(
        str(args.base_model),
        torch_dtype=dtype,
        safety_checker=None,
        requires_safety_checker=False,
    )
    pipe.scheduler = DPMSolverMultistepScheduler.from_config(
        pipe.scheduler.config,
        algorithm_type="dpmsolver++",
        solver_order=2,
        use_karras_sigmas=True,
    )
    pipe.safety_checker = None
    pipe.set_progress_bar_config(disable=True)
    return pipe.to(device)


def clear_lora(pipe: StableDiffusionPipeline) -> None:
    if hasattr(pipe, "unload_lora_weights"):
        pipe.unload_lora_weights()
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def latent_for_seed(
    seed: int,
    pipe: StableDiffusionPipeline,
    width: int,
    height: int,
) -> tuple[torch.Tensor, str]:
    generator = torch.Generator(device="cpu").manual_seed(seed)
    shape = (
        1,
        pipe.unet.config.in_channels,
        height // pipe.vae_scale_factor,
        width // pipe.vae_scale_factor,
    )
    latent_cpu = torch.randn(shape, generator=generator, dtype=torch.float32, device="cpu")
    digest = hashlib.sha256(latent_cpu.numpy().tobytes(order="C")).hexdigest()
    return latent_cpu.to(device=pipe.device, dtype=pipe.unet.dtype), digest


def latest_successes(path: Path) -> dict[str, dict[str, Any]]:
    latest: dict[str, dict[str, Any]] = {}
    if not path.exists():
        return latest
    with path.open(encoding="utf-8") as handle:
        for line in handle:
            if not line.strip():
                continue
            row = json.loads(line)
            latest[str(row["generation_id"])] = row
    return {key: row for key, row in latest.items() if row.get("generation_status") == "success"}


def append_result(path: Path, row: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n")
        handle.flush()
        os.fsync(handle.fileno())


def generate_row(
    pipe: StableDiffusionPipeline,
    row: dict[str, Any],
    args: argparse.Namespace,
    latent: torch.Tensor,
    latent_sha256: str,
    run_id: str,
) -> dict[str, Any]:
    output_path = args.output_dir / str(row["image_relpath"])
    output_path.parent.mkdir(parents=True, exist_ok=True)
    started = time.time()
    def validate_final_latent(_pipe: Any, step: int, _timestep: Any, callback_kwargs: dict[str, Any]) -> dict[str, Any]:
        if step + 1 == args.steps and not bool(torch.isfinite(callback_kwargs["latents"]).all()):
            raise FloatingPointError("non-finite denoised latent at final inference step")
        return callback_kwargs

    result = pipe(
        prompt=str(row["prompt"]),
        negative_prompt=args.negative_prompt,
        width=args.width,
        height=args.height,
        num_inference_steps=args.steps,
        guidance_scale=args.cfg,
        latents=latent.clone(),
        output_type="pil",
        callback_on_step_end=validate_final_latent,
        callback_on_step_end_tensor_inputs=["latents"],
    )
    if len(result.images) != 1:
        raise RuntimeError(f"pipeline returned {len(result.images)} images")
    image = result.images[0]
    png_info = PngImagePlugin.PngInfo()
    png_info.add_text("generation_id", str(row["generation_id"]))
    png_info.add_text("model_id", str(row["model_id"]))
    png_info.add_text("prompt", str(row["prompt"]))
    png_info.add_text("negative_prompt", args.negative_prompt)
    png_info.add_text("scale", str(row["scale"]))
    png_info.add_text("seed", str(row["seed"]))
    png_info.add_text("latent_sha256", latent_sha256)
    temporary = output_path.with_suffix(output_path.suffix + ".tmp")
    image.save(temporary, format="PNG", pnginfo=png_info)
    os.replace(temporary, output_path)
    record = dict(row)
    record.update(
        {
            "generation_status": "success",
            "run_id": run_id,
            "image_path": str(output_path),
            "image_sha256": sha256_file(output_path),
            "file_size_bytes": output_path.stat().st_size,
            "latent_sha256": latent_sha256,
            "negative_prompt": args.negative_prompt,
            "base_model": str(args.base_model),
            "width": args.width,
            "height": args.height,
            "steps": args.steps,
            "cfg": args.cfg,
            "scheduler": "DPMSolverMultistepScheduler",
            "algorithm_type": "dpmsolver++",
            "solver_order": 2,
            "use_karras_sigmas": True,
            "elapsed_seconds": time.time() - started,
        }
    )
    return record


def main() -> int:
    args = parse_args()
    if args.width != 512 or args.height != 512 or args.steps != 30 or args.cfg != 7.0:
        raise ValueError("pilot conditions are fixed at 512x512, 30 steps, CFG 7.0")
    if not args.base_model.is_file():
        raise FileNotFoundError(args.base_model)
    plan = load_plan(args.plan)
    model_order = list(dict.fromkeys(str(row["model_id"]) for row in plan))
    if args.limit_loras is not None:
        model_order = model_order[: args.limit_loras]
    selected = set(model_order)
    plan = [row for row in plan if str(row["model_id"]) in selected]
    grouped: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in plan:
        grouped[str(row["model_id"])].append(row)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type != "cuda":
        raise RuntimeError("pilot generation requires CUDA")
    torch.set_grad_enabled(False)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cudnn.benchmark = False
    torch.use_deterministic_algorithms(True, warn_only=True)

    run_id = os.environ.get("SLURM_JOB_ID") or datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    pipe = build_pipeline(args, device)
    latent_cache: dict[int, tuple[torch.Tensor, str]] = {}
    for seed in sorted({int(row["seed"]) for row in plan}):
        latent_cache[seed] = latent_for_seed(seed, pipe, args.width, args.height)

    run_config = {
        "schema_version": "txt2img-scale-pilot-v1",
        "run_id": run_id,
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "plan": str(args.plan),
        "plan_sha256": sha256_file(args.plan),
        "base_model": str(args.base_model),
        "base_model_sha256": sha256_file(args.base_model),
        "negative_prompt": args.negative_prompt,
        "model_count": len(model_order),
        "planned_image_count": len(plan),
        "width": args.width,
        "height": args.height,
        "steps": args.steps,
        "cfg": args.cfg,
        "scheduler": "DPMSolverMultistepScheduler",
        "algorithm_type": "dpmsolver++",
        "solver_order": 2,
        "use_karras_sigmas": True,
        "batch_size": 1,
        "dtype": str(pipe.unet.dtype),
        "device": str(device),
        "latent_sha256_by_seed": {str(seed): digest for seed, (_, digest) in latent_cache.items()},
        "torch_version": torch.__version__,
        "numpy_version": np.__version__,
        "diffusers_version": diffusers.__version__,
        "transformers_version": transformers.__version__,
        "deterministic_algorithms": True,
        "cublas_workspace_config": os.environ.get("CUBLAS_WORKSPACE_CONFIG"),
        "tf32": False,
        "safety_checker": None,
    }
    config_dir = args.output_dir / "run_configs"
    config_dir.mkdir(parents=True, exist_ok=True)
    (config_dir / f"run_{run_id}.json").write_text(
        json.dumps(run_config, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    print(json.dumps(run_config, ensure_ascii=False, sort_keys=True), flush=True)

    successes = latest_successes(args.results)
    completed = 0
    failures = 0
    for lora_index, model_id in enumerate(model_order, 1):
        rows = grouped[model_id]
        baseline_rows = [row for row in rows if float(row["scale"]) == 0.0]
        nonzero_rows = [row for row in rows if float(row["scale"]) != 0.0]
        clear_lora(pipe)
        print(f"[{lora_index}/{len(model_order)}] model_id={model_id} baseline={len(baseline_rows)}", flush=True)

        for row in baseline_rows:
            output_path = args.output_dir / str(row["image_relpath"])
            if str(row["generation_id"]) in successes and output_path.is_file():
                completed += 1
                print(f"  skip success {row['generation_id']}", flush=True)
                continue
            try:
                latent, latent_hash = latent_cache[int(row["seed"])]
                record = generate_row(pipe, row, args, latent, latent_hash, run_id)
                append_result(args.results, record)
                successes[str(row["generation_id"])] = record
                completed += 1
                print(f"  saved {completed}/{len(plan)} {row['generation_id']}", flush=True)
            except Exception as error:
                failures += 1
                append_result(args.results, {**row, "generation_status": "failed", "run_id": run_id, "error": repr(error)})
                if args.fail_fast:
                    raise

        adapter_name = f"pilot_{model_id}".replace("-", "_")
        lora_path = args.lora_dir / f"{model_id}.safetensors"
        try:
            pipe.load_lora_weights(str(lora_path), adapter_name=adapter_name)
            print(f"  loaded LoRA {lora_path.name}", flush=True)
        except Exception as error:
            failures += len(nonzero_rows)
            for row in nonzero_rows:
                append_result(args.results, {**row, "generation_status": "failed", "run_id": run_id, "error": repr(error)})
            if args.fail_fast:
                raise
            continue

        current_scale: float | None = None
        for row in nonzero_rows:
            output_path = args.output_dir / str(row["image_relpath"])
            if str(row["generation_id"]) in successes and output_path.is_file():
                completed += 1
                print(f"  skip success {row['generation_id']}", flush=True)
                continue
            try:
                scale = float(row["scale"])
                if scale != current_scale:
                    pipe.set_adapters(adapter_name, adapter_weights=scale)
                    current_scale = scale
                latent, latent_hash = latent_cache[int(row["seed"])]
                record = generate_row(pipe, row, args, latent, latent_hash, run_id)
                append_result(args.results, record)
                successes[str(row["generation_id"])] = record
                completed += 1
                print(f"  saved {completed}/{len(plan)} {row['generation_id']}", flush=True)
            except Exception as error:
                failures += 1
                append_result(args.results, {**row, "generation_status": "failed", "run_id": run_id, "error": repr(error)})
                if args.fail_fast:
                    raise
        clear_lora(pipe)

    print(f"completed={completed} failures={failures} planned={len(plan)}", flush=True)
    if failures and not args.allow_row_failures:
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
