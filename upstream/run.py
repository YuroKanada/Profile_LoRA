#!/usr/bin/env python3
"""Run the dataset preparation stages with their stage-specific arguments."""

import argparse
import os
import subprocess
import sys
from pathlib import Path


PIPELINE = Path(__file__).resolve().parent / "pipeline"
DINO_REVISION = "30c1109559f65dea34316b0d4842d35c5771fe11"

SCRIPTS = {
    "pca-fit": ("reconstruct_compress_anyrank_train1000.py", "Restore and flatten LoRA updates and fit training PCA"),
    "pca-transform-eval300": ("transform_eval300_with_train_pca.py", "Project the first 300 held-out LoRAs"),
    "pca-transform-test200": ("transform_test200_with_train_pca.py", "Project the additional 200 held-out LoRAs"),
    "pca-select": ("derive_pca256_from_pca512.py", "Select the leading PCA coordinates within each chunk"),
    "prompts": ("generate_lora_prompts_gptoss.py", "Generate the four prompts per LoRA"),
    "repair-prompts": ("repair_no_trigger_minimals.py", "Repair prompts for LoRAs without a trigger"),
    "prepare-candidates": ("prepare_eval300_candidates.py", "Prepare the held-out candidate order"),
    "download-loras": ("download_anyrank_train_loras.py", "Fetch the LoRA inputs and write the download manifest"),
    "prepare-pilot50": ("prepare_txt2img_pilot50.py", "Prepare the source pilot generation plan"),
    "prepare-seedcheck5": ("prepare_seedcheck5.py", "Prepare the seedcheck5 generation plan"),
    "prepare-seedstudy100": ("prepare_seedstudy100.py", "Prepare or finalize seedstudy100 generation"),
    "prepare-train": ("prepare_train1000_generation.py", "Prepare or finalize Train1000 generation"),
    "prepare-replacement": ("prepare_replacement94629.py", "Prepare or finalize replacement LoRA generation"),
    "prepare-eval300": ("prepare_eval300_generation.py", "Prepare smoke jobs, select LoRAs, or finalize Eval300"),
    "prepare-test200": ("prepare_test200_generation.py", "Prepare smoke jobs, select LoRAs, or finalize the additional 200"),
    "generate-pilot50": ("generate_txt2img_scale_pilot.py", "Generate pilot50 images"),
    "generate-train": ("generate_txt2img_train.py", "Generate images with the Train1000 version"),
    "generate-replacement": ("generate_txt2img_train.py", "Generate images for the replacement LoRA"),
    "generate-eval": ("generate_txt2img_scale_pilot.py", "Generate images for Eval300 or the additional 200"),
    "generate-seedcheck5": ("generate_txt2img_train.py", "Generate seedcheck5 source images"),
    "generate-seedstudy100": ("generate_txt2img_train.py", "Generate seedstudy100 source images"),
    "prepare-scoring": ("prepare_pilot_scoring_manifest.py", "Prepare the per-image scoring manifest"),
    "prepare-seedstudy-scoring": ("prepare_seedstudy_scoring_manifest.py", "Prepare the original seedstudy100 scoring manifest"),
    "score-dinov3": ("score_pilot_dinov3.py", "Score Image Change against the scale-zero image"),
    "score-seedstudy-dinov3": ("score_seedstudy_dinov3.py", "Run the seedstudy100 version of DINOv3 scoring"),
    "score-hpsv3": ("score_pilot_hpsv3.py", "Score Preference"),
    "score-qrealign": ("score_pilot_qrealign.py", "Score Aesthetic Quality and Visual Quality"),
    "validate-train-scores": ("validate_train1000_scores.py", "Validate and join the Train999 per-image scores"),
    "validate-seedstudy-scores": ("validate_seedstudy100_scores.py", "Validate the seedstudy100 scores"),
    "build-train-curves": ("build_revised_train1000_teacher_curves.py", "Build the revised 1,000-LoRA teacher curves"),
    "build-eval300-curves": ("build_eval300_teacher_curves.py", "Build the first 300 held-out teacher curves"),
    "build-test200-curves": ("build_test200_teacher_curves.py", "Build the additional 200 held-out teacher curves"),
    "combine-test500": ("combine_test300_plus200.py", "Combine the held-out curves and PCA inputs"),
    "resplit-train": ("resplit_train1000_remaining.py", "Split an interrupted Train1000 generation shard"),
    "finalize-train-recovery": ("finalize_train1000_recovery.py", "Finalize Train1000 after restarting a shard"),
}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="stage", required=True, metavar="stage")
    for name, (_, description) in SCRIPTS.items():
        commands.add_parser(name, help=description, add_help=False)
    args, remaining = parser.parse_known_args()
    script, _ = SCRIPTS[args.stage]
    defaults = []
    environment = os.environ.copy()
    if args.stage.startswith("generate-"):
        environment.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    if args.stage in {"score-dinov3", "score-seedstudy-dinov3"}:
        defaults = ["--revision", DINO_REVISION, "--batch-groups", "2"]
    return subprocess.call(
        [sys.executable, "-B", str(PIPELINE / script), *defaults, *remaining],
        env=environment,
    )


if __name__ == "__main__":
    raise SystemExit(main())
