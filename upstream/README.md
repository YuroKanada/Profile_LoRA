# Dataset preparation and PCA

Run these commands from the repository root. Each stage uses its own Python environment. Run `python upstream/run.py --help` to list stages and `python upstream/run.py STAGE --help` for inputs and options.

The repository includes the recorded LoRA ID lists and the [shared 264-layer order](../configs/category_order264.json). The metadata and acquisition manifest, raw LoRA adapters, base and scoring models, generated images, and predictor checkpoints are runtime inputs or outputs. Use the recorded prompts and frozen validation split when replaying the reported predictor runs.

## Environments

| Stage | Recorded environment |
| --- | --- |
| LoRA acquisition and prompt preparation | Python 3.12.3 and `requests` for downloading LoRAs. The prompt stages call Ollama 0.23.2 with `gpt-oss:120b` MXFP4. Pull the model with `ollama pull gpt-oss:120b` and set `OLLAMA_BASE_URL` to the running server. Use `CIVITAI_API_KEY` in the local environment if Civitai requires authentication. |
| Image generation and PCA | [Image-generation Dockerfile](docker/Dockerfile.img2img) with PyTorch 2.4.1+cu121, Diffusers 0.32.1 and Transformers 4.44.2. For PCA-only use, install PyTorch 2.4.1 and [the reference dependencies](../requirements/pca-reference.txt). The original fit ran on CPU. |
| DINOv3, Q-ReAlign and curve aggregation | [Scoring Dockerfile](docker/Dockerfile.scoring-modern) with Transformers 5.13.1 and PyIQA 0.1.16. Its default base is a public PyTorch 2.4.1 CUDA 12.1 image. The recorded environment used torchvision 0.19.1+cu121 and a lab image. |
| HPSv3 | [HPSv3 Dockerfile](docker/Dockerfile.hpsv3) with PyTorch 2.6.0+cu124 and HPSv3 source at `bd0c5fcb5f587617b0169c07222ab78d01e2f3c2`. |

## Fit and project PCA

Each layer reconstructs the dense update as `(alpha / rank) * (B @ A)`. The fit flattens and chunks the layer, then learns centered randomized PCA coordinates on Train1000 only. Preserve the output `pca_basis/` directory to project Test500 or new adapters. The scripts load adapters named `<model_id>.safetensors`.

```bash
train_ids=upstream/ids/stylus_sd15_anyrank_train1000_revised_ids.txt
eval300_ids=upstream/ids/selected_eval300_ids.txt
test200_ids=upstream/ids/selected_ids.txt
layers=configs/category_order264.json
train_pca=work/pca512/train

python upstream/run.py pca-fit \
  --ids "$train_ids" --lora-dir data/train/loras --category-json "$layers" \
  --output-dir "$train_pca" --manifest "$train_pca/manifest.jsonl" \
  --device cpu --components 512 --seed 42 --oversample 8 --power-iterations 2

python upstream/run.py pca-transform-eval300 \
  --ids "$eval300_ids" --train-ids "$train_ids" --lora-dir data/test/loras \
  --category-json "$layers" --train-pca-dir "$train_pca" \
  --output-dir work/eval300_pca512 --manifest work/eval300_pca512/manifest.jsonl

python upstream/run.py pca-transform-test200 \
  --ids "$test200_ids" --train-ids "$train_ids" --lora-dir data/test/loras \
  --category-json "$layers" --train-pca-dir "$train_pca" --expected-models 200 \
  --output-dir work/test200_pca512 --manifest work/test200_pca512/manifest.jsonl

for dim in 256 128; do
  python upstream/run.py pca-select --train-ids "$train_ids" --category-json "$layers" \
    --train-source "$train_pca" --train-output "work/pca${dim}/train" \
    --eval-source work/eval300_pca512 --eval-ids "$eval300_ids" \
    --eval-output "work/eval300_pca${dim}" --target-components "$dim"
  python upstream/run.py pca-select --train-ids "$train_ids" --category-json "$layers" \
    --train-source "$train_pca" --train-output "work/pca${dim}/train" \
    --eval-source work/test200_pca512 --eval-ids "$test200_ids" \
    --eval-output "work/test200_pca${dim}" --target-components "$dim" \
    --eval-model-count 200 --eval-only
done
```

The PCA128 subset retains the leading 128, 64 or 32 coordinates per chunk for layers with one, two or four chunks respectively. The Test500 merge reads each held-out split at dimensions 512, 256 and 128. Each PCA root contains `scores/`, `run_config.json` and `manifest.jsonl`. Each layer's NPZ stores `vectors`, ordered `model_ids` and the scalar `category`.

### Project a new adapter

Use the same Train1000 basis as the checkpoint. Put the adapter at `data/new/loras/YOUR_MODEL_ID.safetensors` and write its ID on a single line in `data/new/ids.txt`. With the PCA variables from above, run:

```bash
python upstream/run.py pca-transform-test200 \
  --ids data/new/ids.txt --train-ids "$train_ids" --lora-dir data/new/loras \
  --category-json "$layers" --train-pca-dir "$train_pca" --expected-models 1 \
  --output-dir work/new_pca512 --manifest work/new_pca512/manifest.jsonl

python upstream/run.py pca-select --train-ids "$train_ids" --category-json "$layers" \
  --train-source "$train_pca" --train-output work/pca128/train \
  --eval-source work/new_pca512 --eval-ids data/new/ids.txt --eval-output work/new_pca128 \
  --target-components 128 --eval-model-count 1 --eval-only
```

Pass `work/new_pca128/scores` to [`bigcomp-predict`](../README.md#inference).

## Generate prompts and images

1. Run `download-loras` with the acquisition metadata and the desired model IDs when you need the raw adapters. The train and held-out ID lists are in [`ids/`](ids/).
2. Run `prompts --limit 2000 --seed 42` and then `repair-prompts`. The [prompt-generation source](pipeline/generate_lora_prompts_gptoss.py) defines the templates and emits JSONL with `model_id` and a `prompts` object containing `minimal`, `core`, `context_1` and `context_2`. During the original run, the classification for LoRA `12804` was manually set to `person_focused_style` and its minimal prompt to `a person`.
3. Run `prepare-pilot50`, `generate-pilot50`, `prepare-seedcheck5`, `generate-seedcheck5`, `prepare-seedstudy100` and `generate-seedstudy100` for the reuse sources. The SeedStudy100 selection reads the original Train1000 PCA512 features and the rank report `data/stylus_sd15_anyrank_train1000_rank_distribution.json` from the dataset workspace.
4. Use `prepare-train` and `generate-train` with seeds 42, 123 and 456. Train1000 reuses 6,000 SeedStudy100 images. Generate the 60 replacement images for model `94629` with `prepare-replacement` and `generate-replacement`. The revised split drops `360686`.
5. For held-out generation, use `prepare-candidates` with seed `20260918` and a reserve of 320 for Eval300. For the additional 200 use seed `20261005`, a reserve of 220, and exclude the Eval300 IDs. Run `prepare-eval300` or `prepare-test200` with `prepare-smoke`, generate the smoke batch with `generate-eval`, run `finalize-smoke`, generate the full batch and run `finalize-generation`. The additional run takes `--candidate-count 220 --target-count 200 --forbidden-ids upstream/ids/selected_eval300_ids.txt`.

The planning scripts use `--root` for a local experiment workspace whose `data/` directory follows the original input naming. The input names include `stylusdocsv2_sd15_anyrank_layer264_valid_metadata_2000.jsonl`, `gptoss120b_prompts_all2000_v1p2.jsonl`, the relevant training ID lists, download manifests and prior experiment outputs. Copy the recorded ID lists needed by the planning stages from `upstream/ids/`. The generation CLIs accept paths to plans, checkpoints, adapter directories and outputs.

The generation settings use DreamShaper 8, scales `0.0, 0.4, 0.8, 1.2, 1.6`, 512×512 images, 30 steps and CFG 7.0. Held-out generation uses seeds `1198203812, 2809303199, 4047181005, 1033692107, 3743313549`. Each group of scales shares a LoRA, prompt, seed and initial latent.

## Score images and build teacher curves

1. Run `prepare-scoring` for each generated experiment to write `scores_v1/eval_manifest.jsonl`. Pass `--exclude-model-id 360686` on the original training run.
2. Pass each manifest and image directory to `score-dinov3`, `score-hpsv3` and `score-qrealign`. Put the files in `scores_v1/raw/` as `dinov3.jsonl`, `hpsv3.jsonl` and `qrealign.jsonl`. DINOv3 measures `1 - cosine` from the matching scale-zero image. The historical DINOv3 revision is `30c1109559f65dea34316b0d4842d35c5771fe11`, applied by the launcher. The scoring code uses the model libraries to resolve HPSv3 and Q-ReAlign weights. To reproduce the original runs, make the HPSv3 revision `4f81e3e09edd82fe3c5f636444c721b592a735ca` and Q-ReAlign revision `cad9fd16568fbbe428f7b19523ba29bdd2c40ce9` available in those environments.
3. Run `validate-train-scores --expected-images 59940 --expected-loras 999` and then `build-train-curves` with the replacement scores and revised IDs. Use `--output data/train` to match the predictor config. Run `build-eval300-curves` and `build-test200-curves` separately with their PCA512 roots and generated experiments. For the additional run, pass `--ids "$test200_ids" --expected-loras 200 --forbidden-ids "$eval300_ids"`.
4. Combine the held-out sets using the two curve output directories as `--old-curves` and `--new-curves`:

   ```bash
   python upstream/run.py combine-test500 \
     --old-ids "$eval300_ids" --new-ids "$test200_ids" --output-ids work/test500_ids.txt \
     --old-curves work/eval300_curves --new-curves work/test200_curves --output-curves data/test \
     --old-pca-prefix work/eval300_pca --new-pca-prefix work/test200_pca \
     --output-pca-prefix work/test500_pca
   ```

In `configs/paths.local.json`, point `train_curves` and `test_curves` to the two `teacher_curve_vectors.jsonl` files, and `prompts` and `metadata` to your prompt and LoRA metadata files. Use the recorded validation split for `split`. With the example `work_root`, set `train_pca512` to `pca512/train/scores` and `test_pca512` to `test500_pca512/scores`. Continue with the [predictor's Test500 workflow](../README.md#train-the-proposed-model).

Each curve row contains `model_id`, `prompt_type`, `scales`, and five values per metric in `hpsv3_mean`, `qrealign_quality_mean`, `qrealign_aesthetic_mean`, and `dinov3_effect_to_scale0_mean`. The curve builders average scores over the three training seeds or the five held-out seeds.

The Python sources retain separate train and held-out generator variants and the historical SeedStudy scoring variants. `resplit-train` and `finalize-train-recovery` reproduce the Train1000 shard recovery workflow. Run stages directly or schedule them with your own Slurm and container settings.
