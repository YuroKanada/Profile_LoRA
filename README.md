# Profile_LoRA

This repository contains the research implementation for *Profile LoRA Collections Before Generating Images: Predicting Effects of LoRA Scaling from Model Weights and Prompts* (BigComp 2027). The model predicts how a Stable Diffusion 1.5 LoRA responds to changes in adapter scale for a particular prompt. It estimates curves for HPSv3, Q-ReAlign Quality, Q-ReAlign Aesthetic, and DINOv3 cosine distance from the scale-zero image. The predictor uses LoRA weights and prompt text at inference time.

The Weight-first Residual model first learns a prompt-averaged curve from the LoRA weights. It then jointly optimizes that Base Branch and a prompt-conditioned residual branch. The final curve is their sum.

## Repository layout

| Path | Contents |
| --- | --- |
| `src/bigcomp/` | Predictor, comparison methods, feature readers, training and evaluation CLIs |
| `configs/test500.json` | Fixed Train1000/Test500 commands, seeds, baselines, ablations and statistical settings |
| `configs/category_order264.json`, `configs/pca512_to_128.json` | Layer order, PCA fit parameters and per-layer chunk boundaries |
| `configs/paths.example.json` | External dataset paths and local workspace paths |
| `scripts/reproduce_test500.py` | Runs the fixed experiment in stages |
| `requirements/` | Predictor dependency versions and recorded PCA environment |
| [`upstream/`](upstream/README.md) | LoRA acquisition, prompt and image generation, metric scoring, teacher curves, and PCA fit and projection |
| `upstream/ids/` | Recorded model ID lists for the training and held-out collections |
| `tests/` | Unit and smoke tests using small local fixtures |

Run the commands below from the repository root. Keep datasets and outputs under the local `data/` and `work/` directories, or point the path configuration at external directories.

## Environment

The paper's predictor runs used Python 3.11.15, PyTorch 2.6.0 with CUDA 12.4, and an RTX 3090. Create a Python 3.11 virtual environment. Use the CUDA wheel index for the paper configuration.

```bash
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install 'torch==2.6.0' --index-url https://download.pytorch.org/whl/cu124
python -m pip install -r requirements/predictor.txt
python -m pip install -e .
```

For CPU tests and inference, install PyTorch from the CPU wheel index (`https://download.pytorch.org/whl/cpu`). The tests use synthetic fixtures and run without a GPU or CLIP download.

```bash
python -m unittest discover -s tests
```

Weights & Biases is off by default. Install `.[tracking]` and opt in explicitly if you use it. Use the stage-specific environments in the [dataset-build guide](upstream/README.md) for image generation and metric scoring.

## Dataset

The predictor reads teacher curves, prompts, a frozen 800/200 validation split, LoRA metadata, and raw adapters for the GLNet baselines. The recorded Train1000 and Test500 IDs are included. The Shoji Laboratory dataset release URL is pending. With the required runtime inputs, the [dataset-build pipeline](upstream/README.md) regenerates the curves and PCA features. The final fit uses all 1,000 training LoRAs and evaluates on the 500 held-out LoRAs. The loader joins curves and prompts by model ID and prompt type.

```bash
cp configs/paths.example.json configs/paths.local.json
```

Edit the copied file to point at your inputs. Dataset paths are relative to `dataset_root`. PCA paths are relative to `work_root`. Both roots are relative to the path configuration file. Absolute paths are also accepted. GLNet expects raw adapters named `<model_id>.safetensors` in the specified split directories.

## LoRA weights and PCA

Use the included 264-layer order. For each adapter layer, reconstruct the update as `(alpha / rank) * (B @ A)`, flatten it, and split it at the recorded chunk boundaries. The original preprocessing fit randomized PCA on Train1000 only, allocating 512 components across each layer's chunks. Test500 and new LoRAs must use the same centered training basis and layer order. A 128-dimensional token keeps the leading `128 / number_of_chunks` coordinates from **each** chunk, in chunk order.

The [dataset-build guide](upstream/README.md#fit-and-project-pca) shows how to fit PCA512 on Train1000 and project the held-out sets into that basis. Use the resulting Train1000 and combined Test500 PCA512 score directories in `configs/paths.local.json`. The predictor's reducer derives PCA128 for both splits:

```bash
python scripts/reproduce_test500.py --paths configs/paths.local.json --step pca128
```

The PCA512 scores are also used by the direct-fusion and residual Transformer baselines. Keep the PCA basis locally if you want to project new LoRAs later.

## Train the proposed model

Starting from the local PCA128 scores, first extract frozen DreamShaper 8 CLIP features, then run the primary experiment. Use `--dry-run` to print the exact commands. Omit `--seed` to reproduce the three training seeds 42, 123 and 456.

```bash
python scripts/reproduce_test500.py --paths configs/paths.local.json --step clip
python scripts/reproduce_test500.py --paths configs/paths.local.json --step primary --seed 42
```

The primary stage trains the Base Branch for 13 epochs on four-prompt mean curves, then initializes a new residual decoder and trains both branches for 7 epochs. The Joint losses for the final curve, the base curve, and the prompt residual have weights `1 / 1 / 1`. Decoder LR is `3e-4`, Base Branch LR is `3e-6`, and the effective batch size is 32. The same stage fits the GLNet-conditioned baseline for 19 epochs.

The training commands fit the cell-wise target mean and population standard deviation from training curves. For the fixed Test500 runs this uses 4,000 curves. The training output contains the standardizer used by the checkpoint. To regenerate it independently:

```bash
bigcomp-fit-standardizer --train-curves data/train/teacher_curve_vectors.jsonl \
  --prompts data/prompts.jsonl --output work/target_standardizer.json
```

For validation-specific statistics, pass the frozen validation split with `--split`.
The archived validation setup projects both sides of the 800/200 split through the PCA basis fitted on all Train1000 LoRAs. The held-out Test500 remains outside the PCA fit.

## Inference

Use a locally trained `weight_first_111` checkpoint directory and the associated training PCA128 coordinates. Follow the [new-adapter projection commands](upstream/README.md#project-a-new-adapter) to obtain scores for an unseen LoRA. The inference command reads the training standardizer from the checkpoint directory by default. It produces a 5×4 curve in the original score units for each `--prompt` argument.

```bash
bigcomp-predict \
  --checkpoint work/test500/primary/seed42/weight_first_111 \
  --scores work/pca128/test/scores \
  --category-order configs/category_order264.json \
  --model-id YOUR_MODEL_ID --prompt "a paper-cut landscape"
```

Use `--clip-model` to point at a local copy of the pinned DreamShaper 8 snapshot, or omit it to load that revision from Hugging Face. CPU inference uses float32 for the text encoder in auto mode. Use the CUDA configuration to match the paper's numerical settings.

## Comparisons and ablations

The primary comparison is GLNet-conditioned. The baseline stage runs the recorded Seed 42 Test500 configurations for Global Mean, Prompt-only, ICMR Weight-only, Direct-fusion Joint Transformer, Prompt-first Residual, Cross Residual, GLNet Weight-only, and LWLE-conditioned. The ablation stage uses the corresponding seed's trained Base Branch from the primary stage.

```bash
python scripts/reproduce_test500.py --paths configs/paths.local.json --step baselines
python scripts/reproduce_test500.py --paths configs/paths.local.json --step ablations
```

The six ablations disable prompt cross-attention, disable weight cross-attention, freeze the Base Branch, omit base loss, omit residual loss, or use final loss alone. They use the same 7-epoch schedule as the full model. The experiment driver writes generated runs under the configured work root. Use a fresh work root to replay all steps while preserving earlier outputs.

## Evaluation and statistics

Each run writes raw-scale predictions, regression metrics, and its training standardizer. The primary metric is macro cell NRMSE over 19 cells, omitting the structural zero at scale 0 for DINOv3. Recompute an individual run's report or summarize the primary comparison across all three seeds:

```bash
bigcomp-evaluate \
  --predictions work/test500/primary/seed42/weight_first_111/predictions.jsonl \
  --standardizer work/test500/primary/seed42/weight_first_111/target_standardizer.json \
  --output work/recomputed_metrics.json
python scripts/reproduce_test500.py --paths configs/paths.local.json --step summary
```

The paired comparison clusters by LoRA, preserving its prompts, metric cells, and training seeds. The summary computes LoRA-cluster bootstrap intervals and permutation tests. It reads the release metadata to reproduce the character/style/other stratification.

## Citation

Please cite *Profile LoRA Collections Before Generating Images: Predicting Effects of LoRA Scaling from Model Weights and Prompts*, BigComp 2027. Use the final proceedings record for the author list, DOI and page range when available.
