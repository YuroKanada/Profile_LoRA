#!/usr/bin/env python3
"""Freeze the approved 5-LoRA seed experiment, reuse verified images, merge shards."""
from __future__ import annotations
import argparse
import json
import shutil
from pathlib import Path
from pilot_scoring_common import read_jsonl, sha256_file
from prepare_txt2img_pilot50 import scale_label, write_jsonl

IDS = ('130083', '323478', '59925', '114673', '71581')
SEEDS = (42, 123, 456)
SCALES = tuple(i / 5 for i in range(9))
PROMPTS = ('minimal', 'core', 'context_1', 'context_2')
BASE_SHA = '879db523c30d3b9017143d56705015e15a2cb5628762c11d086fed9538abd7fd'

def main():
    p = argparse.ArgumentParser()
    p.add_argument('--root', type=Path, required=True)
    p.add_argument('--output', type=Path)
    p.add_argument('--finalize', action='store_true')
    args = p.parse_args()
    root = args.root.resolve()
    out = args.output or root/'data/txt2img_seedcheck5_dreamshaper8'
    if args.finalize:
        plan = read_jsonl(out/'generation_plan.jsonl')
        expected = {r['generation_id']: r for r in plan}
        latest = {}
        for shard in range(2):
            for r in read_jsonl(out/f'shards/results_{shard}.jsonl'):
                latest[r['generation_id']] = r
        if set(latest) != set(expected):
            raise ValueError('generation result IDs differ from frozen plan')
        for gid, r in latest.items():
            if r.get('generation_status') != 'success':
                raise ValueError(f'generation failed: {gid}')
            for key in ('prompt', 'model_id', 'seed', 'scale', 'image_relpath', 'lora_sha256'):
                if r[key] != expected[gid][key]:
                    raise ValueError(f'plan mismatch {gid}.{key}')
            if sha256_file(out/r['image_relpath']) != r['image_sha256']:
                raise ValueError(f'image hash mismatch: {gid}')
        for seed in SEEDS:
            hashes = {r['latent_sha256'] for r in latest.values() if r['seed'] == seed}
            if len(hashes) != 1:
                raise ValueError(f'initial noise differs within seed {seed}')
        write_jsonl(out/'generation_results.jsonl', [latest[r['generation_id']] for r in plan])
        print(json.dumps({'completed': len(latest), 'failures': 0, 'verified_image_hashes': True}), flush=True)
        return

    source = root/'data/txt2img_pilot50_dreamshaper8'
    source_plan = root/'data/txt2img_pilot50_sd15/generation_plan.jsonl'
    templates = {(str(r['model_id']), r['prompt_type']): r for r in read_jsonl(source_plan) if r['scale'] == 0}
    previous = {r['generation_id']: r for r in read_jsonl(source/'generation_results.jsonl') if r.get('generation_status') == 'success'}
    if sha256_file(root/'checkpoints/dreamshaper_8.safetensors') != BASE_SHA:
        raise ValueError('DreamShaper checkpoint differs')
    for mid in IDS:
        if sha256_file(root/f'data/stylus_sd15_anyrank_train1000_loras/{mid}.safetensors') != templates[mid, 'minimal']['lora_sha256']:
            raise ValueError(f'LoRA hash differs: {mid}')
    plan, shards = [], [[], []]
    group_index = 0
    for i, mid in enumerate(IDS):
        for prompt in PROMPTS:
            for seed in SEEDS:
                for scale in SCALES:
                    r = dict(templates[mid, prompt])
                    r.update(pilot_index=i, seed=seed, scale=scale,
                             relative_scale=scale/float(r['recommended_weight']),
                             generation_id=f'{mid}__{prompt}__seed{seed}__scale{scale_label(scale)}',
                             image_relpath=f'images/{mid}/{prompt}/seed_{seed}/scale_{scale_label(scale)}.png',
                             evaluation_scales=list(SCALES))
                    plan.append(r)
                    shards[group_index % 2].append(r)
                group_index += 1
    if (out/'generation_plan.jsonl').exists() and read_jsonl(out/'generation_plan.jsonl') != plan:
        raise ValueError('existing experiment plan differs; use a new output directory')
    out.mkdir(parents=True, exist_ok=True)
    write_jsonl(out/'generation_plan.jsonl', plan)
    reused = 0
    for shard, rows in enumerate(shards):
        write_jsonl(out/f'shards/plan_{shard}.jsonl', rows)
        result_path = out/f'shards/results_{shard}.jsonl'
        existing = read_jsonl(result_path) if result_path.exists() else []
        recorded = {r['generation_id'] for r in existing}
        for r in rows:
            old = previous.get(r['generation_id'])
            if old is None:
                continue
            config = json.loads((source/f'run_configs/run_{old["run_id"]}.json').read_text())
            if config['base_model_sha256'] != BASE_SHA:
                raise ValueError('source checkpoint hash differs')
            for key in ('prompt', 'seed', 'scale', 'lora_sha256'):
                if old[key] != r[key]:
                    raise ValueError(f'reused record mismatch: {key}')
            path = source/old['image_relpath']
            if sha256_file(path) != old['image_sha256']:
                raise ValueError(f'source image mismatch: {path}')
            dest = out/r['image_relpath']
            dest.parent.mkdir(parents=True, exist_ok=True)
            if dest.exists():
                if sha256_file(dest) != old['image_sha256']:
                    raise ValueError(f'existing image differs: {dest}')
            else:
                shutil.copy2(path, dest)
            if r['generation_id'] not in recorded:
                existing.append({**old, **r, 'image_path': str(dest), 'reused_from': str(path), 'source_run_id': old['run_id']})
            reused += 1
        write_jsonl(result_path, existing)
    metadata_source = root/'data/stylusdocsv2_sd15_anyrank_layer264_valid_metadata_2000.jsonl'
    metadata = {str(r['model_id']):r for r in read_jsonl(metadata_source)}
    write_jsonl(out/'metadata.jsonl', [metadata[mid] for mid in IDS])
    config = {'schema_version':'seedcheck5-v1', 'model_ids':list(IDS), 'seeds':list(SEEDS),
              'scales':list(SCALES), 'prompt_types':list(PROMPTS), 'image_count':len(plan),
              'reused_images':reused, 'new_images':len(plan)-reused,
              'base_model':'DreamShaper 8', 'base_model_sha256':BASE_SHA,
              'source_plan_sha256':sha256_file(source_plan), 'plan_sha256':sha256_file(out/'generation_plan.jsonl'),
              'selection':'Five purposively selected examples from the earlier visual review; not a random population sample.',
              'spread':'sample standard deviation across 3 seeds; not a confidence interval',
              'qwen_note':'Joint blind assessment of 9 scales per prompt/seed, fixed rubric; numeric scores are ordinal.'}
    (out/'experiment.json').write_text(json.dumps(config, ensure_ascii=False, indent=2)+'\n')
    print(json.dumps(config,ensure_ascii=False), flush=True)

if __name__ == '__main__':
    main()
