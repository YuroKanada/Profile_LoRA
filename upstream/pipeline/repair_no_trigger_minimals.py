#!/usr/bin/env python3
"""Classify no-trigger LoRAs and replace only their minimal prompts."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import platform
import time
import urllib.request
from pathlib import Path
from typing import Any


VERSION = "no-trigger-minimal-taxonomy-v1.1"
CATEGORY_TO_MINIMAL = {
    "anime_character": "an anime character",
    "person_or_realistic_character": "a person",
    "person_focused_style": "a person",
    "general_art_style": "an illustration",
    "landscape": "a landscape",
    "background_or_environment": "a scene",
    "clothing": "a person wearing an outfit",
    "footwear": "a person wearing shoes",
    "object": "an object",
    "font_or_typography": "a title logo",
    "architecture": "a building",
    "vehicle": "a vehicle",
    "animal_or_creature": "an animal",
    "eye_effect": "a close-up of an eye",
    "body_part_effect": "a close-up of a body part",
    "food": "a dish",
    "multi_person_concept": "two people",
    "other_scene_concept": "a scene",
}
CATEGORIES = tuple(CATEGORY_TO_MINIMAL)
SYSTEM_PROMPT = """Classify the primary application target of one Stable Diffusion LoRA.
Choose exactly one category from the supplied enum. Classify what kind of neutral image subject can receive or demonstrate the LoRA, not its visual attributes.

Critical distinction and priority rules:
- Choose a character category ONLY when the title or description explicitly identifies a named or consistent character/person. Merely showing characters does not make an art-style LoRA a character LoRA.
- If the LoRA itself is called a style, artist style, rendering style, medium, or aesthetic, choose person_focused_style or general_art_style even when its examples contain anime characters.
- Choose person_focused_style only when the style/effect primarily needs a human figure or portrait; otherwise choose general_art_style.
- Prefer a specific target such as font, footwear, eye, vehicle, architecture, clothing, object, or environment over a broad style category.
- Examples: "CoolerINKER style" is a style, not an anime character; "Font Argos" is font_or_typography; high heels are footwear; black sclera is eye_effect.

Category guidance:
- anime_character: a named or consistent drawn/anime character
- person_or_realistic_character: a named or consistent realistic human character
- person_focused_style: an artist/style/effect primarily demonstrated on people or portraits
- general_art_style: a general rendering, illustration, medium, or artist style not limited to people
- landscape: scenery, natural landscape, or landscape photography
- background_or_environment: interiors, worlds, backgrounds, locations, or environmental effects
- clothing: garments, uniforms, fashion, accessories worn on the body; footwear excluded
- footwear: shoes, boots, heels, or other footwear
- object: a physical item, prop, weapon, product, logo-like emblem, or asset
- font_or_typography: letters, text, fonts, or typography
- architecture: buildings, rooms defined by architecture, gardens defined by architectural design
- vehicle: cars, aircraft, spacecraft, trains, or other vehicles
- animal_or_creature: animals, monsters, non-humanoid creatures
- eye_effect: iris, pupil, sclera, or eye-specific effects
- body_part_effect: hand, skin, breast, hair-part, or other localized body effects
- food: food, drinks, or dishes
- multi_person_concept: interaction, pose, or composition inherently requiring multiple people
- other_scene_concept: scene-level concept that fits none of the above

Use title, description, tags, and existing core/context prompts as evidence. Return only the JSON object."""
SCHEMA = {
    "type": "object",
    "properties": {"category": {"type": "string", "enum": list(CATEGORIES)}},
    "required": ["category"],
    "additionalProperties": False,
}


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def api_json(base_url: str, route: str, payload: dict[str, Any] | None = None) -> Any:
    data = None if payload is None else json.dumps(payload).encode()
    req = urllib.request.Request(
        f"{base_url.rstrip('/')}{route}", data=data,
        headers={"Content-Type": "application/json"},
        method="GET" if payload is None else "POST",
    )
    with urllib.request.urlopen(req, timeout=1800) as response:
        return json.load(response)


def load_jsonl(path: Path) -> list[dict[str, Any]]:
    with path.open(encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def classify(base_url: str, model: str, metadata: dict[str, Any], result: dict[str, Any], seed: int) -> str:
    evidence = {
        "model_id": metadata.get("model_id"),
        "title": metadata.get("title"),
        "llm_description": metadata.get("llm_description"),
        "tags": metadata.get("tags") or [],
        "core": result["prompts"]["core"],
        "context_1": result["prompts"]["context_1"],
        "context_2": result["prompts"]["context_2"],
    }
    payload = {
        "model": model,
        "stream": False,
        "think": "medium",
        "format": SCHEMA,
        "messages": [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": json.dumps(evidence, ensure_ascii=False, sort_keys=True)},
        ],
        "options": {"temperature": 0, "seed": seed, "num_ctx": 4096, "num_predict": 1000},
        "keep_alive": "30m",
    }
    response = api_json(base_url, "/api/chat", payload)
    message = response.get("message") or {}
    content = message.get("content", "")
    if not content.strip():
        raise ValueError(
            "empty final response "
            f"(thinking_chars={len(message.get('thinking', ''))}, done_reason={response.get('done_reason')})"
        )
    parsed = json.loads(content)
    category = parsed.get("category")
    if category not in CATEGORY_TO_MINIMAL:
        raise ValueError(f"invalid category: {category!r}")
    return category


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser()
    p.add_argument("--metadata", type=Path, required=True)
    p.add_argument("--input", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--classifications", type=Path, required=True)
    p.add_argument("--manifest", type=Path, required=True)
    p.add_argument("--model", default="gpt-oss:120b")
    p.add_argument("--base-url", default=os.environ.get("OLLAMA_BASE_URL", "http://127.0.0.1:11435"))
    p.add_argument("--seed", type=int, default=42)
    return p.parse_args()


def main() -> int:
    args = parse_args()
    metadata = load_jsonl(args.metadata)
    results = load_jsonl(args.input)
    if len(metadata) != len(results):
        raise SystemExit("metadata/result count mismatch")
    for i, (m, r) in enumerate(zip(metadata, results), 1):
        if str(m.get("model_id")) != str(r.get("model_id")):
            raise SystemExit(f"model ID mismatch at row {i}")

    known: dict[str, str] = {}
    if args.classifications.exists():
        for row in load_jsonl(args.classifications):
            known[str(row["model_id"])] = str(row["category"])
    args.classifications.parent.mkdir(parents=True, exist_ok=True)
    no_trigger_total = sum(r.get("trigger_type") == "no_trigger" for r in results)
    completed = 0
    with args.classifications.open("a", encoding="utf-8") as checkpoint:
        for m, r in zip(metadata, results):
            if r.get("trigger_type") != "no_trigger":
                continue
            completed += 1
            model_id = str(r["model_id"])
            if model_id in known:
                print(f"[{completed}/{no_trigger_total}] skip model_id={model_id}", flush=True)
                continue
            last_error: Exception | None = None
            for attempt in range(3):
                try:
                    category = classify(args.base_url, args.model, m, r, args.seed + attempt)
                    break
                except Exception as error:
                    last_error = error
                    time.sleep(attempt + 1)
            else:
                raise RuntimeError(f"classification failed for {model_id}: {last_error}")
            known[model_id] = category
            checkpoint.write(json.dumps({
                "model_id": model_id,
                "category": category,
                "minimal": CATEGORY_TO_MINIMAL[category],
            }, ensure_ascii=False, sort_keys=True) + "\n")
            checkpoint.flush()
            print(f"[{completed}/{no_trigger_total}] {model_id}: {category}", flush=True)

    repaired = []
    for row in results:
        row = json.loads(json.dumps(row))
        if row.get("trigger_type") == "no_trigger":
            category = known[str(row["model_id"])]
            row["prompts"]["minimal"] = CATEGORY_TO_MINIMAL[category]
        repaired.append(row)
    with args.output.open("w", encoding="utf-8") as f:
        for row in repaired:
            f.write(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n")

    tags = api_json(args.base_url, "/api/tags").get("models", [])
    installed = next((x for x in tags if x.get("name") == args.model), {})
    manifest = {
        "version": VERSION,
        "model": args.model,
        "model_digest": installed.get("digest"),
        "ollama_version": api_json(args.base_url, "/api/version").get("version"),
        "parameters": {
            "temperature": 0,
            "seed": args.seed,
            "think": "medium",
            "num_ctx": 4096,
            "num_predict": 1000,
        },
        "category_to_minimal": CATEGORY_TO_MINIMAL,
        "system_prompt": SYSTEM_PROMPT,
        "metadata_sha256": sha256_file(args.metadata),
        "input_sha256": sha256_file(args.input),
        "classifications_sha256": sha256_file(args.classifications),
        "output_sha256": sha256_file(args.output),
        "no_trigger_count": no_trigger_total,
        "python_version": platform.python_version(),
    }
    args.manifest.write_text(json.dumps(manifest, ensure_ascii=False, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(f"wrote {len(repaired)} rows; repaired {no_trigger_total} no-trigger minimals")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
