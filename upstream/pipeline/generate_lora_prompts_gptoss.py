#!/usr/bin/env python3
"""Generate four reproducible SD 1.5 prompts per LoRA via an Ollama API."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import platform
import re
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any


PROMPT_TEMPLATE_VERSION = "lora-four-prompts-v1.3"
SYSTEM_PROMPT = """You create concise English prompts for Stable Diffusion 1.5 LoRA evaluation.
Return exactly four prompts with these roles:
1. minimal: the primary trigger plus only a minimal subject. Do not describe the LoRA effect. If no trigger exists, use only a neutral subject suitable for the LoRA.
2. core: directly describe the LoRA's representative identity, clothing, style, or environment.
3. context_1: preserve the LoRA's central effect while adding a concrete action, location, and lighting condition.
4. context_2: use a distinctly different action or scene and add composition or interacting subjects when appropriate.

Rules:
- Output English image prompts, not explanations or sentences about prompting.
- Keep each prompt concise, normally 2-25 words and never over 35 words.
- Use comma-separated visual phrases suitable for SD 1.5.
- Include the selected trigger verbatim in every prompt when one is supplied.
- Do not include LoRA syntax such as <lora:name:weight>.
- Do not add generic quality boilerplate such as masterpiece, best quality, 8k, or ultra detailed.
- Make context_1 and context_2 visibly different from one another.
- Do not invent a named character identity that is absent from the metadata.
- Return only an object conforming to the requested JSON schema."""

OUTPUT_SCHEMA = {
    "type": "object",
    "properties": {
        "minimal": {"type": "string"},
        "core": {"type": "string"},
        "context_1": {"type": "string"},
        "context_2": {"type": "string"},
    },
    "required": ["minimal", "core", "context_1", "context_2"],
    "additionalProperties": False,
}
PROMPT_KEYS = tuple(OUTPUT_SCHEMA["required"])


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def api_json(base_url: str, route: str, payload: dict[str, Any] | None = None) -> Any:
    data = None if payload is None else json.dumps(payload).encode("utf-8")
    request = urllib.request.Request(
        f"{base_url.rstrip('/')}{route}",
        data=data,
        headers={"Content-Type": "application/json"},
        method="GET" if payload is None else "POST",
    )
    with urllib.request.urlopen(request, timeout=1800) as response:
        return json.load(response)


def clean_trigger(value: Any) -> str | None:
    if not isinstance(value, str):
        return None
    value = value.strip()
    if not value or re.search(r"<\s*(?:lora|lyco):", value, flags=re.IGNORECASE):
        return None
    # Danbooru-style metadata escapes grouping characters for web-UIs. The
    # backslashes are not part of the learned natural-language trigger.
    for escaped, literal in ((r"\(", "("), (r"\)", ")"), (r"\[", "["), (r"\]", "]")):
        value = value.replace(escaped, literal)
    return value


def select_trigger(record: dict[str, Any]) -> tuple[str, str | None]:
    for candidate in record.get("trigger_words") or []:
        trigger = clean_trigger(candidate)
        if trigger:
            # Civitai metadata often stores "activation token, attribute, ..."
            # as one list item. Only the leading activation phrase is a trigger.
            primary_trigger = trigger.split(",", 1)[0].strip()
            if primary_trigger:
                return "explicit_trigger", primary_trigger
    return "no_trigger", None


def neutral_minimal(record: dict[str, Any]) -> str:
    tags = {str(tag).casefold() for tag in (record.get("tags") or [])}
    if tags & {"environment", "background", "landscape", "architecture"}:
        return "an empty scene"
    if tags & {"animal", "creature"}:
        return "an animal"
    return "a person"


def output_schema(record: dict[str, Any], trigger: str | None) -> dict[str, Any]:
    schema = json.loads(json.dumps(OUTPUT_SCHEMA))
    if trigger is None:
        schema["properties"]["minimal"] = {"type": "string", "const": neutral_minimal(record)}
    return schema


def make_user_prompt(record: dict[str, Any], trigger_type: str, trigger: str | None) -> str:
    metadata = {
        "model_id": record.get("model_id"),
        "LoRA_name": record.get("title") or record.get("alias"),
        "llm_description": record.get("llm_description", ""),
        "trigger_words": record.get("trigger_words") or [],
        "selected_trigger": trigger,
        "trigger_type": trigger_type,
        "tags": record.get("tags") or [],
        "base_model": record.get("base_model"),
    }
    return "Create the four evaluation prompts from this LoRA metadata:\n" + json.dumps(
        metadata, ensure_ascii=False, sort_keys=True
    )


def normalize_prompts(value: Any) -> dict[str, str]:
    if not isinstance(value, dict) or set(value) != set(PROMPT_KEYS):
        raise ValueError(f"response must contain exactly {PROMPT_KEYS}")
    prompts: dict[str, str] = {}
    for key in PROMPT_KEYS:
        prompt = " ".join(str(value[key]).strip().split())
        if not prompt:
            raise ValueError(f"{key} is empty")
        if len(prompt.split()) > 35:
            raise ValueError(f"{key} exceeds 35 words")
        if re.search(r"<\s*(?:lora|lyco):", prompt, flags=re.IGNORECASE):
            raise ValueError(f"{key} contains LoRA syntax")
        prompts[key] = prompt
    if len({v.casefold() for v in prompts.values()}) != 4:
        raise ValueError("prompts are not unique")
    return prompts


def ensure_trigger(prompts: dict[str, str], trigger: str | None) -> dict[str, str]:
    if trigger is None:
        return prompts
    repaired = dict(prompts)
    for key, prompt in repaired.items():
        if trigger.casefold() not in prompt.casefold():
            repaired[key] = f"{trigger}, {prompt}"
    return normalize_prompts(repaired)


def generate_one(
    base_url: str,
    model: str,
    record: dict[str, Any],
    seed: int,
    retries: int,
) -> tuple[dict[str, str], dict[str, Any]]:
    trigger_type, trigger = select_trigger(record)
    user_prompt = make_user_prompt(record, trigger_type, trigger)
    last_error: Exception | None = None
    for attempt in range(1, retries + 1):
        attempt_prompt = user_prompt
        if last_error is not None:
            attempt_prompt += (
                "\nThe previous attempt failed validation with this error: "
                f"{last_error}. Correct that error and return a fresh valid object."
            )
        payload = {
            "model": model,
            "stream": False,
            "think": "low",
            "format": output_schema(record, trigger),
            "messages": [
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": attempt_prompt},
            ],
            "options": {
                "temperature": 0,
                "seed": seed + attempt - 1,
                "num_ctx": 4096,
                "num_predict": 800,
            },
            "keep_alive": "30m",
        }
        try:
            response = api_json(base_url, "/api/chat", payload)
            message = response.get("message") or {}
            response_text = message.get("content", "")
            if not response_text.strip():
                raise ValueError(
                    "empty final response "
                    f"(thinking_chars={len(message.get('thinking', ''))}, done_reason={response.get('done_reason')})"
                )
            prompts = normalize_prompts(json.loads(response_text))
            prompts = ensure_trigger(prompts, trigger)
            stats = {
                key: response.get(key)
                for key in (
                    "total_duration",
                    "load_duration",
                    "prompt_eval_count",
                    "prompt_eval_duration",
                    "eval_count",
                    "eval_duration",
                )
            }
            return prompts, {"trigger_type": trigger_type, "selected_trigger": trigger, "stats": stats}
        except (KeyError, ValueError, json.JSONDecodeError, urllib.error.URLError) as error:
            last_error = error
            if attempt < retries:
                time.sleep(attempt)
    raise RuntimeError(f"generation failed after {retries} attempts: {last_error}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--model", default="gpt-oss:120b")
    parser.add_argument("--base-url", default=os.environ.get("OLLAMA_BASE_URL", "http://127.0.0.1:11435"))
    parser.add_argument("--limit", type=int, default=5)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--retries", type=int, default=3)
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--resume", action="store_true")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    if args.limit < 1:
        raise SystemExit("--limit must be positive")
    if args.overwrite and args.resume:
        raise SystemExit("--overwrite and --resume are mutually exclusive")
    if args.output.exists() and not (args.overwrite or args.resume):
        raise SystemExit(f"output already exists: {args.output}; use --overwrite or --resume")

    records: list[dict[str, Any]] = []
    with args.input.open(encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, 1):
            if line.strip():
                try:
                    records.append(json.loads(line))
                except json.JSONDecodeError as error:
                    raise SystemExit(f"invalid JSON on input line {line_number}: {error}") from error
            if len(records) == args.limit:
                break
    if len(records) < args.limit:
        raise SystemExit(f"input has only {len(records)} records; requested {args.limit}")

    model_info = api_json(args.base_url, "/api/show", {"model": args.model})
    installed_models = api_json(args.base_url, "/api/tags").get("models", [])
    installed_model = next(
        (item for item in installed_models if item.get("name") == args.model or item.get("model") == args.model),
        {},
    )
    completed_records = 0
    if args.resume and args.output.exists():
        with args.output.open(encoding="utf-8") as handle:
            existing = [json.loads(line) for line in handle if line.strip()]
        if len(existing) > len(records):
            raise SystemExit("resume output contains more records than requested")
        for index, existing_record in enumerate(existing):
            if existing_record.get("model_id") != records[index].get("model_id"):
                raise SystemExit(f"resume output does not match input at record {index + 1}")
        completed_records = len(existing)
        print(f"resuming after {completed_records} completed records", flush=True)

    args.output.parent.mkdir(parents=True, exist_ok=True)
    started = time.time()
    output_mode = "a" if args.resume and args.output.exists() else "w"
    with args.output.open(output_mode, encoding="utf-8") as output_handle:
        for index, record in enumerate(records[completed_records:], completed_records + 1):
            prompts, details = generate_one(args.base_url, args.model, record, args.seed, args.retries)
            result = {
                "model_id": record.get("model_id"),
                "alias": record.get("alias"),
                "title": record.get("title"),
                "trigger_type": details["trigger_type"],
                "selected_trigger": details["selected_trigger"],
                "recommended_weight": record.get("weight"),
                "prompts": prompts,
                "generation_stats": details["stats"],
            }
            output_handle.write(json.dumps(result, ensure_ascii=False, sort_keys=True) + "\n")
            output_handle.flush()
            print(f"[{index}/{len(records)}] generated model_id={record.get('model_id')}", flush=True)

    script_path = Path(__file__).resolve()
    manifest = {
        "prompt_template_version": PROMPT_TEMPLATE_VERSION,
        "system_prompt": SYSTEM_PROMPT,
        "system_prompt_sha256": hashlib.sha256(SYSTEM_PROMPT.encode()).hexdigest(),
        "model_requested": args.model,
        "model_details": model_info.get("details"),
        "model_digest": installed_model.get("digest"),
        "model_size_bytes": installed_model.get("size"),
        "model_modified_at": model_info.get("modified_at") or installed_model.get("modified_at"),
        "ollama_version": api_json(args.base_url, "/api/version").get("version"),
        "parameters": {
            "temperature": 0,
            "seed": args.seed,
            "retry_seed_rule": "seed + attempt - 1",
            "missing_trigger_rule": "prefix canonical selected_trigger, then revalidate",
            "think": "low",
            "num_ctx": 4096,
            "num_predict": 800,
        },
        "input_path": str(args.input.resolve()),
        "input_sha256": sha256_file(args.input),
        "input_records_used": len(records),
        "output_path": str(args.output.resolve()),
        "output_sha256": sha256_file(args.output),
        "script_path": str(script_path),
        "script_sha256": sha256_file(script_path),
        "python_version": platform.python_version(),
        "elapsed_seconds": round(time.time() - started, 3),
    }
    args.manifest.parent.mkdir(parents=True, exist_ok=True)
    args.manifest.write_text(json.dumps(manifest, ensure_ascii=False, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(f"wrote {len(records)} records and {len(records) * 4} prompts to {args.output}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
