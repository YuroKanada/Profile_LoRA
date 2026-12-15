#!/usr/bin/env python3
"""Download a deterministic prefix of validated LoRAs from metadata JSONL."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import struct
import time
from pathlib import Path
from typing import Any
from urllib.parse import parse_qsl, urlencode, urlsplit, urlunsplit

import requests


def redact_url(value: str) -> str:
    parts = urlsplit(value)
    query = [(key, "REDACTED" if key.casefold() in {"token", "authorization"} else val)
             for key, val in parse_qsl(parts.query, keep_blank_values=True)]
    return urlunsplit((parts.scheme, parts.netloc, parts.path, urlencode(query), parts.fragment))


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--metadata", type=Path, required=True)
    parser.add_argument("--ids", type=Path, required=True)
    parser.add_argument("--category-json", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument(
        "--selected-ids",
        type=Path,
        required=True,
        help="Output IDs for the first --limit successfully downloaded LoRAs.",
    )
    parser.add_argument("--limit", type=int, default=1000)
    parser.add_argument("--retries", type=int, default=5)
    parser.add_argument("--sleep", type=float, default=0.1)
    parser.add_argument("--api-key", default=os.environ.get("CIVITAI_API_KEY", ""))
    parser.add_argument(
        "--skip-auth-errors",
        action="store_true",
        help="Record 401/403 candidates and continue instead of aborting the whole run.",
    )
    return parser.parse_args()


def add_token(url: str, token: str) -> str:
    if not token:
        return url
    parts = urlsplit(url)
    query = dict(parse_qsl(parts.query, keep_blank_values=True))
    query.setdefault("token", token)
    return urlunsplit((parts.scheme, parts.netloc, parts.path, urlencode(query), parts.fragment))


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def validate_safetensors(path: Path, expected_categories: list[str]) -> None:
    size = path.stat().st_size
    if size < 16:
        raise ValueError("file is too small to be safetensors")
    with path.open("rb") as handle:
        header_size = struct.unpack("<Q", handle.read(8))[0]
        if header_size <= 2 or header_size > min(size - 8, 100 * 1024 * 1024):
            raise ValueError(f"invalid safetensors header size: {header_size}")
        header = json.loads(handle.read(header_size))
    tensor_entries = {key: value for key, value in header.items() if key != "__metadata__"}
    if not tensor_entries:
        raise ValueError("safetensors header contains no tensors")
    expected = set(expected_categories)
    down_suffix = "lora_down.weight"
    found = {key[: -len(down_suffix)] for key in tensor_entries if key.endswith(down_suffix)}
    missing = sorted(expected - found)
    extra = sorted(found - expected)
    if missing or extra:
        raise ValueError(
            f"LoRA category mismatch: found={len(found)} expected={len(expected)} "
            f"missing={missing[:3]} extra={extra[:3]}"
        )
    for category in expected_categories:
        down_key = category + "lora_down.weight"
        up_key = category + "lora_up.weight"
        if up_key not in tensor_entries:
            raise ValueError(f"missing tensor: {up_key}")
        down_shape = tensor_entries[down_key].get("shape", [])
        up_shape = tensor_entries[up_key].get("shape", [])
        if len(down_shape) not in {2, 4} or len(up_shape) not in {2, 4}:
            raise ValueError(
                f"unsupported LoRA tensor dimensions for {category}: "
                f"down={down_shape} up={up_shape}"
            )
        if not down_shape or len(up_shape) < 2 or down_shape[0] != up_shape[1]:
            raise ValueError(
                f"LoRA rank mismatch for {category}: down={down_shape} up={up_shape}"
            )


def load_records(metadata_path: Path, ids_path: Path) -> list[dict[str, Any]]:
    ids = [line.strip() for line in ids_path.read_text(encoding="utf-8").splitlines() if line.strip()]
    rows = [json.loads(line) for line in metadata_path.read_text(encoding="utf-8").splitlines() if line.strip()]
    if len(ids) != len(rows):
        raise ValueError(f"ID/metadata count mismatch: {len(ids)} != {len(rows)}")
    for index, (model_id, row) in enumerate(zip(ids, rows), 1):
        if model_id != str(row.get("model_id")):
            raise ValueError(f"ID/metadata order mismatch at line {index}")
        if not row.get("download_url"):
            raise ValueError(f"missing download_url at line {index}")
    return rows


def manifest_state(manifest_path: Path) -> tuple[set[str], set[str]]:
    if not manifest_path.exists():
        return set(), set()
    latest_status: dict[str, str] = {}
    with manifest_path.open(encoding="utf-8") as handle:
        for line in handle:
            if not line.strip():
                continue
            row = json.loads(line)
            latest_status[str(row["model_id"])] = str(row.get("status", ""))
    done = {
        model_id for model_id, status in latest_status.items()
        if status in {"success", "verified_existing"}
    }
    rejected = {
        model_id for model_id, status in latest_status.items()
        if status == "invalid_adapter"
    }
    return done, rejected


def append_manifest(path: Path, row: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n")
        handle.flush()


def download_one(session: requests.Session, url: str, part_path: Path, retries: int) -> None:
    for attempt in range(1, retries + 1):
        offset = part_path.stat().st_size if part_path.exists() else 0
        headers = {"User-Agent": "kanada-lora-research/1.0"}
        if offset:
            headers["Range"] = f"bytes={offset}-"
        try:
            with session.get(url, headers=headers, stream=True, timeout=(30, 300)) as response:
                if offset and response.status_code == 206:
                    mode = "ab"
                elif response.status_code == 200:
                    mode = "wb"
                else:
                    response.raise_for_status()
                    mode = "wb"
                with part_path.open(mode) as handle:
                    for chunk in response.iter_content(chunk_size=8 * 1024 * 1024):
                        if chunk:
                            handle.write(chunk)
                return
        except requests.RequestException as error:
            if attempt == retries:
                safe_url = redact_url(getattr(getattr(error, "request", None), "url", url))
                raise RuntimeError(
                    f"download failed status={getattr(getattr(error, 'response', None), 'status_code', None)} "
                    f"url={safe_url}"
                ) from None
            time.sleep(min(5 * attempt, 30))


def main() -> int:
    args = parse_args()
    records = load_records(args.metadata, args.ids)
    expected_categories = json.loads(args.category_json.read_text(encoding="utf-8"))
    if not isinstance(expected_categories, list) or len(expected_categories) != 264:
        raise ValueError("--category-json must contain the ordered list of 264 categories")
    if args.limit < 1 or args.limit > len(records):
        raise SystemExit(f"--limit must be between 1 and {len(records)}")
    args.output_dir.mkdir(parents=True, exist_ok=True)
    done, rejected = manifest_state(args.manifest)
    done = {model_id for model_id in done if (args.output_dir / f"{model_id}.safetensors").is_file()}
    rows_by_id = {str(row["model_id"]): (index, row) for index, row in enumerate(records, 1)}
    for model_id in sorted(done):
        output_path = args.output_dir / f"{model_id}.safetensors"
        try:
            validate_safetensors(output_path, expected_categories)
        except Exception as error:
            index, row = rows_by_id[model_id]
            append_manifest(
                args.manifest,
                {
                    "index": index,
                    "model_id": model_id,
                    "status": "invalid_adapter",
                    "error": str(error),
                    "download_url": row["download_url"],
                },
            )
            done.discard(model_id)
            rejected.add(model_id)
            print(f"preflight invalid_adapter model_id={model_id}: {error}", flush=True)
    session = requests.Session()

    success_count = len(done)
    for index, row in enumerate(records, 1):
        if success_count >= args.limit:
            break
        model_id = str(row["model_id"])
        output_path = args.output_dir / f"{model_id}.safetensors"
        part_path = args.output_dir / f"{model_id}.safetensors.part"
        if model_id in rejected:
            print(f"[{index}/{len(records)}] skip_invalid model_id={model_id}", flush=True)
            continue
        if model_id in done and output_path.exists():
            try:
                validate_safetensors(output_path, expected_categories)
            except Exception as error:
                append_manifest(
                    args.manifest,
                    {
                        "index": index,
                        "model_id": model_id,
                        "status": "invalid_adapter",
                        "error": str(error),
                        "download_url": row["download_url"],
                    },
                )
                done.discard(model_id)
                rejected.add(model_id)
                success_count -= 1
                print(f"[{index}/{len(records)}] invalid_adapter model_id={model_id}: {error}", flush=True)
                continue
            print(
                f"[{index}/{len(records)}] skip_manifest model_id={model_id} "
                f"selected={success_count}/{args.limit}", flush=True
            )
            continue
        if output_path.exists():
            validate_safetensors(output_path, expected_categories)
            append_manifest(
                args.manifest,
                {
                    "index": index,
                    "model_id": model_id,
                    "status": "verified_existing",
                    "bytes": output_path.stat().st_size,
                    "sha256": sha256_file(output_path),
                    "download_url": row["download_url"],
                },
            )
            done.add(model_id)
            success_count += 1
            continue

        print(f"[{index}/{len(records)}] downloading model_id={model_id}", flush=True)
        try:
            download_one(
                session,
                add_token(str(row["download_url"]), args.api_key.strip()),
                part_path,
                args.retries,
            )
        except Exception as error:
            error_text = str(error)
            status = "auth_error" if ("status=401" in error_text or "status=403" in error_text) else "download_error"
            append_manifest(
                args.manifest,
                {
                    "index": index,
                    "model_id": model_id,
                    "status": status,
                    "error": error_text,
                    "download_url": row["download_url"],
                },
            )
            print(f"[{index}/{len(records)}] {status} model_id={model_id}: {error}", flush=True)
            if status == "auth_error" and not args.skip_auth_errors:
                raise RuntimeError(
                    "Civitai authentication is required. Set a valid CIVITAI_API_KEY and rerun; "
                    "completed downloads will be reused."
                ) from None
            continue
        try:
            validate_safetensors(part_path, expected_categories)
        except Exception as error:
            append_manifest(
                args.manifest,
                {
                    "index": index,
                    "model_id": model_id,
                    "status": "invalid_adapter",
                    "error": str(error),
                    "bytes": part_path.stat().st_size if part_path.exists() else 0,
                    "download_url": row["download_url"],
                },
            )
            rejected.add(model_id)
            print(f"[{index}/{len(records)}] invalid_adapter model_id={model_id}: {error}", flush=True)
            continue
        os.replace(part_path, output_path)
        append_manifest(
            args.manifest,
            {
                "index": index,
                "model_id": model_id,
                "status": "success",
                "bytes": output_path.stat().st_size,
                "sha256": sha256_file(output_path),
                "download_url": row["download_url"],
            },
        )
        done.add(model_id)
        success_count += 1
        time.sleep(args.sleep)

    selected = [str(row["model_id"]) for row in records if str(row["model_id"]) in done][: args.limit]
    if len(selected) != args.limit:
        raise RuntimeError(f"only {len(selected)}/{args.limit} LoRAs were downloaded successfully")
    args.selected_ids.parent.mkdir(parents=True, exist_ok=True)
    args.selected_ids.write_text("\n".join(selected) + "\n", encoding="utf-8")
    print(
        f"completed selected={len(selected)} candidates_scanned={index} "
        f"selected_ids={args.selected_ids}", flush=True
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
