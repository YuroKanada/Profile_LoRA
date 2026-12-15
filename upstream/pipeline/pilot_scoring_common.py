#!/usr/bin/env python3
"""Shared, dependency-light helpers for the pilot image scoring scripts."""

from __future__ import annotations

import hashlib
import json
import os
from collections import OrderedDict
from pathlib import Path
from typing import Any, Iterable


EXPECTED_SCALES = (0.0, 0.5, 0.8, 1.1, 1.4)


def read_jsonl(path: str | Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with Path(path).open("r", encoding="utf-8") as handle:
        for line_no, line in enumerate(handle, 1):
            if not line.strip():
                continue
            try:
                rows.append(json.loads(line))
            except json.JSONDecodeError as exc:
                raise ValueError(f"invalid JSON at {path}:{line_no}: {exc}") from exc
    return rows


def load_completed(path: str | Path, key: str) -> set[str]:
    output = Path(path)
    if not output.exists():
        return set()
    values: set[str] = set()
    for row in read_jsonl(output):
        value = row.get(key)
        if value is not None:
            values.add(str(value))
    return values


def append_jsonl(path: str | Path, rows: Iterable[dict[str, Any]]) -> None:
    output = Path(path)
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("a", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n")
        handle.flush()
        os.fsync(handle.fileno())


def group_rows(rows: Iterable[dict[str, Any]]) -> list[list[dict[str, Any]]]:
    groups: OrderedDict[str, list[dict[str, Any]]] = OrderedDict()
    for row in rows:
        groups.setdefault(str(row["group_id"]), []).append(row)
    result = []
    for group_id, members in groups.items():
        members.sort(key=lambda item: float(item["scale"]))
        scales = tuple(round(float(item["scale"]), 6) for item in members)
        expected = tuple(members[0].get("evaluation_scales", EXPECTED_SCALES))
        if any(tuple(row.get("evaluation_scales", EXPECTED_SCALES)) != expected for row in members):
            raise ValueError(f"inconsistent expected scales in {group_id}")
        if len(set(scales)) != len(scales) or scales != expected or 0.0 not in scales:
            raise ValueError(f"group {group_id} has scales {scales}, expected {expected}")
        result.append(members)
    return result


def image_path(row: dict[str, Any], image_root: str | Path) -> Path:
    path = Path(image_root) / str(row["image_relpath"])
    if not path.is_file():
        raise FileNotFoundError(path)
    return path


def stable_hex(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def sha256_file(path: str | Path, chunk_size: int = 8 * 1024 * 1024) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        while chunk := handle.read(chunk_size):
            digest.update(chunk)
    return digest.hexdigest()
