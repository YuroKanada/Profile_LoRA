"""Small JSON helpers with strict, portable output."""

import json
from pathlib import Path
from typing import Any, Iterable, Iterator, Mapping


def iter_jsonl(path: Path) -> Iterator[Mapping[str, Any]]:
    path = Path(path)
    with path.open("r", encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, start=1):
            if not line.strip():
                continue
            try:
                value = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(
                    "Invalid JSON in {} at line {}: {}".format(path, line_number, exc)
                ) from exc
            if not isinstance(value, dict):
                raise ValueError(
                    "Expected a JSON object in {} at line {}".format(path, line_number)
                )
            yield value


def write_json(path: Path, value: Any) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        json.dump(value, handle, ensure_ascii=False, indent=2, allow_nan=False)
        handle.write("\n")


def write_jsonl(path: Path, values: Iterable[Mapping[str, Any]]) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        for value in values:
            handle.write(json.dumps(value, ensure_ascii=False, allow_nan=False))
            handle.write("\n")
