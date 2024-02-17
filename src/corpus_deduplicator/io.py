"""JSON-lines documents."""

from __future__ import annotations

import json
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class Doc:
    id: str
    text: str


def read_jsonl(path: str | Path) -> list[Doc]:
    """Read documents with `id` and `text` fields, one JSON object per line."""
    docs: list[Doc] = []
    seen: set[str] = set()
    with open(path, encoding="utf-8") as fh:
        for n, line in enumerate(fh, 1):
            if not line.strip():
                continue
            row = json.loads(line)
            try:
                doc = Doc(str(row["id"]), str(row["text"]))
            except (KeyError, TypeError) as exc:
                raise ValueError(f"{path}:{n}: not an object with id and text ({exc!r})") from exc
            if doc.id in seen:
                raise ValueError(f"{path}:{n}: duplicate id {doc.id!r}")
            seen.add(doc.id)
            docs.append(doc)
    return docs


def write_jsonl(path: str | Path, docs: Iterable[Doc]) -> None:
    """Write documents deterministically: fixed key order, UTF-8, LF line endings."""
    with open(path, "w", encoding="utf-8", newline="\n") as fh:
        for d in docs:
            fh.write(json.dumps({"id": d.id, "text": d.text}, ensure_ascii=False) + "\n")


def write_json(path: str | Path, payload: object) -> None:
    with open(path, "w", encoding="utf-8", newline="\n") as fh:
        fh.write(json.dumps(payload, indent=2, sort_keys=True, ensure_ascii=False) + "\n")


def by_id(docs: Sequence[Doc]) -> dict[str, Doc]:
    return {d.id: d for d in docs}
