"""The shared data format: one JSON object per line."""
import json
from pathlib import Path

FIELDS = ("id", "text", "label", "source", "split", "language", "parent_id", "attack", "position")


def row(id, text, label, source, split, language="en", parent_id=None, attack=None, position=None) -> dict:
    return dict(zip(FIELDS, (id, text, int(label), source, split, language, parent_id, attack, position)))


def write_jsonl(file: Path, rows: list[dict]) -> None:
    file.parent.mkdir(parents=True, exist_ok=True)
    with open(file, "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")


def read_jsonl(file: Path) -> list[dict]:
    with open(file, encoding="utf-8") as f:
        # split on "\n" only: text may contain other Unicode line separators
        return [json.loads(line) for line in f.read().split("\n") if line]
