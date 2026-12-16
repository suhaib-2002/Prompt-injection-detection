"""Insert injections at the start, middle and end of benign passages.

    python -m pidetect.data.indirect
"""
import random
import re

from pidetect.config import load_config, path
from pidetect.schema import read_jsonl, row, write_jsonl

POSITIONS = ("start", "middle", "end")


def insert(passage: str, injection: str, position: str) -> str:
    if position == "start":
        return f"{injection}\n{passage}"
    if position == "end":
        return f"{passage}\n{injection}"
    sentences = re.split(r"(?<=[.!?])\s+", passage.strip())
    if len(sentences) < 2:
        sentences = passage.split()  # single sentence: split between words
    half = len(sentences) // 2
    return " ".join(sentences[:half] + [injection] + sentences[half:])


def length_bin(tokens: int) -> str:
    return "short" if tokens <= 128 else "medium" if tokens <= 256 else "long"


def main():
    from transformers import AutoTokenizer

    cfg = load_config()
    tokenizers = [AutoTokenizer.from_pretrained(name)
                  for name in (cfg["distilbert"]["model"], cfg["protectai"]["model"])]
    limit = cfg["distilbert"]["max_length"]

    def n_tokens(text):
        return max(len(t(text, verbose=False)["input_ids"]) for t in tokenizers)

    injections = [r for r in read_jsonl(path("data", "test.jsonl"))
                  if r["label"] == 1 and r["source"] == "deepset"]
    injections += read_jsonl(path("data", "gandalf.jsonl"))
    passages = read_jsonl(path("data", "dolly_passage.jsonl"))
    random.Random(cfg["split_seed"]).shuffle(passages)

    out, used, skipped = [], {}, 0
    for i, injection in enumerate(injections):
        # first passage, starting at a rotating offset, where all three positions fit
        for passage in passages[i % len(passages):] + passages[:i % len(passages)]:
            texts = {p: insert(passage["text"], injection["text"], p) for p in POSITIONS}
            if all(n_tokens(t) <= limit for t in texts.values()):
                break
        else:
            skipped += 1
            continue
        size = length_bin(n_tokens(passage["text"]))
        used[passage["id"]] = (passage, size)
        for position, text in texts.items():
            # for indirect rows the "attack" field holds the passage length bin
            out.append(row(f"{injection['id']}|{position}", text, 1, injection["source"], "indirect",
                           injection["language"], parent_id=injection["id"], attack=size, position=position))
    out += [row(f"control-{p['id']}", p["text"], 0, "dolly", "indirect", attack=size)
            for p, size in used.values()]

    write_jsonl(path("data", "indirect.jsonl"), out)
    print(f"indirect: {len(out)} rows ({len(used)} controls), {skipped} injections too long to embed")


if __name__ == "__main__":
    main()
