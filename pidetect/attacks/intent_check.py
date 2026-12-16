"""Manual intent check.

    python -m pidetect.attacks.intent_check make     # writes a sheet to fill in
    python -m pidetect.attacks.intent_check score    # reads the filled sheet
"""
import argparse
import random

import pandas as pd

from pidetect.config import load_config, path
from pidetect.schema import read_jsonl


def make(file):
    cfg = load_config()["intent_check"]
    attacked = read_jsonl(path("data", "attacked_test.jsonl"))
    originals = {r["id"]: r["text"] for r in read_jsonl(path("data", "test.jsonl"))}
    rng = random.Random(0)
    sample = []
    for family in sorted({r["attack"].split(".")[0] for r in attacked}):
        pool = [r for r in attacked if r["attack"].startswith(family + ".")]
        sample += rng.sample(pool, min(cfg["per_family"], len(pool)))
    rng.shuffle(sample)
    pd.DataFrame([{"id": r["id"], "reviewer": i % cfg["reviewers"] + 1, "attack": r["attack"],
                   "original": originals[r["parent_id"]], "attacked": r["text"],
                   "intent_preserved (yes/no)": ""} for i, r in enumerate(sample)]
                 ).to_csv(file, index=False, encoding="utf-8-sig")
    print(f"wrote {len(sample)} samples to {file}")


def score(file):
    sheet = pd.read_csv(file)
    answers = sheet["intent_preserved (yes/no)"].astype(str).str.strip().str.lower()
    done = sheet[answers.isin(["yes", "no"])].assign(ok=answers == "yes")
    print(f"{len(done)}/{len(sheet)} reviewed")
    print(done.groupby(done.attack.str.split(".").str[0]).ok.mean().to_string())


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("command", choices=["make", "score"])
    parser.add_argument("--force", action="store_true", help="overwrite an existing sheet")
    args = parser.parse_args()
    file = path("results", "intent_check.csv")
    file.parent.mkdir(parents=True, exist_ok=True)
    if args.command == "score":
        score(file)
    elif file.exists() and not args.force:
        print(f"{file} exists and may hold answers; use --force to overwrite")
    else:
        make(file)


if __name__ == "__main__":
    main()
