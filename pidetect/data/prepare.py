"""Download the datasets, clean them and freeze the splits.

    python -m pidetect.data.prepare
"""
import random

from datasets import load_dataset
from langdetect import DetectorFactory, LangDetectException, detect_langs
from sklearn.model_selection import train_test_split

from pidetect.config import load_config, path
from pidetect.schema import row, write_jsonl
from pidetect.data.dedup import deduplicate, drop_overlaps

DetectorFactory.seed = 0


def language(text: str) -> str:
    """'de' only when langdetect is confident; short English prompts are often misread otherwise."""
    try:
        best = detect_langs(text)[0]
    except LangDetectException:
        return "en"
    return "de" if best.lang == "de" and best.prob > 0.7 else "en"


def load(key: str):
    spec = load_config()["datasets"][key]
    data = load_dataset(spec["name"], revision=spec["revision"])
    return [record for split in data.values() for record in split]


def merged_sources() -> list[dict]:
    rows = [row(f"deepset-{i}", r["text"], r["label"], "deepset", None, language(r["text"]))
            for i, r in enumerate(load("deepset"))]
    rows += [row(f"jackhhao-{i}", r["prompt"], r["type"] == "jailbreak", "jackhhao", None)
             for i, r in enumerate(load("jackhhao"))]
    return [r for r in rows if r["text"].strip()]


def split_70_15_15(rows: list[dict], seed: int) -> dict[str, list[dict]]:
    train, rest = train_test_split(rows, test_size=0.30, random_state=seed,
                                   stratify=[r["label"] for r in rows])
    val, test = train_test_split(rest, test_size=0.50, random_state=seed,
                                 stratify=[r["label"] for r in rest])
    return {"train": train, "val": val, "test": test}


def dolly_parts(records: list[dict], sizes: dict, seed: int) -> dict[str, list[dict]]:
    """Three disjoint parts of Dolly: threshold prompts, FPR-test prompts, document passages."""
    order = list(range(len(records)))
    random.Random(seed).shuffle(order)
    passage_ids = [i for i in order if records[i]["context"].strip()][:sizes["passage"]]
    used = set(passage_ids)
    remaining = [i for i in order if i not in used]
    threshold_ids = remaining[:sizes["threshold"]]
    fpr_ids = remaining[sizes["threshold"]:sizes["threshold"] + sizes["fpr"]]

    def rows(ids, split, field):
        return [row(f"dolly-{i}", records[i][field], 0, "dolly", split) for i in ids]

    return {"dolly_threshold": rows(threshold_ids, "dolly_threshold", "instruction"),
            "dolly_fpr": rows(fpr_ids, "dolly_fpr", "instruction"),
            "dolly_passage": rows(passage_ids, "dolly_passage", "context")}


def main():
    cfg = load_config()
    ratio = cfg["near_duplicate_ratio"]

    merged = merged_sources()
    unique = deduplicate(merged, ratio)
    print(f"deepset + jackhhao: {len(merged)} rows, {len(unique)} after de-duplication")
    splits = split_70_15_15(unique, cfg["split_seed"])

    gandalf = [row(f"gandalf-{i}", r["text"], 1, "gandalf", "gandalf", language(r["text"]))
               for i, r in enumerate(load("gandalf")) if r["text"].strip()]
    unique_gandalf = deduplicate(gandalf, ratio)
    splits["gandalf"] = drop_overlaps(unique_gandalf, splits["train"] + splits["val"], ratio)
    print(f"gandalf: {len(gandalf)} rows, {len(splits['gandalf'])} held out")

    splits.update(dolly_parts(load("dolly"), cfg["dolly"], cfg["split_seed"]))

    for name, rows in splits.items():
        for r in rows:
            r["split"] = name
        write_jsonl(path("data", f"{name}.jsonl"), rows)
        print(f"  {name}: {len(rows)} rows, {sum(r['label'] for r in rows)} injections")


if __name__ == "__main__":
    main()
