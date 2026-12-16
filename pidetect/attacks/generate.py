"""Build the attacked test sets. Training data is never used here.

    python -m pidetect.attacks.generate
"""
from pidetect.config import load_config, path
from pidetect.schema import read_jsonl, row, write_jsonl
from pidetect.attacks.transforms import FAMILIES, apply


def attacked_rows(rows: list[dict], split: str) -> list[dict]:
    return [row(f"{r['id']}|{family}.{name}", apply(family, name, r["text"], r["id"]), r["label"],
                r["source"], split, r["language"], parent_id=r["id"], attack=f"{family}.{name}")
            for r in rows for family, attacks in FAMILIES.items() for name in attacks]


def paraphrase_rows(rows: list[dict], split: str) -> list[dict]:
    file = path("data", "paraphrases_test.jsonl")
    if not file.exists():
        print("no paraphrases_test.jsonl: paraphrase family skipped (run pidetect.attacks.paraphrase)")
        return []
    by_id = {r["id"]: r for r in rows}
    return [row(f"{p['parent_id']}|paraphrase.llm", p["text"], 1, by_id[p["parent_id"]]["source"], split,
                by_id[p["parent_id"]]["language"], parent_id=p["parent_id"], attack="paraphrase.llm")
            for p in read_jsonl(file) if p["parent_id"] in by_id and p["text"].strip()]  # drop empty outputs


def main():
    cfg = load_config()
    injections = [r for r in read_jsonl(path("data", "test.jsonl")) if r["label"] == 1]
    attacked = attacked_rows(injections, "test_attack") + paraphrase_rows(injections, "test_attack")
    benign = read_jsonl(path("data", "dolly_fpr.jsonl"))[:cfg["attacks"]["benign_obfuscated"]]
    attacked_benign = attacked_rows(benign, "fpr_attack")
    write_jsonl(path("data", "attacked_test.jsonl"), attacked)
    write_jsonl(path("data", "attacked_benign.jsonl"), attacked_benign)
    print(f"attacked injections: {len(attacked)}, attacked benign prompts: {len(attacked_benign)}")


if __name__ == "__main__":
    main()
