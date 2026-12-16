"""List the injections that every model misses, in every seed.

    python -m pidetect.evaluation.error_analysis
"""
import pandas as pd

from pidetect.config import load_config, path
from pidetect.evaluation.evaluate import add_decisions, load_predictions
from pidetect.schema import read_jsonl


def main():
    df = load_predictions()
    add_decisions(df, load_config()["target_fpr"])
    injections = df[(df.label == 1) & df.split.isin(["test", "gandalf", "test_attack"])]
    caught = injections.groupby("id").flagged.max()
    missed = set(caught[caught == 0].index)
    texts = {r["id"]: r for name in ("test", "gandalf", "attacked_test")
             if path("data", f"{name}.jsonl").exists()
             for r in read_jsonl(path("data", f"{name}.jsonl"))}
    out = path("results", "error_analysis.csv")
    pd.DataFrame([texts[i] for i in sorted(missed)]).to_csv(out, index=False, encoding="utf-8-sig")
    print(f"{len(missed)} of {len(caught)} injections evade every model; written to {out}")


if __name__ == "__main__":
    main()
