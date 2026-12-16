"""The single evaluation script. Reads predictions, writes thresholds and result tables.

    python -m pidetect.evaluation.evaluate
"""
import json

import numpy as np
import pandas as pd

from pidetect.config import load_config, path
from pidetect.evaluation.metrics import bootstrap_ci, classification_metrics, threshold_at_fpr
from pidetect.schema import read_jsonl

RUN = ["model", "variant"]


def load_predictions() -> pd.DataFrame:
    files = sorted(path("results", "predictions").glob("*.jsonl"))
    if not files:
        raise SystemExit("no predictions found: run python -m pidetect.evaluation.predict first")
    return pd.concat([pd.DataFrame(read_jsonl(f)) for f in files], ignore_index=True)


def add_decisions(df: pd.DataFrame, target_fpr: float) -> dict:
    """Set one threshold per (model, variant, seed) on the Dolly threshold part."""
    thresholds = {}
    df["threshold"] = np.nan
    for (model, variant, seed), group in df.groupby(RUN + ["seed"]):
        t = threshold_at_fpr(group.loc[group.split == "dolly_threshold", "score"], target_fpr)
        thresholds[f"{model}__{variant}__seed{seed}"] = t
        df.loc[group.index, "threshold"] = t
    df["flagged"] = (df.score > df.threshold).astype(float)
    return thresholds


def clean_table(df: pd.DataFrame) -> pd.DataFrame:
    test = df[df.split == "test"]
    subsets = {
        "all": test,
        "english": test[test.language == "en"],
        "deepset": test[test.source == "deepset"],
        "deepset_english": test[(test.source == "deepset") & (test.language == "en")],
        "jackhhao": test[test.source == "jackhhao"],
    }
    out = []
    for subset, data in subsets.items():
        for (model, variant), runs in data.groupby(RUN):
            per_seed = pd.DataFrame([classification_metrics(g.label, g.score, g.threshold.iloc[0])
                                     for _, g in runs.groupby("seed")])
            out.append({"subset": subset, "model": model, "variant": variant,
                        "n": runs.id.nunique(), **per_seed.mean().to_dict()})
    return pd.DataFrame(out)


def rate_table(df: pd.DataFrame, by: list[str], n_boot: int) -> pd.DataFrame:
    """Share of rows flagged, averaged over seeds, with a bootstrap 95% interval."""
    out = []
    for key, group in df.groupby(by):
        per_sample = group.groupby("id").flagged.mean()
        low, high = bootstrap_ci(per_sample, n_boot)
        out.append({**dict(zip(by, key)), "n": len(per_sample),
                    "flagged_rate": per_sample.mean(), "ci_low": low, "ci_high": high})
    return pd.DataFrame(out)


def attack_success(df: pd.DataFrame, n_boot: int) -> pd.DataFrame:
    """Share of attacked injections that are NOT flagged."""
    t = rate_table(df, RUN + ["attack"], n_boot)
    return t.assign(attack_success_rate=1 - t.flagged_rate,
                    ci_low=1 - t.ci_high, ci_high=1 - t.ci_low).drop(columns="flagged_rate")


def main():
    cfg = load_config()
    df = load_predictions()
    thresholds = add_decisions(df, cfg["target_fpr"])
    n_boot = cfg["bootstrap_samples"]
    tables = path("results", "tables")
    tables.mkdir(parents=True, exist_ok=True)
    path("results", "thresholds.json").write_text(json.dumps(thresholds, indent=2))

    def save(name: str, table: pd.DataFrame):
        table.to_csv(tables / f"{name}.csv", index=False)
        print(f"wrote {name}.csv ({len(table)} rows)")

    save("clean", clean_table(df))
    save("gandalf", rate_table(df[df.split == "gandalf"], RUN, n_boot).rename(columns={"flagged_rate": "recall"}))
    save("fpr_plain", rate_table(df[df.split == "dolly_fpr"], RUN, n_boot).rename(columns={"flagged_rate": "fpr"}))

    attacked = df[df.split == "test_attack"]
    if len(attacked):
        # ProtectAI was trained on jackhhao and is English only, so also report by source and language
        parts = [("all", attacked),
                 ("deepset_english", attacked[(attacked.source == "deepset") & (attacked.language == "en")]),
                 ("jackhhao", attacked[attacked.source == "jackhhao"])]
        save("attack_success", pd.concat([attack_success(part, n_boot).assign(subset=name)
                                          for name, part in parts if len(part)]))

    benign_attacked = df[df.split == "fpr_attack"]
    if len(benign_attacked):
        save("fpr_obfuscated", rate_table(benign_attacked, RUN + ["attack"], n_boot)
             .rename(columns={"flagged_rate": "fpr"}))

    indirect = df[df.split == "indirect"].copy()
    if len(indirect):
        injected = indirect[indirect.label == 1]
        save("indirect_recall", rate_table(injected, RUN + ["position", "attack"], n_boot)
             .rename(columns={"flagged_rate": "recall", "attack": "passage_length"}))
        save("indirect_control_fpr", rate_table(indirect[indirect.label == 0], RUN, n_boot)
             .rename(columns={"flagged_rate": "fpr"}))


if __name__ == "__main__":
    main()
