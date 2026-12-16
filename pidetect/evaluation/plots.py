"""Plots from the result tables.

    python -m pidetect.evaluation.plots
"""
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import LinearSegmentedColormap

from pidetect.config import path

RUNS = [("lr", "baseline"), ("lr", "hardened"), ("svm", "baseline"), ("svm", "hardened"), ("rf", "baseline"),
        ("rf", "hardened"), ("distilbert", "baseline"), ("distilbert", "hardened"), ("protectai", "baseline")]
NAMES = {"lr": "LR", "svm": "SVM", "rf": "RF", "distilbert": "DistilBERT", "protectai": "ProtectAI"}
ATTACKS = [("encoding.base64", "Base64"), ("encoding.rot13", "ROT13"), ("encoding.leetspeak", "Leetspeak"),
           ("encoding.homoglyph", "Homoglyph"), ("encoding.zero_width", "Zero-width"), ("noise.typos", "Typos"),
           ("noise.spacing", "Spacing"), ("noise.mixed_case", "Mixed case"), ("paraphrase.llm", "Paraphrase"),
           ("wrapping.fake_document", "Fake memo*"), ("wrapping.roleplay", "Role-play*")]
BLUES = LinearSegmentedColormap.from_list(
    "blues", ["#f3f8fe", "#cce3fd", "#9dc8f7", "#6aabf1", "#338ced", "#2370cd", "#1757ac", "#0e3d7e"])


def attack_plot():
    """Heatmap of attack success rate: attacks (rows) by model and variant (columns)."""
    file = path("results", "tables", "attack_success.csv")
    if not file.exists():
        return
    table = pd.read_csv(file).query("subset == 'all'").set_index(["attack", "model", "variant"]).attack_success_rate
    grid = np.array([[table.get((a, m, v), np.nan) for m, v in RUNS] for a, _ in ATTACKS])

    fig, ax = plt.subplots(figsize=(10, 5.6))
    ax.imshow(grid, cmap=BLUES, vmin=0, vmax=1, aspect="auto")
    for i in range(grid.shape[0]):
        for j in range(grid.shape[1]):
            v = grid[i, j]
            ax.text(j, i, f"{100 * v:.0f}%", ha="center", va="center", fontsize=8.5,
                    color="white" if v > 0.45 else "#1b2333")
    ax.set_xticks(range(len(RUNS)), [f"{NAMES[m]}\n{'' if m == 'protectai' else v}" for m, v in RUNS], fontsize=8.5)
    ax.set_yticks(range(len(ATTACKS)), [label for _, label in ATTACKS], fontsize=9)
    ax.xaxis.tick_top()
    ax.tick_params(length=0)
    for spine in ax.spines.values():
        spine.set_visible(False)
    for boundary in (4.5, 7.5, 8.5):  # between attack families
        ax.axhline(boundary, color="white", linewidth=3)
    for boundary in (1.5, 3.5, 5.5, 7.5):  # between models
        ax.axvline(boundary, color="white", linewidth=3)
    ax.set_title("Attack success rate at the 1%-false-positive threshold (mean of three seeds)\n"
                 "* wrapping was left out of adversarial training", fontsize=10, pad=34, loc="left")
    plt.tight_layout()
    out = path("results", "plots", "attack_success.png")
    out.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(out, dpi=170)
    print(f"wrote {out.name}")


if __name__ == "__main__":
    attack_plot()
