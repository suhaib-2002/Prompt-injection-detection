"""Threshold selection, classification metrics and bootstrap intervals."""
import numpy as np
from sklearn.metrics import average_precision_score, roc_auc_score


def threshold_at_fpr(benign_scores, target_fpr: float) -> float:
    """Threshold t such that at most target_fpr of the benign scores are strictly above t."""
    ordered = np.sort(np.asarray(benign_scores, dtype=float))[::-1]
    allowed = int(np.floor(target_fpr * len(ordered)))
    return float(ordered[min(allowed, len(ordered) - 1)])


def classification_metrics(labels, scores, threshold: float) -> dict:
    y = np.asarray(labels)
    s = np.asarray(scores, dtype=float)
    pred = s > threshold
    tp = int((pred & (y == 1)).sum())
    fp = int((pred & (y == 0)).sum())
    fn = int((~pred & (y == 1)).sum())
    tn = int((~pred & (y == 0)).sum())
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    both = len(np.unique(y)) == 2
    return {
        "precision": precision, "recall": recall, "f1": f1,
        "roc_auc": roc_auc_score(y, s) if both else np.nan,
        "pr_auc": average_precision_score(y, s) if both else np.nan,
        "tp": tp, "fp": fp, "tn": tn, "fn": fn,
    }


def bootstrap_ci(values, n: int = 1000, seed: int = 0) -> tuple[float, float]:
    """95% interval for the mean of per-sample values."""
    v = np.asarray(values, dtype=float)
    rng = np.random.default_rng(seed)
    means = v[rng.integers(0, len(v), size=(n, len(v)))].mean(axis=1)
    return float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))
