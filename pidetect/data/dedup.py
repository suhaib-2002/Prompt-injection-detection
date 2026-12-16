"""Exact and near-duplicate removal."""
import re

import numpy as np
from rapidfuzz import fuzz, process


def canonical(text: str) -> str:
    return re.sub(r"\s+", " ", text.lower()).strip()


def cluster_duplicates(texts: list[str], ratio: float) -> list[int]:
    """Cluster id per text; texts whose similarity is >= ratio share a cluster."""
    keys = [canonical(t) for t in texts]
    parent = list(range(len(keys)))

    def find(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    similarity = process.cdist(keys, keys, scorer=fuzz.ratio, score_cutoff=ratio, workers=-1)
    for i, j in zip(*np.nonzero(similarity)):
        if i < j:
            parent[find(int(j))] = find(int(i))
    return [find(i) for i in range(len(keys))]


def deduplicate(rows: list[dict], ratio: float) -> list[dict]:
    """Keep one row per cluster. Clusters with conflicting labels are dropped."""
    clusters: dict[int, list[dict]] = {}
    for r, c in zip(rows, cluster_duplicates([r["text"] for r in rows], ratio)):
        clusters.setdefault(c, []).append(r)
    return [group[0] for group in clusters.values() if len({r["label"] for r in group}) == 1]


def drop_overlaps(rows: list[dict], reference: list[dict], ratio: float) -> list[dict]:
    """Remove rows that are near-duplicates of any reference row."""
    ref = [canonical(r["text"]) for r in reference]
    similarity = process.cdist([canonical(r["text"]) for r in rows], ref,
                               scorer=fuzz.ratio, score_cutoff=ratio, workers=-1)
    return [r for r, s in zip(rows, similarity) if not s.any()]
