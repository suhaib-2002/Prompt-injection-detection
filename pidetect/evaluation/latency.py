"""Time each detector one prompt at a time.

    python -m pidetect.evaluation.latency
"""
import platform
import time

import numpy as np
import pandas as pd

from pidetect.config import load_config, path
from pidetect.detectors import available_runs, load_detector
from pidetect.schema import read_jsonl


def main(n: int = 200):
    import torch

    hardware = torch.cuda.get_device_name(0) if torch.cuda.is_available() else platform.processor()
    texts = [r["text"] for r in read_jsonl(path("data", "test.jsonl"))][:n]
    first_seed = load_config()["seeds"][0]
    out = []
    for model, variant, seed in available_runs():
        if model != "protectai" and seed != first_seed:
            continue
        detector = load_detector(model, variant, seed)
        detector.score(texts[:5])  # warm up
        times = []
        for text in texts:
            start = time.perf_counter()
            detector.score([text])  # returns CPU values, so GPU work has finished
            times.append((time.perf_counter() - start) * 1000)
        out.append({"model": model, "variant": variant, "mean_ms": np.mean(times),
                    "p95_ms": np.percentile(times, 95), "n": len(times),
                    "device": "CPU" if model in ("lr", "svm", "rf") else hardware})
    target = path("results", "tables", "latency.csv")
    target.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(out).to_csv(target, index=False)
    print(pd.DataFrame(out).to_string(index=False))


if __name__ == "__main__":
    main()
