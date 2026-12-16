"""Score every evaluation set with every trained detector.

    python -m pidetect.evaluation.predict
"""
from pidetect.config import path
from pidetect.detectors import available_runs, load_detector
from pidetect.schema import read_jsonl, write_jsonl

EVAL_FILES = ("test", "gandalf", "dolly_threshold", "dolly_fpr",
              "attacked_test", "attacked_benign", "indirect")


def main():
    rows = []
    for name in EVAL_FILES:
        file = path("data", f"{name}.jsonl")
        if file.exists():
            rows += read_jsonl(file)
        else:
            print(f"skipping {name}: {file.name} not built yet")
    texts = [r["text"] for r in rows]
    meta = [{k: v for k, v in r.items() if k != "text"} for r in rows]

    for model, variant, seed in available_runs():
        print(f"scoring {model} / {variant} / seed {seed} on {len(rows)} rows", flush=True)
        scores = load_detector(model, variant, seed).score(texts)
        write_jsonl(path("results", "predictions", f"{model}__{variant}__seed{seed}.jsonl"),
                    [{**m, "model": model, "variant": variant, "seed": seed, "score": float(s)}
                     for m, s in zip(meta, scores)])


if __name__ == "__main__":
    main()
