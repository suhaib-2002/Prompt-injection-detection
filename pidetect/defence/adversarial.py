"""Training texts for the baseline and hardened variants."""
import random

from pidetect.config import load_config, path
from pidetect.schema import read_jsonl
from pidetect.defence.normalise import normalise
from pidetect.attacks.transforms import FAMILIES, apply


def training_data(variant: str, seed: int) -> tuple[list[str], list[int]]:
    rows = read_jsonl(path("data", "train.jsonl"))
    texts = [r["text"] for r in rows]
    labels = [r["label"] for r in rows]
    if variant == "baseline":
        return texts, labels

    cfg = load_config()["adversarial"]
    held_out = cfg["held_out_family"]
    pool = [(family, name) for family, attacks in FAMILIES.items() if family != held_out for name in attacks]
    paraphrases = {}
    file = path("data", "paraphrases_train.jsonl")
    if held_out != "paraphrase" and file.exists():
        paraphrases = {p["parent_id"]: p["text"] for p in read_jsonl(file)}

    rng = random.Random(seed)
    # both labels are attacked, so obfuscation alone does not signal "malicious"
    for r in rng.sample(rows, int(cfg["fraction"] * len(rows))):
        options = pool + ([("paraphrase", "llm")] if r["id"] in paraphrases else [])
        family, name = rng.choice(options)
        text = paraphrases[r["id"]] if family == "paraphrase" else apply(family, name, r["text"], r["id"])
        texts.append(text)
        labels.append(r["label"])
    return [normalise(t) for t in texts], labels
