"""Fine-tune DistilBERT for every seed.

    python -m pidetect.training.transformer --variant baseline
    python -m pidetect.training.transformer --variant hardened
"""
import argparse

import numpy as np
from datasets import Dataset
from sklearn.metrics import f1_score
from transformers import (AutoModelForSequenceClassification, AutoTokenizer, DataCollatorWithPadding,
                          Trainer, TrainingArguments, set_seed)

from pidetect.config import load_config, path
from pidetect.detectors import model_dir
from pidetect.schema import read_jsonl
from pidetect.defence.adversarial import training_data
from pidetect.defence.normalise import normalise


def train(variant: str, seed: int):
    cfg = load_config()["distilbert"]
    set_seed(seed)
    tokenizer = AutoTokenizer.from_pretrained(cfg["model"])

    def dataset(texts, labels):
        ds = Dataset.from_dict({"text": texts, "label": labels})
        return ds.map(lambda b: tokenizer(b["text"], truncation=True, max_length=cfg["max_length"]),
                      batched=True, remove_columns=["text"])

    val = read_jsonl(path("data", "val.jsonl"))
    val_texts = [r["text"] if variant == "baseline" else normalise(r["text"]) for r in val]
    target = model_dir("distilbert", variant, seed)

    model = AutoModelForSequenceClassification.from_pretrained(cfg["model"], num_labels=2)
    trainer = Trainer(
        model=model,
        args=TrainingArguments(
            output_dir=str(target / "checkpoints"),
            num_train_epochs=cfg["epochs"],
            per_device_train_batch_size=cfg["batch_size"],
            per_device_eval_batch_size=cfg["batch_size"],
            learning_rate=cfg["learning_rate"],
            eval_strategy="epoch",
            save_strategy="epoch",
            save_total_limit=1,
            save_only_model=True,
            load_best_model_at_end=True,
            metric_for_best_model="f1",
            report_to="none",
            seed=seed,
        ),
        train_dataset=dataset(*training_data(variant, seed)),
        eval_dataset=dataset(val_texts, [r["label"] for r in val]),
        data_collator=DataCollatorWithPadding(tokenizer),
        compute_metrics=lambda p: {"f1": f1_score(p.label_ids, np.argmax(p.predictions, axis=1))},
    )
    trainer.train()
    trainer.save_model(str(target))
    tokenizer.save_pretrained(str(target))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--variant", choices=["baseline", "hardened"], required=True)
    variant = parser.parse_args().variant
    for seed in load_config()["seeds"]:
        print(f"== distilbert / {variant} / seed {seed}", flush=True)
        train(variant, seed)


if __name__ == "__main__":
    main()
