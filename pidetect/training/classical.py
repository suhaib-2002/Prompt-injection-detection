"""TF-IDF with logistic regression, linear SVM and random forest.

    python -m pidetect.training.classical --variant baseline
    python -m pidetect.training.classical --variant hardened
"""
import argparse

import joblib
from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import FeatureUnion, Pipeline
from sklearn.svm import LinearSVC

from pidetect.config import load_config
from pidetect.detectors import model_dir
from pidetect.defence.adversarial import training_data


def build(name: str, seed: int) -> Pipeline:
    features = FeatureUnion([
        ("word", TfidfVectorizer(ngram_range=(1, 2), min_df=2, sublinear_tf=True)),
        ("char", TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), min_df=2, sublinear_tf=True)),
    ])
    classifier = {
        "lr": LogisticRegression(C=10, max_iter=2000, random_state=seed),
        "svm": LinearSVC(C=1.0, random_state=seed),
        "rf": RandomForestClassifier(n_estimators=300, n_jobs=-1, random_state=seed),
    }[name]
    return Pipeline([("features", features), ("classifier", classifier)])


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--variant", choices=["baseline", "hardened"], required=True)
    variant = parser.parse_args().variant
    cfg = load_config()
    for seed in cfg["seeds"]:
        texts, labels = training_data(variant, seed)
        for name in cfg["classical"]:
            target = model_dir(name, variant, seed)
            target.mkdir(parents=True, exist_ok=True)
            joblib.dump(build(name, seed).fit(texts, labels), target / "model.joblib")
            print(f"trained {name} / {variant} / seed {seed} on {len(texts)} rows")


if __name__ == "__main__":
    main()
