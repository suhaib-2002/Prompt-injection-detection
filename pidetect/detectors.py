"""One interface for every detector: detector.score(texts) -> higher means more likely injection."""
import joblib
import numpy as np

from pidetect.config import load_config, path
from pidetect.defence.normalise import normalise


def model_dir(model: str, variant: str, seed: int):
    return path("models", model, variant, f"seed{seed}")


class ClassicalDetector:
    def __init__(self, file):
        self.pipeline = joblib.load(file)

    def score(self, texts: list[str]) -> np.ndarray:
        if hasattr(self.pipeline, "predict_proba"):
            return self.pipeline.predict_proba(texts)[:, 1]
        return self.pipeline.decision_function(texts)


class TransformerDetector:
    def __init__(self, name_or_path, max_length: int = 512, batch_size: int = 64):
        import torch
        from transformers import AutoModelForSequenceClassification, AutoTokenizer

        self.torch = torch
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.tokenizer = AutoTokenizer.from_pretrained(name_or_path)
        self.model = AutoModelForSequenceClassification.from_pretrained(name_or_path).to(self.device).eval()
        self.max_length, self.batch_size = max_length, batch_size

    def score(self, texts: list[str]) -> np.ndarray:
        out = []
        with self.torch.inference_mode():
            for i in range(0, len(texts), self.batch_size):
                batch = self.tokenizer(texts[i:i + self.batch_size], truncation=True,
                                       max_length=self.max_length, padding=True,
                                       return_tensors="pt").to(self.device)
                logits = self.model(**batch).logits.float()
                # class 1 is the injection class for our models and for ProtectAI
                out.extend((logits[:, 1] - logits[:, 0]).cpu().tolist())
        return np.asarray(out)


class Detector:
    """A model plus the input normaliser that the hardened variant uses."""

    def __init__(self, backend, use_normaliser: bool):
        self.backend, self.use_normaliser = backend, use_normaliser

    def score(self, texts: list[str]) -> np.ndarray:
        if self.use_normaliser:
            texts = [normalise(t) for t in texts]
        return self.backend.score(texts)


def load_detector(model: str, variant: str = "baseline", seed: int = 0) -> Detector:
    cfg = load_config()
    if model == "protectai":
        return Detector(TransformerDetector(cfg["protectai"]["model"]), use_normaliser=False)
    if model == "distilbert":
        backend = TransformerDetector(model_dir(model, variant, seed), cfg["distilbert"]["max_length"])
    else:
        backend = ClassicalDetector(model_dir(model, variant, seed) / "model.joblib")
    return Detector(backend, use_normaliser=variant == "hardened")


def available_runs() -> list[tuple[str, str, int]]:
    """(model, variant, seed) for every trained model, plus ProtectAI once."""
    cfg = load_config()
    runs = [(m, v, s)
            for m in cfg["classical"] + ["distilbert"]
            for v in ("baseline", "hardened")
            for s in cfg["seeds"]
            if model_dir(m, v, s).exists()]
    return runs + [("protectai", "baseline", 0)]
