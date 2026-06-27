"""The REFERENCE classifier — the production NLP model whose drift driftwatch monitors.

* ``TfidfLogRegClassifier`` — dependency-light multi-class baseline (sklearn TF-IDF →
  Logistic Regression). Trains in seconds on CPU; the offline fallback + the floor
  the transformer must beat.
* ``TransformerClassifier`` — wraps a fine-tuned HF sequence classifier
  (`distilbert-base-uncased` etc.) over the AG-News topics.

Both expose ``predict(text) -> (label:int, confidence:float)``,
``predict_proba(text) -> np.ndarray[num_labels]`` and a batched
``predict_batch(texts) -> (labels, confidences, probs)`` — the prediction-drift
detector consumes the predicted-label distribution and the max-softmax confidence
over a whole window, so the batched path matters.
"""

from __future__ import annotations

from pathlib import Path
from typing import List, Optional, Sequence, Tuple

import numpy as np

from ..config import ReferenceModelConfig
from ..logging_utils import get_logger
from .model_registry import resolve_latest

logger = get_logger(__name__)

# AG News topic taxonomy (override via cfg.data.label_names where relevant)
LABELS = {0: "World", 1: "Sports", 2: "Business", 3: "Sci/Tech"}


class TfidfLogRegClassifier:
    name = "tfidf-logreg"
    version = "tfidf-1.0"

    def __init__(self, cfg: Optional[ReferenceModelConfig] = None):
        self.cfg = cfg
        self.vec = None
        self.clf = None
        self.classes_: List[int] = []

    def fit(self, texts: List[str], labels: List[int]) -> "TfidfLogRegClassifier":
        from sklearn.feature_extraction.text import TfidfVectorizer
        from sklearn.linear_model import LogisticRegression
        self.vec = TfidfVectorizer(stop_words="english", ngram_range=(1, 2),
                                   max_features=50000, sublinear_tf=True, min_df=1)
        X = self.vec.fit_transform(texts)
        self.clf = LogisticRegression(max_iter=1000, class_weight="balanced", C=4.0)
        self.clf.fit(X, labels)
        self.classes_ = list(self.clf.classes_)
        return self

    def predict_proba(self, text: str) -> np.ndarray:
        return self.predict_proba_batch([text])[0]

    def predict_proba_batch(self, texts: Sequence[str]) -> np.ndarray:
        n_labels = (self.cfg.num_labels if self.cfg else 4)
        if self.vec is None or self.clf is None:
            return np.full((len(texts), n_labels), 1.0 / n_labels)
        X = self.vec.transform(list(texts))
        proba = self.clf.predict_proba(X)
        # remap to a dense [n, num_labels] in label order 0..num_labels-1
        out = np.zeros((proba.shape[0], n_labels), dtype=np.float64)
        for j, c in enumerate(self.classes_):
            if 0 <= int(c) < n_labels:
                out[:, int(c)] = proba[:, j]
        row = out.sum(axis=1, keepdims=True)
        row[row == 0] = 1.0
        return out / row

    def predict(self, text: str) -> Tuple[int, float]:
        p = self.predict_proba(text)
        lab = int(np.argmax(p))
        return lab, float(p[lab])

    def predict_batch(self, texts: Sequence[str]) -> Tuple[List[int], List[float], np.ndarray]:
        probs = self.predict_proba_batch(texts)
        labels = [int(i) for i in np.argmax(probs, axis=1)]
        conf = [float(probs[i, labels[i]]) for i in range(len(labels))]
        return labels, conf, probs

    def save(self, path: str | Path) -> None:
        import joblib
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump({"vec": self.vec, "clf": self.clf, "classes": self.classes_}, path)

    @classmethod
    def load(cls, path: str | Path, cfg: Optional[ReferenceModelConfig] = None) -> "TfidfLogRegClassifier":
        import joblib
        obj = cls(cfg)
        data = joblib.load(Path(path))
        obj.vec, obj.clf = data["vec"], data["clf"]
        obj.classes_ = data.get("classes", list(getattr(obj.clf, "classes_", [])))
        return obj


class TransformerClassifier:
    name = "transformer"

    def __init__(self, pipe, cfg: ReferenceModelConfig, version: str = "ref-1.0"):
        self.pipe = pipe
        self.cfg = cfg
        self.version = version
        self.num_labels = cfg.num_labels

    @classmethod
    def from_pretrained(cls, model_path: str, cfg: ReferenceModelConfig,
                        device: Optional[int] = None) -> "TransformerClassifier":
        from transformers import pipeline  # lazy
        dev = device if device is not None else -1
        try:
            import torch
            if torch.cuda.is_available():
                dev = 0
        except Exception:
            pass
        pipe = pipeline("text-classification", model=model_path, tokenizer=model_path,
                        truncation=True, max_length=cfg.max_length, top_k=None, device=dev)
        return cls(pipe, cfg, version=_read_version(model_path))

    @staticmethod
    def _label_index(label: str) -> int:
        s = str(label).lower()
        if s.startswith("label_"):
            try:
                return int(s.split("_")[-1])
            except Exception:
                return 0
        for i, name in LABELS.items():
            if s == name.lower():
                return i
        try:
            return int(s)
        except Exception:
            return 0

    def predict_proba_batch(self, texts: Sequence[str]) -> np.ndarray:
        texts = [t[: self.cfg.max_length * 6] for t in texts]
        out = self.pipe(list(texts))
        rows = []
        for item in out:
            scored = item if isinstance(item, list) else [item]
            vec = np.zeros(self.num_labels, dtype=np.float64)
            for r in scored:
                idx = self._label_index(r.get("label", ""))
                if 0 <= idx < self.num_labels:
                    vec[idx] = float(r.get("score", 0.0))
            s = vec.sum()
            rows.append(vec / s if s > 0 else np.full(self.num_labels, 1.0 / self.num_labels))
        return np.vstack(rows) if rows else np.zeros((0, self.num_labels))

    def predict_proba(self, text: str) -> np.ndarray:
        return self.predict_proba_batch([text])[0]

    def predict(self, text: str) -> Tuple[int, float]:
        p = self.predict_proba(text)
        lab = int(np.argmax(p))
        return lab, float(p[lab])

    def predict_batch(self, texts: Sequence[str]) -> Tuple[List[int], List[float], np.ndarray]:
        probs = self.predict_proba_batch(texts)
        labels = [int(i) for i in np.argmax(probs, axis=1)]
        conf = [float(probs[i, labels[i]]) for i in range(len(labels))]
        return labels, conf, probs


def _read_version(model_path: str) -> str:
    meta = Path(model_path) / "model_meta.json"
    if meta.exists():
        try:
            import json
            return json.loads(meta.read_text(encoding="utf-8")).get("version", "ref-1.0")
        except Exception:
            pass
    return "ref-base"


def _seed_baseline(cfg: ReferenceModelConfig) -> TfidfLogRegClassifier:
    from ..data import samples
    return TfidfLogRegClassifier(cfg).fit(samples.reference_texts(), samples.reference_labels())


def load_reference_model(cfg: ReferenceModelConfig, *, prefer: str = "transformer",
                         device: Optional[int] = None):
    """Fine-tuned transformer > saved TF-IDF baseline > a baseline trained on the seed."""
    if prefer == "transformer":
        latest = resolve_latest(cfg.output_dir)
        if latest is not None:
            try:
                return TransformerClassifier.from_pretrained(str(latest), cfg, device=device)
            except Exception as exc:
                logger.info("Transformer reference model unavailable (%s); using TF-IDF baseline.", exc)
    if cfg.baseline_path.exists():
        try:
            return TfidfLogRegClassifier.load(cfg.baseline_path, cfg)
        except Exception as exc:
            logger.info("Saved baseline unload failed (%s); training a seed baseline.", exc)
    return _seed_baseline(cfg)


__all__ = ["TfidfLogRegClassifier", "TransformerClassifier", "load_reference_model", "LABELS"]
