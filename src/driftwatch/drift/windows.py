"""Reference- and current-window containers + the cached reference baseline artifact.

The **reference window** is the snapshot of "what normal looks like": the reference
texts (a capped sample), their gold labels (if any), the reference model's predicted
labels + confidences on them, the reference vocabulary (for the OOV feature), the
per-feature reference columns, and the reference performance (macro-F1). It is
computed once after training and cached to ``reference_dir()/reference_window.json``
so the monitor can compare any current window against it cheaply.
"""

from __future__ import annotations

import json
import random
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional

from ..config import AppConfig, reference_dir
from ..logging_utils import get_logger, utc_now_iso
from . import features as F

logger = get_logger(__name__)

REFERENCE_FILE = "reference_window.json"


@dataclass
class ReferenceWindow:
    texts: List[str]
    labels: Optional[List[int]] = None
    pred_labels: List[int] = field(default_factory=list)
    confidences: List[float] = field(default_factory=list)
    vocab: List[str] = field(default_factory=list)
    feature_columns: Dict[str, List[float]] = field(default_factory=dict)
    num_labels: int = 4
    macro_f1: Optional[float] = None
    model_version: str = "?"
    embedder_name: str = "?"
    created_at: str = ""

    @property
    def vocab_set(self) -> set:
        return set(self.vocab)

    def pred_label_counts(self) -> List[int]:
        counts = [0] * self.num_labels
        for p in self.pred_labels:
            if 0 <= int(p) < self.num_labels:
                counts[int(p)] += 1
        return counts

    def to_dict(self) -> Dict[str, Any]:
        return {
            "texts": self.texts, "labels": self.labels,
            "pred_labels": self.pred_labels, "confidences": self.confidences,
            "vocab": self.vocab, "feature_columns": self.feature_columns,
            "num_labels": self.num_labels, "macro_f1": self.macro_f1,
            "model_version": self.model_version, "embedder_name": self.embedder_name,
            "created_at": self.created_at or utc_now_iso(),
        }

    def save(self, path: Optional[str] = None) -> Path:
        out = Path(path) if path else reference_dir() / REFERENCE_FILE
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(self.to_dict(), ensure_ascii=False, indent=2), encoding="utf-8")
        logger.info("reference window saved -> %s (%d texts)", out, len(self.texts))
        return out

    @classmethod
    def load(cls, path: Optional[str] = None) -> Optional["ReferenceWindow"]:
        p = Path(path) if path else reference_dir() / REFERENCE_FILE
        if not p.exists():
            return None
        try:
            d = json.loads(p.read_text(encoding="utf-8"))
            return cls(
                texts=d.get("texts", []), labels=d.get("labels"),
                pred_labels=d.get("pred_labels", []), confidences=d.get("confidences", []),
                vocab=d.get("vocab", []), feature_columns=d.get("feature_columns", {}),
                num_labels=int(d.get("num_labels", 4)), macro_f1=d.get("macro_f1"),
                model_version=d.get("model_version", "?"), embedder_name=d.get("embedder_name", "?"),
                created_at=d.get("created_at", ""))
        except Exception as exc:
            logger.warning("could not load reference window %s (%s)", p, exc)
            return None


def build_reference_window(cfg: AppConfig, texts: List[str], labels: Optional[List[int]] = None,
                           *, model=None, embedder=None, max_size: Optional[int] = None) -> ReferenceWindow:
    """Compute the reference baseline from reference texts (+ optional gold labels).

    Runs the reference model over the texts (predicted labels + confidences),
    extracts the reference vocabulary + per-feature columns, and — when gold labels
    are present — records the reference macro-F1. ``model``/``embedder`` are loaded
    from cfg when not supplied; both degrade to the offline baseline.
    """
    cap = max_size or cfg.drift.reference_size
    rng = random.Random(cfg.data.seed)
    idx = list(range(len(texts)))
    if len(idx) > cap:
        rng.shuffle(idx)
        idx = sorted(idx[:cap])
    texts = [texts[i] for i in idx]
    labels = [labels[i] for i in idx] if labels else None

    if model is None:
        from ..models.reference_model import load_reference_model
        model = load_reference_model(cfg.reference, prefer="transformer")
    emb_name = "?"
    if embedder is not None:
        emb_name = getattr(embedder, "name", "?")

    pred_labels, confidences, _ = model.predict_batch(texts)

    vocab = sorted(F.build_vocab(texts))
    cols = F.feature_columns(texts, set(vocab))
    feature_columns = {k: [float(x) for x in v] for k, v in cols.items()}

    macro_f1 = None
    if labels:
        try:
            from ..training.metrics import macro_f1_score
            macro_f1 = macro_f1_score(labels, pred_labels, cfg.data.num_labels)
        except Exception as exc:
            logger.info("reference macro-F1 skipped (%s)", exc)

    return ReferenceWindow(
        texts=texts, labels=labels, pred_labels=[int(p) for p in pred_labels],
        confidences=[float(c) for c in confidences], vocab=vocab,
        feature_columns=feature_columns, num_labels=cfg.data.num_labels,
        macro_f1=macro_f1, model_version=getattr(model, "version", "?"),
        embedder_name=emb_name, created_at=utc_now_iso())


__all__ = ["ReferenceWindow", "build_reference_window", "REFERENCE_FILE"]
