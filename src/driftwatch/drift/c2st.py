"""Classifier Two-Sample Test (C2ST) — drift as discriminability.

Train a classifier to tell reference embeddings from current embeddings; if it can
(held-out ROC-AUC significantly > 0.5), the two distributions differ — i.e. drift.
A label-permutation test gives the p-value (how often a shuffled split reaches the
observed AUC). This is the learned counterpart to MMD and maps to
``alibi_detect.cd.ClassifierDrift``. Heavier than the others (it fits a model), so
it is **off by default** (``DriftConfig.use_c2st``); enable it for a second opinion.
"""

from __future__ import annotations

import random
from typing import Any, Dict, Optional, Sequence

import numpy as np

from ..config import DriftConfig
from ..logging_utils import get_logger

logger = get_logger(__name__)


def _auc(y_true: Sequence[int], scores: Sequence[float]) -> float:
    pos = [s for t, s in zip(y_true, scores) if t == 1]
    neg = [s for t, s in zip(y_true, scores) if t == 0]
    if not pos or not neg:
        return 0.5
    wins = sum((1.0 if p > q else 0.5 if p == q else 0.0) for p in pos for q in neg)
    return wins / (len(pos) * len(neg))


class C2STDetector:
    name = "c2st"

    def __init__(self, embedder, cfg: DriftConfig):
        self.embedder = embedder
        self.cfg = cfg

    def detect(self, ref_texts: Sequence[str], cur_texts: Sequence[str],
               *, ref_embeddings: Optional[np.ndarray] = None,
               n_permutations: int = 50) -> Dict[str, Any]:
        cfg = self.cfg
        if len(ref_texts) < 10 or len(cur_texts) < 10:
            return {"detector": self.name, "available": False, "drift": False,
                    "reason": "need >=10 texts per window for C2ST"}
        try:
            from sklearn.linear_model import LogisticRegression
            from sklearn.model_selection import train_test_split

            rng = random.Random(7)
            ref = list(ref_texts)
            cur = list(cur_texts)
            k = min(len(ref), len(cur), cfg.mmd_sample)
            ref = rng.sample(ref, k) if len(ref) > k else ref
            cur = rng.sample(cur, k) if len(cur) > k else cur
            Xr = ref_embeddings if (ref_embeddings is not None and len(ref_embeddings) == len(ref)) \
                else self.embedder.encode(ref)
            Xc = self.embedder.encode(cur)
            X = np.vstack([np.asarray(Xr), np.asarray(Xc)])
            y = np.array([0] * len(ref) + [1] * len(cur))

            Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.3, random_state=7, stratify=y)
            clf = LogisticRegression(max_iter=500)
            clf.fit(Xtr, ytr)
            scores = clf.predict_proba(Xte)[:, 1]
            observed = _auc(list(yte), list(scores))

            # permutation p-value on the labels
            ge = 0
            rs = np.random.RandomState(7)
            for _ in range(n_permutations):
                yp = rs.permutation(yte)
                if _auc(list(yp), list(scores)) >= observed:
                    ge += 1
            p = (ge + 1) / (n_permutations + 1)
            drift = (observed > 0.5) and (p < cfg.alpha)
            return {"detector": self.name, "available": True, "drift": bool(drift),
                    "auc": round(float(observed), 4), "p_value": round(float(p), 5),
                    "alpha": cfg.alpha, "n_per_class": k}
        except Exception as exc:
            logger.info("c2st skipped (%s)", exc)
            return {"detector": self.name, "available": False, "drift": False, "error": str(exc)}


__all__ = ["C2STDetector"]
