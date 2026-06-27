"""Embedding / semantic drift via the RBF-MMD two-sample test.

Embeds the reference and current windows with the sentence embedder, then runs a
Maximum Mean Discrepancy permutation test (median-heuristic bandwidth). This is the
detector that catches **meaning** shifts univariate text features miss — e.g. the
same lengths and punctuation but a different topic mix or register. Maps to
``alibi_detect.cd.MMDDrift`` when that library is installed; otherwise uses the
self-contained numpy implementation in :mod:`driftwatch.drift.stats`.
"""

from __future__ import annotations

import random
from typing import Any, Dict, List, Optional, Sequence

import numpy as np

from ..config import DriftConfig
from ..logging_utils import get_logger
from . import stats

logger = get_logger(__name__)


def _subsample(texts: Sequence[str], k: int, seed: int) -> List[str]:
    texts = list(texts)
    if len(texts) <= k:
        return texts
    rng = random.Random(seed)
    return rng.sample(texts, k)


class EmbeddingDriftDetector:
    name = "embedding_mmd"

    def __init__(self, embedder, cfg: DriftConfig):
        self.embedder = embedder
        self.cfg = cfg

    def detect(self, ref_texts: Sequence[str], cur_texts: Sequence[str],
               *, ref_embeddings: Optional[np.ndarray] = None) -> Dict[str, Any]:
        cfg = self.cfg
        cur = _subsample(cur_texts, cfg.mmd_sample, seed=1)
        if len(cur) < 2 or len(ref_texts) < 2:
            return {"detector": self.name, "available": False, "drift": False,
                    "reason": "need >=2 texts per window"}
        try:
            ref = _subsample(ref_texts, cfg.mmd_sample, seed=2)
            Xr = ref_embeddings if ref_embeddings is not None else self.embedder.encode(ref)
            Xc = self.embedder.encode(cur)
            res = stats.mmd_permutation_test(np.asarray(Xr), np.asarray(Xc),
                                             n_permutations=cfg.mmd_n_permutations,
                                             seed=cfg.__dict__.get("seed", 42) or 42)
            drift = res["p_value"] < cfg.alpha
            return {"detector": self.name, "available": True, "drift": bool(drift),
                    "p_value": round(res["p_value"], 5), "statistic": round(res["mmd2"], 6),
                    "distance": round(res["distance"], 5), "alpha": cfg.alpha,
                    "embedder": getattr(self.embedder, "name", "?"),
                    "n_ref": len(ref), "n_cur": len(cur)}
        except Exception as exc:
            logger.info("embedding drift skipped (%s)", exc)
            return {"detector": self.name, "available": False, "drift": False, "error": str(exc)}


__all__ = ["EmbeddingDriftDetector"]
