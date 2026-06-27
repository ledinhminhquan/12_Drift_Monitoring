"""Prediction / label drift + confidence drift.

Even with **no ground-truth labels**, the model's own outputs are a drift signal:
* the predicted-label distribution shifts (a chi-square two-sample test on the
  predicted-class counts) — the classic *prior / label drift* proxy;
* the mean max-softmax **confidence** drops or its distribution shifts (a KS test on
  the per-item confidences) — a calibration / uncertainty signal that often precedes
  a measurable accuracy drop.

This is the cheapest always-available detector (no embedder, no gold labels). Maps
to ``alibi_detect.cd.ChiSquareDrift`` on predictions / Evidently's prediction drift.
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional, Sequence

import numpy as np

from ..config import DriftConfig
from ..logging_utils import get_logger
from . import stats

logger = get_logger(__name__)


def _counts(labels: Sequence[int], num_labels: int) -> List[int]:
    c = [0] * num_labels
    for x in labels:
        if 0 <= int(x) < num_labels:
            c[int(x)] += 1
    return c


def _js_distance(p: np.ndarray, q: np.ndarray) -> float:
    """Jensen–Shannon distance (sqrt of the JS divergence, base-2) in [0, 1]."""
    eps = 1e-12
    p = np.asarray(p, dtype=np.float64) + eps
    q = np.asarray(q, dtype=np.float64) + eps
    p /= p.sum()
    q /= q.sum()
    m = 0.5 * (p + q)
    kl = lambda a, b: float(np.sum(a * np.log2(a / b)))
    jsd = 0.5 * kl(p, m) + 0.5 * kl(q, m)
    return float(np.sqrt(max(jsd, 0.0)))


class PredictionDriftDetector:
    name = "prediction_drift"

    def __init__(self, cfg: DriftConfig):
        self.cfg = cfg

    def detect(self, ref_pred: Sequence[int], cur_pred: Sequence[int], num_labels: int,
               *, ref_conf: Optional[Sequence[float]] = None,
               cur_conf: Optional[Sequence[float]] = None) -> Dict[str, Any]:
        cfg = self.cfg
        if not cur_pred:
            return {"detector": self.name, "available": False, "drift": False,
                    "reason": "empty current predictions"}

        ref_counts = _counts(ref_pred, num_labels)
        cur_counts = _counts(cur_pred, num_labels)
        chi2, p_label, dof = stats.chi_square_test(ref_counts, cur_counts)
        label_drift = p_label < cfg.alpha

        ref_dist = np.array(ref_counts, dtype=np.float64)
        cur_dist = np.array(cur_counts, dtype=np.float64)
        js = _js_distance(ref_dist, cur_dist) if ref_dist.sum() and cur_dist.sum() else 0.0

        out: Dict[str, Any] = {
            "detector": self.name, "available": True,
            "label_chi2": round(chi2, 4), "label_p_value": round(p_label, 5), "dof": dof,
            "label_drift": bool(label_drift),
            "js_distance": round(js, 4),
            "ref_label_dist": [round(x / max(1, sum(ref_counts)), 4) for x in ref_counts],
            "cur_label_dist": [round(x / max(1, sum(cur_counts)), 4) for x in cur_counts],
            "alpha": cfg.alpha,
        }

        conf_drift = False
        if ref_conf is not None and cur_conf is not None and len(ref_conf) and len(cur_conf):
            d, p_conf = stats.ks_2samp(ref_conf, cur_conf)
            ref_mean = float(np.mean(ref_conf))
            cur_mean = float(np.mean(cur_conf))
            conf_drift = bool(p_conf < cfg.alpha)
            out.update({
                "conf_ks": round(d, 4), "conf_p_value": round(p_conf, 5),
                "ref_mean_conf": round(ref_mean, 4), "cur_mean_conf": round(cur_mean, 4),
                "delta_mean_conf": round(cur_mean - ref_mean, 4),
                "conf_drift": conf_drift,
            })

        out["drift"] = bool(label_drift or conf_drift)
        return out


__all__ = ["PredictionDriftDetector"]
