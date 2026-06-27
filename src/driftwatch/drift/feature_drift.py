"""Univariate input / feature drift — per-feature KS + PSI with multiple-testing control.

For each interpretable text feature (:mod:`driftwatch.drift.features`) it runs a
two-sample Kolmogorov–Smirnov test and computes the Population Stability Index
between the reference and current columns, then applies a Bonferroni / BH-FDR
correction across the feature family. The result is *attributable*: it names which
features drifted and by how much (KS D, PSI band), which is what turns an alert into
an actionable signal. Maps to ``alibi_detect.cd.KSDrift`` / Evidently's column
drift; here it is pure numpy.
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional, Sequence

import numpy as np

from ..config import DriftConfig
from ..logging_utils import get_logger
from . import features as F
from . import stats

logger = get_logger(__name__)


class FeatureDriftDetector:
    name = "feature_drift"

    def __init__(self, cfg: DriftConfig):
        self.cfg = cfg

    def detect(self, ref_columns: Dict[str, Sequence[float]], cur_texts: Sequence[str],
               vocab: Optional[set] = None) -> Dict[str, Any]:
        cfg = self.cfg
        if not ref_columns or len(cur_texts) < 2:
            return {"detector": self.name, "available": False, "drift": False,
                    "reason": "no reference columns or current window too small"}
        cur_columns = F.feature_columns(cur_texts, vocab)
        names = [n for n in F.FEATURE_NAMES if n in ref_columns and n in cur_columns]

        per_feature: Dict[str, Dict[str, Any]] = {}
        pvals: List[float] = []
        for n in names:
            ref = np.asarray(ref_columns[n], dtype=np.float64)
            cur = np.asarray(cur_columns[n], dtype=np.float64)
            d, p = stats.ks_2samp(ref, cur)
            psi_val = stats.psi(ref, cur, bins=cfg.psi_bins)
            per_feature[n] = {
                "ks": round(d, 4), "p_value": round(p, 5),
                "psi": round(psi_val, 4), "psi_band": stats.psi_band(psi_val, cfg.psi_moderate, cfg.psi_major),
                "ref_mean": round(float(np.mean(ref)), 4) if ref.size else None,
                "cur_mean": round(float(np.mean(cur)), 4) if cur.size else None,
            }
            pvals.append(p)

        corr = stats.correct_pvalues(pvals, method=cfg.correction, alpha=cfg.alpha)
        drifted: List[str] = []
        for i, n in enumerate(names):
            rejected = corr["reject"][i] if i < len(corr["reject"]) else False
            psi_val = per_feature[n]["psi"]
            # A feature drifts only on BOTH statistical significance (corrected KS) AND a
            # meaningful effect size (PSI >= moderate). This tames PSI's small-sample noise
            # *and* KS's large-sample over-sensitivity, so the FPR stays near alpha at any n.
            per_feature[n]["adjusted_p"] = corr["adjusted"][i] if i < len(corr["adjusted"]) else None
            per_feature[n]["drift"] = bool(rejected and psi_val >= cfg.psi_moderate)
            if per_feature[n]["drift"]:
                drifted.append(n)

        return {"detector": self.name, "available": True, "drift": bool(drifted),
                "n_features": len(names), "n_drifted": len(drifted),
                "drifted_features": drifted, "per_feature": per_feature,
                "correction": cfg.correction, "alpha": cfg.alpha}


__all__ = ["FeatureDriftDetector"]
