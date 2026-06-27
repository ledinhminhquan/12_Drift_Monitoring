"""Concept drift & performance degradation (the supervised detectors).

When (possibly delayed) ground-truth labels arrive, the relationship P(y|x) — not
just P(x) — can change. Two complementary signals:

* **Performance degradation** — the reference model's macro-F1 on the current window
  vs the reference macro-F1; a drop beyond ``perf_drop_warn`` / ``perf_drop_alert``
  is graded warn / alert.
* **Streaming concept drift** — a Page–Hinkley test over the per-item error stream
  (1 = misclassified) flags the *point* at which the error rate jumped, catching a
  gradual regime change a single-window F1 might smooth over. Maps to
  ``river.drift.PageHinkley`` / ``ADWIN``; here it is the numpy implementation in
  :mod:`driftwatch.drift.stats`.
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional, Sequence

from ..config import DriftConfig
from ..logging_utils import get_logger
from . import stats

logger = get_logger(__name__)


class ConceptDriftDetector:
    name = "concept_drift"

    def __init__(self, cfg: DriftConfig):
        self.cfg = cfg

    def detect(self, ref_macro_f1: Optional[float], cur_true: Sequence[int],
               cur_pred: Sequence[int], num_labels: int) -> Dict[str, Any]:
        cfg = self.cfg
        if not cur_true or not cur_pred or len(cur_true) != len(cur_pred):
            return {"detector": self.name, "available": False, "drift": False,
                    "reason": "no aligned ground-truth labels for the current window"}

        from ..training.metrics import macro_f1_score
        cur_f1 = macro_f1_score(list(cur_true), list(cur_pred), num_labels)

        # streaming error signal for Page-Hinkley
        errors = [0.0 if int(t) == int(p) else 1.0 for t, p in zip(cur_true, cur_pred)]
        ph = stats.PageHinkley(delta=cfg.ph_delta, lambda_=cfg.ph_lambda,
                               min_instances=cfg.ph_min_instances)
        ph_res = ph.run(errors)

        out: Dict[str, Any] = {
            "detector": self.name, "available": True,
            "cur_macro_f1": round(cur_f1, 4),
            "ref_macro_f1": round(ref_macro_f1, 4) if ref_macro_f1 is not None else None,
            "cur_error_rate": round(sum(errors) / len(errors), 4),
            "page_hinkley": ph_res,
        }

        severity = "none"
        delta_f1 = None
        if ref_macro_f1 is not None:
            delta_f1 = cur_f1 - ref_macro_f1
            out["delta_macro_f1"] = round(delta_f1, 4)
            drop = -delta_f1
            if drop >= cfg.perf_drop_alert:
                severity = "alert"
            elif drop >= cfg.perf_drop_warn:
                severity = "warn"
        out["performance_severity"] = severity
        out["drift"] = bool(ph_res.get("changed") or severity in ("warn", "alert"))
        return out


__all__ = ["ConceptDriftDetector"]
