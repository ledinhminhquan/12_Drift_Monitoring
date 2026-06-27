"""The DriftBattery — orchestrates the whole detector suite over reference vs current.

Given a cached :class:`ReferenceWindow` and a current window of texts (plus optional
gold labels), it runs every enabled detector and returns one unified drift report:

* feature drift (KS / PSI per text feature, corrected),
* embedding / semantic drift (RBF-MMD permutation test),
* prediction / confidence drift (Chi-square on predicted labels + JS + KS on confidence),
* concept drift & performance degradation (Page–Hinkley + Δmacro-F1, when labels present),
* the optional classifier two-sample test (C2ST).

The battery only *measures* — it never decides severity or action (that is the
agent's job, D1–D5). It holds the reference model + embedder (loaded once), runs
fully offline (TF-IDF model + hashing embedder + numpy detectors), and never raises
past :meth:`run` (each detector degrades to ``available: False``).
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional, Sequence

from ..config import AppConfig
from ..logging_utils import get_logger, utc_now_iso
from .c2st import C2STDetector
from .concept_drift import ConceptDriftDetector
from .embedding_drift import EmbeddingDriftDetector
from .feature_drift import FeatureDriftDetector
from .prediction_drift import PredictionDriftDetector
from .windows import ReferenceWindow

logger = get_logger(__name__)


class DriftBattery:
    def __init__(self, cfg: AppConfig, *, model=None, embedder=None, load_model: bool = True):
        self.cfg = cfg
        if model is None:
            from ..models.reference_model import load_reference_model
            model = load_reference_model(cfg.reference, prefer="transformer" if load_model else "tfidf")
        if embedder is None:
            from ..models.embedder import load_embedder
            embedder = load_embedder(cfg.embedder, prefer="st" if load_model else "hash")
        self.model = model
        self.embedder = embedder
        self.feature = FeatureDriftDetector(cfg.drift)
        self.embedding = EmbeddingDriftDetector(embedder, cfg.drift)
        self.prediction = PredictionDriftDetector(cfg.drift)
        self.concept = ConceptDriftDetector(cfg.drift)
        self.c2st = C2STDetector(embedder, cfg.drift)

    # ── helpers ───────────────────────────────────────────────────────────────
    def _safe(self, name: str, fn):
        try:
            return fn()
        except Exception as exc:  # never raise past the battery
            logger.info("detector %s failed (%s)", name, exc)
            return {"detector": name, "available": False, "drift": False, "error": str(exc)}

    def run(self, ref: ReferenceWindow, cur_texts: Sequence[str],
            cur_labels: Optional[Sequence[int]] = None) -> Dict[str, Any]:
        d = self.cfg.drift
        cur_texts = [t for t in (cur_texts or []) if isinstance(t, str)]
        n = len(cur_texts)
        if n < d.min_window:
            return {"available": False, "insufficient_data": True, "n_current": n,
                    "min_window": d.min_window, "is_drift": False,
                    "reason": f"current window {n} < min_window {d.min_window}",
                    "detectors": {}, "fired": [], "n_fired": 0,
                    "labels_available": bool(cur_labels), "generated_at": utc_now_iso()}

        num_labels = ref.num_labels or self.cfg.data.num_labels
        # one forward pass over the current window (predicted labels + confidences)
        try:
            cur_pred, cur_conf, _ = self.model.predict_batch(cur_texts)
        except Exception as exc:
            logger.info("reference model prediction failed on current window (%s)", exc)
            cur_pred, cur_conf = [], []

        detectors: Dict[str, Any] = {}
        if d.use_feature_drift:
            detectors["feature"] = self._safe("feature_drift",
                lambda: self.feature.detect(ref.feature_columns, cur_texts, ref.vocab_set))
        if d.use_embedding_mmd:
            detectors["embedding"] = self._safe("embedding_mmd",
                lambda: self.embedding.detect(ref.texts, cur_texts))
        if d.use_prediction_drift and cur_pred:
            detectors["prediction"] = self._safe("prediction_drift",
                lambda: self.prediction.detect(ref.pred_labels, cur_pred, num_labels,
                                               ref_conf=ref.confidences, cur_conf=cur_conf))
        if d.use_concept_drift and cur_labels is not None and len(cur_labels) == n and cur_pred:
            detectors["concept"] = self._safe("concept_drift",
                lambda: self.concept.detect(ref.macro_f1, list(cur_labels), cur_pred, num_labels))
        if d.use_c2st:
            detectors["c2st"] = self._safe("c2st",
                lambda: self.c2st.detect(ref.texts, cur_texts))

        fired = [name for name, r in detectors.items()
                 if r.get("available") and r.get("drift")]
        feat = detectors.get("feature", {})
        frac_feat = (feat.get("n_drifted", 0) / feat.get("n_features", 1)) if feat.get("n_features") else 0.0

        report = {
            "available": True, "insufficient_data": False, "n_current": n,
            "labels_available": bool(cur_labels is not None and len(cur_labels) == n),
            "detectors": detectors,
            "fired": fired, "n_fired": len(fired),
            "frac_features_drifted": round(frac_feat, 4),
            "is_drift": bool(fired),
            "model_version": getattr(self.model, "version", "?"),
            "model_name": getattr(self.model, "name", "?"),
            "embedder": getattr(self.embedder, "name", "?"),
            "generated_at": utc_now_iso(),
        }
        logger.info("battery: n=%d fired=%s frac_feat=%.2f is_drift=%s",
                    n, fired, frac_feat, report["is_drift"])
        return report


_BATTERY: Optional[DriftBattery] = None


def get_battery(cfg: Optional[AppConfig] = None, **kwargs) -> DriftBattery:
    global _BATTERY
    if _BATTERY is None:
        _BATTERY = DriftBattery(cfg or AppConfig(), **kwargs)
    return _BATTERY


__all__ = ["DriftBattery", "get_battery"]
