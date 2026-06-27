"""Evaluate (a) the monitored classifier and (b) the DETECTORS themselves.

The headline is (b): induce a balanced set of labelled drift windows
(:mod:`driftwatch.data.drift_inject`), run the **full battery** and a **single-KS
baseline** on each, and score detection TPR / FPR (controls only) / balanced
accuracy / per-drift-type recall. The story: the baseline matches the battery on
surface (lexical / length / prior) drift but **misses semantic drift**, which the
embedding-MMD arm catches — the justification for the embedding cost. Runs fully
offline on the seed (TF-IDF model + hashing embedder + numpy detectors).
"""

from __future__ import annotations

import json
from typing import Any, Dict, List, Optional

from ..config import AppConfig, run_dir
from ..logging_utils import get_logger, utc_stamp
from ..data.dataset import (load_reference_pool, load_eval_pool, load_ood_texts,
                            items_to_pool, seed_split)
from ..data import drift_inject
from ..drift import features as F
from ..drift import stats as S
from ..drift.detectors import DriftBattery
from ..drift.windows import ReferenceWindow, build_reference_window
from . import metrics as M

logger = get_logger(__name__)


def _baseline_detect(ref_columns: Dict[str, List[float]], cur_texts: List[str],
                     feature: str = "char_length", alpha: float = 0.05) -> bool:
    """Single-univariate baseline: KS on one summary feature (the floor / fast path)."""
    ref = ref_columns.get(feature)
    if not ref:
        return False
    cur = F.feature_columns(cur_texts).get(feature, [])
    _, p = S.ks_2samp(ref, cur)
    return bool(p < alpha)


def evaluate(cfg: AppConfig, limit: Optional[int] = None, save: bool = True,
             n_per_type: int = 4, load_model: bool = False) -> Dict:
    num_labels = cfg.data.num_labels

    # ---- battery (offline by default: TF-IDF model + hashing embedder) ----
    battery = DriftBattery(cfg, load_model=load_model)

    # ---- reference window ----
    ref = ReferenceWindow.load()
    if ref is None or not ref.texts:
        ref_pool = load_reference_pool(cfg, limit=limit or cfg.drift.reference_size)
        ref = build_reference_window(cfg, [it.text for it in ref_pool],
                                     [int(it.label) for it in ref_pool],
                                     model=battery.model, embedder=battery.embedder)

    # ---- monitored-classifier metrics on the held-out pool ----
    eval_items = load_eval_pool(cfg)
    if len(eval_items) <= 2:
        _, eval_items = seed_split(cfg.data.seed)
    y_true = [int(it.label) for it in eval_items]
    y_pred = [battery.model.predict(it.text)[0] for it in eval_items]
    clf_metrics = M.classification_metrics(y_true, y_pred, num_labels)

    # ---- induce labelled drift windows ----
    pool = items_to_pool(eval_items)
    ood = load_ood_texts(cfg) if cfg.data.use_hf else None
    from ..data import samples
    ood = ood or samples.ood_texts()
    wsize = drift_inject.eval_window_size(cfg, len(pool))
    windows = drift_inject.build_eval_windows(cfg, pool, ood, n_per_type=n_per_type,
                                              window_size=wsize, seed=cfg.data.seed)

    full_records: List[Dict[str, Any]] = []
    base_records: List[Dict[str, Any]] = []
    for w in windows:
        rep = battery.run(ref, w["texts"], w.get("labels"))
        full_pred = bool(rep.get("is_drift"))
        base_pred = _baseline_detect(ref.feature_columns, w["texts"], alpha=cfg.drift.alpha)
        common = {"is_drift_true": w["is_drift"], "drift_type": w["drift_type"]}
        full_records.append({**common, "is_drift_pred": full_pred})
        base_records.append({**common, "is_drift_pred": base_pred})

    full = M.detector_eval_metrics(full_records)
    base = M.detector_eval_metrics(base_records)

    result = {
        "n_windows": len(windows),
        "window_size": wsize,
        "classifier": {"name": getattr(battery.model, "name", "?"),
                       "version": getattr(battery.model, "version", "?"), **clf_metrics},
        "reference_macro_f1": ref.macro_f1,
        "embedder": getattr(battery.embedder, "name", "?"),
        "full_battery": full,
        "baseline_single_ks": base,
        "summary": {
            "monitored_macro_f1": clf_metrics["macro_f1"],
            "full_balanced_accuracy": full.get("balanced_accuracy"),
            "baseline_balanced_accuracy": base.get("balanced_accuracy"),
            "full_fpr": full.get("fpr"),
            "baseline_fpr": base.get("fpr"),
            "full_semantic_recall": full.get("per_type_recall", {}).get("covariate_semantic"),
            "baseline_semantic_recall": base.get("per_type_recall", {}).get("covariate_semantic"),
            "battery_beats_baseline": (full.get("balanced_accuracy") or 0) >= (base.get("balanced_accuracy") or 0),
        },
    }
    if save:
        out = run_dir() / "eval"
        out.mkdir(parents=True, exist_ok=True)
        payload = json.dumps(result, indent=2, ensure_ascii=False)
        (out / f"eval-{utc_stamp()}.json").write_text(payload, encoding="utf-8")
        (out / "latest.json").write_text(payload, encoding="utf-8")
        logger.info("Eval saved: full bal_acc=%s (fpr=%s) vs baseline bal_acc=%s (fpr=%s); semantic recall full=%s base=%s",
                    full.get("balanced_accuracy"), full.get("fpr"),
                    base.get("balanced_accuracy"), base.get("fpr"),
                    result["summary"]["full_semantic_recall"], result["summary"]["baseline_semantic_recall"])
    return result


__all__ = ["evaluate"]
