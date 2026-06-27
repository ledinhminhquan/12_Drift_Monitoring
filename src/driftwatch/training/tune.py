"""Calibrate the significance level alpha on the no-drift control + drift windows.

Sweeps alpha; for each, measures FPR (on control windows) and TPR (on drifted
windows) and reports the largest alpha whose FPR stays under the target — the
"calibrate every threshold on a no-drift bootstrap control before trusting it"
discipline from the design brief. Cheap, offline.
"""

from __future__ import annotations

import json
from typing import Any, Dict, List, Optional

from ..config import AppConfig, run_dir
from ..logging_utils import get_logger, utc_stamp
from ..data.dataset import (load_reference_pool, load_eval_pool, load_ood_texts,
                            items_to_pool, seed_split)
from ..data import drift_inject, samples
from ..drift.detectors import DriftBattery
from ..drift.windows import ReferenceWindow, build_reference_window
from . import metrics as M

logger = get_logger(__name__)


def tune(cfg: AppConfig, alphas: Optional[List[float]] = None, target_fpr: float = 0.05,
         n_per_type: int = 3, save: bool = True) -> Dict:
    alphas = alphas or [0.01, 0.02, 0.05, 0.10, 0.20]
    battery = DriftBattery(cfg, load_model=False)
    ref = ReferenceWindow.load()
    if ref is None or not ref.texts:
        rp = load_reference_pool(cfg)
        ref = build_reference_window(cfg, [it.text for it in rp], [int(it.label) for it in rp],
                                     model=battery.model, embedder=battery.embedder)

    eval_items = load_eval_pool(cfg)
    if len(eval_items) <= 2:
        _, eval_items = seed_split(cfg.data.seed)
    pool = items_to_pool(eval_items)
    ood = (load_ood_texts(cfg) if cfg.data.use_hf else None) or samples.ood_texts()
    wsize = drift_inject.eval_window_size(cfg, len(pool))
    windows = drift_inject.build_eval_windows(cfg, pool, ood, n_per_type=n_per_type,
                                              window_size=wsize, seed=cfg.data.seed)

    trials: List[Dict[str, Any]] = []
    for a in alphas:
        cfg.drift.alpha = a
        cfg.agent.alpha = a
        battery.feature.cfg = cfg.drift
        battery.embedding.cfg = cfg.drift
        battery.prediction.cfg = cfg.drift
        records = []
        for w in windows:
            rep = battery.run(ref, w["texts"], w.get("labels"))
            records.append({"is_drift_true": w["is_drift"], "drift_type": w["drift_type"],
                            "is_drift_pred": bool(rep.get("is_drift"))})
        m = M.detector_eval_metrics(records)
        trials.append({"alpha": a, "fpr": m.get("fpr"), "tpr": m.get("tpr"),
                       "balanced_accuracy": m.get("balanced_accuracy")})

    ok = [t for t in trials if (t["fpr"] or 1.0) <= target_fpr]
    best = max(ok or trials, key=lambda t: (t["balanced_accuracy"] or 0))
    result = {"target_fpr": target_fpr, "trials": trials, "best": best}
    if save:
        out = run_dir() / "tune"
        out.mkdir(parents=True, exist_ok=True)
        (out / "tune.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
        logger.info("tune: best alpha=%s (fpr=%s, bal_acc=%s)", best.get("alpha"),
                    best.get("fpr"), best.get("balanced_accuracy"))
    return result


__all__ = ["tune"]
