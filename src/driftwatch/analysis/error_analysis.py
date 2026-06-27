"""Detector error analysis: where the battery misses drift or false-alarms.

Runs the full battery over the induced drift windows (offline: TF-IDF model +
hashing embedder + numpy detectors) and breaks the results down:

* **false_alarm** — a ``none`` control window flagged as drift (the alarm-fatigue error);
* **missed** — a truly-drifted window the battery did not flag (per drift type — this
  exposes which drift type is hardest, typically semantic for univariate-only setups);
* **correct** — flagged drift / cleared control as appropriate.

The short keys ``false_alarm`` / ``missed`` / ``correct`` + ``per_type_recall`` are
what the charts read. Degrades gracefully — any failure returns a stub dict.
"""

from __future__ import annotations

import json
from typing import Any, Dict, List, Optional

from ..config import AppConfig, run_dir
from ..logging_utils import get_logger, utc_stamp

logger = get_logger(__name__)


def error_analysis(cfg: AppConfig = None, limit: Optional[int] = None, save: bool = True,
                   n_per_type: int = 4) -> Dict:
    cfg = cfg or AppConfig()
    try:
        from ..data.dataset import load_eval_pool, items_to_pool, load_ood_texts, seed_split
        from ..data import drift_inject, samples
        from ..drift.detectors import DriftBattery
        from ..drift.windows import ReferenceWindow, build_reference_window
        from ..data.dataset import load_reference_pool
    except Exception as exc:
        logger.warning("error_analysis: imports unavailable (%s)", exc)
        return _stub(str(exc), save)

    try:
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
    except Exception as exc:
        logger.warning("error_analysis: could not build windows (%s)", exc)
        return _stub(str(exc), save)

    false_alarm = missed = correct = 0
    per_type_total: Dict[str, int] = {}
    per_type_hit: Dict[str, int] = {}
    fa_examples: List[Dict] = []
    miss_examples: List[Dict] = []

    for w in windows:
        try:
            rep = battery.run(ref, w["texts"], w.get("labels"))
            pred = bool(rep.get("is_drift"))
        except Exception:
            continue
        truth = bool(w["is_drift"])
        dtype = w["drift_type"]
        if truth:
            per_type_total[dtype] = per_type_total.get(dtype, 0) + 1
            if pred:
                per_type_hit[dtype] = per_type_hit.get(dtype, 0) + 1
                correct += 1
            else:
                missed += 1
                if len(miss_examples) < 8:
                    miss_examples.append({"drift_type": dtype, "intensity": w.get("intensity"),
                                          "fired": rep.get("fired"), "example": w["texts"][0][:100]})
        else:
            if pred:
                false_alarm += 1
                if len(fa_examples) < 8:
                    fa_examples.append({"fired": rep.get("fired"), "example": w["texts"][0][:100]})
            else:
                correct += 1

    per_type_recall = {k: round(per_type_hit.get(k, 0) / v, 4) for k, v in sorted(per_type_total.items())}
    result = {
        "n_windows": len(windows), "window_size": wsize,
        "false_alarm": false_alarm, "missed": missed, "correct": correct,
        "per_type_recall": per_type_recall,
        "false_alarm_examples": fa_examples, "missed_examples": miss_examples,
        # short keys for the charts
        "fa": false_alarm, "miss": missed,
    }
    if save:
        _save(result)
    logger.info("error analysis: false_alarm=%d missed=%d correct=%d per_type=%s",
                false_alarm, missed, correct, per_type_recall)
    return result


def _stub(error: str, save: bool, **extra) -> Dict:
    result = {"n_windows": 0, "false_alarm": 0, "missed": 0, "correct": 0,
              "per_type_recall": {}, "false_alarm_examples": [], "missed_examples": [],
              "fa": 0, "miss": 0, "error": error}
    result.update(extra)
    if save:
        _save(result)
    return result


def _save(result: Dict) -> None:
    try:
        d = run_dir() / "error_analysis"
        d.mkdir(parents=True, exist_ok=True)
        (d / f"errors-{utc_stamp()}.json").write_text(
            json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8")
        (d / "latest.json").write_text(
            json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8")
    except Exception as exc:
        logger.info("error_analysis: could not save (%s)", exc)


__all__ = ["error_analysis"]
