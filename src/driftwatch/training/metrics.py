"""Metrics for the monitored classifier AND for the detectors themselves.

* Classifier: accuracy, **macro-F1 (headline)**, per-class P/R/F1 (multi-class).
* Detectors: **TPR** (detection rate over drifted windows), **FPR / false-alarm rate**
  (measured only on ``none`` control windows), **Balanced Accuracy** (the headline),
  per-drift-type recall, and mean detection-related counts — you cannot ship a
  monitor you have not measured.

Pure python + numpy; sklearn used only if present (with fallbacks).
"""

from __future__ import annotations

from typing import Any, Dict, List, Sequence


def _safe_div(a: float, b: float) -> float:
    return a / b if b else 0.0


def macro_f1_score(y_true: Sequence[int], y_pred: Sequence[int], num_labels: int) -> float:
    f1s = []
    for c in range(num_labels):
        tp = sum(1 for t, p in zip(y_true, y_pred) if p == c and t == c)
        fp = sum(1 for t, p in zip(y_true, y_pred) if p == c and t != c)
        fn = sum(1 for t, p in zip(y_true, y_pred) if p != c and t == c)
        prec = _safe_div(tp, tp + fp)
        rec = _safe_div(tp, tp + fn)
        f1s.append(_safe_div(2 * prec * rec, prec + rec))
    return round(sum(f1s) / len(f1s), 4) if f1s else 0.0


def classification_metrics(y_true: Sequence[int], y_pred: Sequence[int],
                           num_labels: int) -> Dict[str, Any]:
    n = len(y_true)
    acc = _safe_div(sum(int(t == p) for t, p in zip(y_true, y_pred)), n)
    per_class: Dict[str, Dict[str, float]] = {}
    f1s = []
    for c in range(num_labels):
        tp = sum(1 for t, p in zip(y_true, y_pred) if p == c and t == c)
        fp = sum(1 for t, p in zip(y_true, y_pred) if p == c and t != c)
        fn = sum(1 for t, p in zip(y_true, y_pred) if p != c and t == c)
        prec = _safe_div(tp, tp + fp)
        rec = _safe_div(tp, tp + fn)
        f1 = _safe_div(2 * prec * rec, prec + rec)
        per_class[str(c)] = {"precision": round(prec, 4), "recall": round(rec, 4), "f1": round(f1, 4)}
        f1s.append(f1)
    return {"accuracy": round(acc, 4), "macro_f1": round(sum(f1s) / len(f1s), 4) if f1s else 0.0,
            "per_class": per_class, "n": n}


def detector_eval_metrics(records: List[Dict[str, Any]]) -> Dict[str, Any]:
    """Aggregate per-window (is_drift_true, is_drift_pred, drift_type) into detector metrics.

    Returns TPR, FPR (controls only), TNR, balanced accuracy (headline), precision,
    overall accuracy, and per-drift-type recall.
    """
    if not records:
        return {"n": 0}
    tp = fp = tn = fn = 0
    per_type_total: Dict[str, int] = {}
    per_type_hit: Dict[str, int] = {}
    for r in records:
        truth = bool(r.get("is_drift_true"))
        pred = bool(r.get("is_drift_pred"))
        dtype = str(r.get("drift_type", "?"))
        if truth:
            per_type_total[dtype] = per_type_total.get(dtype, 0) + 1
            if pred:
                tp += 1
                per_type_hit[dtype] = per_type_hit.get(dtype, 0) + 1
            else:
                fn += 1
        else:
            if pred:
                fp += 1
            else:
                tn += 1
    tpr = _safe_div(tp, tp + fn)
    fpr = _safe_div(fp, fp + tn)
    tnr = _safe_div(tn, tn + fp)
    precision = _safe_div(tp, tp + fp)
    bal_acc = (tpr + tnr) / 2.0
    per_type_recall = {k: round(_safe_div(per_type_hit.get(k, 0), v), 4)
                       for k, v in sorted(per_type_total.items())}
    return {
        "n": len(records),
        "tp": tp, "fp": fp, "tn": tn, "fn": fn,
        "tpr": round(tpr, 4), "fpr": round(fpr, 4), "tnr": round(tnr, 4),
        "precision": round(precision, 4),
        "balanced_accuracy": round(bal_acc, 4),
        "accuracy": round(_safe_div(tp + tn, len(records)), 4),
        "per_type_recall": per_type_recall,
        "n_controls": tn + fp, "n_drift": tp + fn,
    }


__all__ = ["macro_f1_score", "classification_metrics", "detector_eval_metrics"]
