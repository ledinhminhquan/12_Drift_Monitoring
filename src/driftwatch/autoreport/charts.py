"""Matplotlib charts for the drift-monitoring report/slides.

Renders the central evidence:
  * a **detector** bar chart — balanced accuracy / TPR / FPR for the single-KS baseline
    vs the full battery (the full battery should match or beat at equal-or-lower FPR);
  * a **per-drift-type recall** chart (baseline vs full) — the headline win is the
    ``covariate_semantic`` column, where embedding-MMD detects what univariate misses;
  * the monitored-classifier **per-class F1** (the 4 topics);
  * a detector **error-breakdown** (false alarm / missed / correct).

Returns saved PNG paths under ``run_dir()/report``. matplotlib is lazy-imported;
every chart degrades to ``None`` when it (or the data) is unavailable.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from ..logging_utils import get_logger

logger = get_logger(__name__)

_BASELINE = "#9aa7b4"
_FULL = "#2b6cb0"
_OK = "#2f855a"
_WARN = "#dd6b20"
_BAD = "#c53030"


def _mpl():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    return plt


def _f(d: Dict[str, Any], key: str) -> Optional[float]:
    v = (d or {}).get(key)
    return float(v) if isinstance(v, (int, float)) and not isinstance(v, bool) else None


def detector_chart(eval_art: Dict[str, Any], out_path: Path) -> Optional[Path]:
    full = (eval_art or {}).get("full_battery") or {}
    base = (eval_art or {}).get("baseline_single_ks") or {}
    if not full:
        return None
    try:
        plt = _mpl()
        metrics = [("balanced_accuracy", "Balanced Acc"), ("tpr", "TPR"), ("fpr", "FPR")]
        x = list(range(len(metrics)))
        width = 0.38
        fig, ax = plt.subplots(figsize=(6.6, 3.6))
        bvals = [(_f(base, k) or 0.0) for k, _ in metrics]
        fvals = [(_f(full, k) or 0.0) for k, _ in metrics]
        ax.bar([i - width / 2 for i in x], bvals, width, label="single-KS baseline", color=_BASELINE)
        ax.bar([i + width / 2 for i in x], fvals, width, label="full battery", color=_FULL)
        for i, v in enumerate(bvals):
            ax.text(i - width / 2, v + 0.01, f"{v:.2f}", ha="center", va="bottom", fontsize=7)
        for i, v in enumerate(fvals):
            ax.text(i + width / 2, v + 0.01, f"{v:.2f}", ha="center", va="bottom", fontsize=7)
        ax.set_xticks(x); ax.set_xticklabels([l for _, l in metrics])
        ax.set_ylim(0, 1.05); ax.set_ylabel("score")
        ax.set_title("Drift detector: baseline vs full battery (lower FPR is better)")
        ax.legend(fontsize=8, loc="upper right")
        fig.tight_layout(); fig.savefig(out_path, dpi=130); plt.close(fig)
        return out_path
    except Exception as exc:
        logger.info("detector_chart skipped (%s)", exc)
        return None


def per_type_recall_chart(eval_art: Dict[str, Any], out_path: Path) -> Optional[Path]:
    full = ((eval_art or {}).get("full_battery") or {}).get("per_type_recall") or {}
    base = ((eval_art or {}).get("baseline_single_ks") or {}).get("per_type_recall") or {}
    if not full:
        return None
    try:
        plt = _mpl()
        types = [t for t in full.keys() if t != "none"]
        if not types:
            return None
        x = list(range(len(types)))
        width = 0.38
        fig, ax = plt.subplots(figsize=(7.2, 3.8))
        bvals = [float(base.get(t, 0.0)) for t in types]
        fvals = [float(full.get(t, 0.0)) for t in types]
        ax.bar([i - width / 2 for i in x], bvals, width, label="single-KS baseline", color=_BASELINE)
        ax.bar([i + width / 2 for i in x], fvals, width, label="full battery", color=_FULL)
        ax.set_xticks(x)
        ax.set_xticklabels([t.replace("covariate_", "cov_\n") for t in types], fontsize=7)
        ax.set_ylim(0, 1.05); ax.set_ylabel("recall")
        ax.set_title("Per-drift-type recall (semantic is the headline win)")
        ax.legend(fontsize=8, loc="lower left")
        fig.tight_layout(); fig.savefig(out_path, dpi=130); plt.close(fig)
        return out_path
    except Exception as exc:
        logger.info("per_type_recall_chart skipped (%s)", exc)
        return None


def classifier_chart(eval_art: Dict[str, Any], out_path: Path, label_names=None) -> Optional[Path]:
    clf = (eval_art or {}).get("classifier") or {}
    per_class = clf.get("per_class") or {}
    if not per_class:
        return None
    try:
        plt = _mpl()
        classes = sorted(per_class.keys(), key=lambda k: int(k) if str(k).isdigit() else 0)
        f1s = [float((per_class.get(c) or {}).get("f1", 0.0)) for c in classes]
        names = [label_names[int(c)] if (label_names and str(c).isdigit() and int(c) < len(label_names)) else c
                 for c in classes]
        fig, ax = plt.subplots(figsize=(6.2, 3.6))
        ax.bar(names, f1s, color=_FULL)
        for i, v in enumerate(f1s):
            ax.text(i, v + 0.01, f"{v:.2f}", ha="center", va="bottom", fontsize=8)
        ax.set_ylim(0, 1.05); ax.set_ylabel("F1")
        ax.set_title(f"Monitored model per-class F1 (macro-F1 {clf.get('macro_f1', 0):.2f})")
        fig.tight_layout(); fig.savefig(out_path, dpi=130); plt.close(fig)
        return out_path
    except Exception as exc:
        logger.info("classifier_chart skipped (%s)", exc)
        return None


def error_modes_chart(err_art: Dict[str, Any], out_path: Path) -> Optional[Path]:
    if not err_art:
        return None
    fa = err_art.get("false_alarm")
    miss = err_art.get("missed")
    correct = err_art.get("correct")
    vals = [fa, miss, correct]
    if not any(isinstance(v, (int, float)) and not isinstance(v, bool) for v in vals):
        return None
    try:
        plt = _mpl()
        labels = ["false alarm\n(control flagged)", "missed\n(drift not caught)", "correct"]
        nums = [float(v) if isinstance(v, (int, float)) and not isinstance(v, bool) else 0.0 for v in vals]
        fig, ax = plt.subplots(figsize=(5.8, 3.4))
        ax.bar(labels, nums, color=[_WARN, _BAD, _OK])
        for i, v in enumerate(nums):
            ax.text(i, v, f"{v:.0f}", ha="center", va="bottom", fontsize=8)
        ax.set_ylabel("# windows"); ax.set_title("Detector error modes")
        fig.tight_layout(); fig.savefig(out_path, dpi=130); plt.close(fig)
        return out_path
    except Exception as exc:
        logger.info("error_modes_chart skipped (%s)", exc)
        return None


def build_all(arts: Dict[str, Any], out_dir: Path, label_names=None) -> List[Tuple[str, Path]]:
    try:
        out_dir.mkdir(parents=True, exist_ok=True)
    except Exception:
        return []
    charts: List[Tuple[str, Path]] = []
    jobs = [
        ("detector", lambda p: detector_chart(arts.get("eval") or {}, p)),
        ("per_type", lambda p: per_type_recall_chart(arts.get("eval") or {}, p)),
        ("classifier", lambda p: classifier_chart(arts.get("eval") or {}, p, label_names)),
        ("errors", lambda p: error_modes_chart(arts.get("error_analysis") or {}, p)),
    ]
    for name, fn in jobs:
        try:
            p = fn(out_dir / f"{name}.png")
        except Exception as exc:
            logger.info("chart %s skipped (%s)", name, exc)
            p = None
        if p:
            charts.append((name, p))
    return charts


__all__ = ["detector_chart", "per_type_recall_chart", "classifier_chart", "error_modes_chart", "build_all"]
