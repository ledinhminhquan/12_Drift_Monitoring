"""Collect generated run artifacts into one dict for the report + slides generators.

Reads the JSON written under ``run_dir()`` by training / evaluation / analysis /
monitoring — the detector evaluation (``eval/latest.json``: TPR / FPR / balanced
accuracy / per-drift-type recall for the full battery vs the single-KS baseline, plus
the monitored classifier's macro-F1), the detector error analysis (false-alarm /
missed / correct), a latency benchmark, and a monitoring snapshot — plus the
reference-model metadata + the reference-window summary. Every read is defensive: a
missing/malformed file yields ``None``/``{}`` so the report degrades to placeholders.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, Optional

from ..config import AppConfig, reference_dir, run_dir
from ..drift.windows import REFERENCE_FILE
from ..models.model_registry import read_metadata, resolve_latest


def repo_root() -> Path:
    return Path(__file__).resolve().parents[3]


def _load_json(path: Path) -> Optional[Dict[str, Any]]:
    try:
        if path.exists():
            return json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        pass
    return None


def load_artifacts(cfg: AppConfig) -> Dict[str, Any]:
    rd = run_dir()
    arts: Dict[str, Any] = {
        "eval": _load_json(rd / "eval" / "latest.json"),
        "error_analysis": _load_json(rd / "error_analysis" / "latest.json"),
        "benchmark": _load_json(rd / "benchmark" / "latest.json"),
        "tune": _load_json(rd / "tune" / "tune.json"),
        "monitoring": _load_json(rd / "monitoring" / "latest.json"),
    }
    try:
        latest = resolve_latest(cfg.reference.output_dir)
        arts["model_meta"] = read_metadata(latest) if latest else {}
    except Exception:
        arts["model_meta"] = {}
    arts["reference_window"] = _load_json(reference_dir() / REFERENCE_FILE) or {}
    return arts


def _num(v: Any) -> Optional[float]:
    return float(v) if isinstance(v, (int, float)) and not isinstance(v, bool) else None


def detector_metric(arts: Dict[str, Any], which: str, key: str) -> Optional[float]:
    """``which`` in {"full_battery","baseline_single_ks"}; key in {tpr,fpr,balanced_accuracy,...}."""
    block = (arts.get("eval") or {}).get(which) or {}
    return _num(block.get(key))


def per_type_recall(arts: Dict[str, Any], which: str) -> Dict[str, float]:
    block = (arts.get("eval") or {}).get(which) or {}
    return block.get("per_type_recall") or {}


def clf_metric(arts: Dict[str, Any], key: str) -> Optional[float]:
    block = (arts.get("eval") or {}).get("classifier") or {}
    return _num(block.get(key))


def clf_per_class(arts: Dict[str, Any], cls: str, key: str) -> Optional[float]:
    block = ((arts.get("eval") or {}).get("classifier") or {}).get("per_class") or {}
    pc = block.get(cls) or {}
    return _num(pc.get(key))


def has_eval(arts: Dict[str, Any]) -> bool:
    return bool((arts.get("eval") or {}).get("full_battery"))


def summary_stat(arts: Dict[str, Any], key: str) -> Any:
    return ((arts.get("eval") or {}).get("summary") or {}).get(key)


def beats_baseline(arts: Dict[str, Any]) -> Optional[bool]:
    v = summary_stat(arts, "battery_beats_baseline")
    return bool(v) if isinstance(v, bool) else None


def classifier_name(arts: Dict[str, Any]) -> str:
    block = (arts.get("eval") or {}).get("classifier") or {}
    return str(block.get("name") or "tfidf-logreg (offline fallback)")


def model_version(arts: Dict[str, Any]) -> str:
    mv = arts.get("model_meta") or {}
    rw = arts.get("reference_window") or {}
    return str(mv.get("version") or rw.get("model_version") or "untrained (TF-IDF fallback)")


def base_model(arts: Dict[str, Any]) -> str:
    mv = arts.get("model_meta") or {}
    return str(mv.get("base_model") or "distilbert-base-uncased")


def embedder_name(arts: Dict[str, Any]) -> str:
    rw = arts.get("reference_window") or {}
    return str(rw.get("embedder_name") or (arts.get("eval") or {}).get("embedder")
               or "BAAI/bge-small-en-v1.5 (hashing fallback offline)")


def reference_macro_f1(arts: Dict[str, Any]) -> Optional[float]:
    rw = arts.get("reference_window") or {}
    v = rw.get("macro_f1")
    if v is None:
        v = (arts.get("eval") or {}).get("reference_macro_f1")
    return _num(v)


def latency(arts: Dict[str, Any], pct: str = "p50") -> Optional[float]:
    b = (arts.get("benchmark") or {}).get("latency_ms") or {}
    return _num(b.get(pct))


def error_breakdown(arts: Dict[str, Any]) -> Dict[str, Optional[float]]:
    ea = arts.get("error_analysis") or {}
    return {"false_alarm": _num(ea.get("false_alarm")), "missed": _num(ea.get("missed")),
            "correct": _num(ea.get("correct"))}


def read_doc(name: str) -> str:
    p = repo_root() / "docs" / name
    try:
        return p.read_text(encoding="utf-8")
    except Exception:
        return ""


__all__ = [
    "load_artifacts", "read_doc", "repo_root",
    "detector_metric", "per_type_recall", "clf_metric", "clf_per_class", "has_eval",
    "summary_stat", "beats_baseline", "classifier_name", "model_version", "base_model",
    "embedder_name", "reference_macro_f1", "latency", "error_breakdown",
]
