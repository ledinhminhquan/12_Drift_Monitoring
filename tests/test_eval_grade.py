"""Offline evaluate() + grading checklist + monitoring-report smoke tests."""

from __future__ import annotations

from pathlib import Path

from driftwatch.training.evaluate import evaluate
from driftwatch.training.metrics import detector_eval_metrics, macro_f1_score
from driftwatch.monitoring.drift_report import monitoring_report
from driftwatch.grading.checklist import build_checklist


def test_evaluate_offline(cfg):
    res = evaluate(cfg, save=False, n_per_type=2, load_model=False)
    assert res["full_battery"]["balanced_accuracy"] is not None
    assert res["classifier"]["macro_f1"] is not None
    # the full battery should beat (or match) the single-KS baseline on balanced accuracy
    assert res["summary"]["battery_beats_baseline"] is True
    # FPR controlled
    assert res["full_battery"]["fpr"] <= 0.34


def test_detector_metrics():
    recs = [
        {"is_drift_true": True, "is_drift_pred": True, "drift_type": "covariate_semantic"},
        {"is_drift_true": True, "is_drift_pred": False, "drift_type": "concept"},
        {"is_drift_true": False, "is_drift_pred": False, "drift_type": "none"},
        {"is_drift_true": False, "is_drift_pred": True, "drift_type": "none"},
    ]
    m = detector_eval_metrics(recs)
    assert m["tpr"] == 0.5 and m["fpr"] == 0.5
    assert m["per_type_recall"]["covariate_semantic"] == 1.0
    assert m["per_type_recall"]["concept"] == 0.0


def test_macro_f1():
    assert macro_f1_score([0, 1, 2, 3], [0, 1, 2, 3], 4) == 1.0
    assert macro_f1_score([0, 0, 0, 0], [0, 1, 2, 3], 4) < 0.5


def test_monitoring_report_no_data(cfg):
    rep = monitoring_report(cfg, log_path="/nonexistent/path.jsonl", save=False)
    assert rep["status"] == "no_data"


def test_grade_runs():
    repo = Path(__file__).resolve().parents[1]
    res = build_checklist(repo)
    assert "summary" in res and res["summary"]["total"] > 0
    assert res["summary"]["FAIL"] == 0   # full repo -> no FAILs
