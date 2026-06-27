"""Production monitoring report from the serving request log (drift-check JSONL).

Reads the append-only log written by the monitoring agent
(:class:`driftwatch.logging_utils.JsonlLogger` at ``cfg.serving.request_log_path``)
and turns raw ``drift_check`` events into an at-a-glance health picture: window
volume, the status mix (ok / drift / insufficient_data), the **drift rate**, the
severity + recommended-action distributions, latency (mean + p95), and a *meta-drift*
signal that compares a recent window of monitoring traffic against an earlier baseline
(a rising drift rate, a shift toward higher severities, or more retrain
recommendations is the tell-tale of an escalating situation or an alarm-fatigue
problem). This is the OPERATIONAL monitor of the monitor itself — distinct from the
per-window detector battery.

Each logged event has the shape::

    {"ts": ..., "event": "drift_check", "window_id": ..., "status": "ok"|"drift"|...,
     "drift": true|false, "severity": "none"|"low"|"moderate"|"severe",
     "recommendation": "none"|"collect_labels"|"shadow_eval"|"retrain",
     "root_cause": ..., "n_current": ..., "metrics": {"latency_ms": ...}}

The function never raises past its entrypoint: a missing / empty / corrupt log
yields ``{"status": "no_data", ...}``. Stdlib only — imports cleanly offline.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List, Optional

from ..config import AppConfig, run_dir
from ..logging_utils import get_logger, utc_stamp

logger = get_logger(__name__)

_EVENT = "drift_check"
_SEVERITIES = ("none", "low", "moderate", "severe")
_ACTIONS = ("none", "collect_labels", "shadow_eval", "retrain")


def _read_logs(path: Path) -> List[Dict[str, Any]]:
    rows: List[Dict[str, Any]] = []
    if not path.exists():
        return rows
    try:
        raw = path.read_text(encoding="utf-8")
    except Exception as exc:
        logger.warning("could not read request log %s: %s", path, exc)
        return rows
    for line in raw.splitlines():
        line = line.strip()
        if not line:
            continue
        try:
            obj = json.loads(line)
        except Exception:
            continue
        if isinstance(obj, dict):
            rows.append(obj)
    return rows


def _percentile(values: List[float], pct: float) -> Optional[float]:
    if not values:
        return None
    ordered = sorted(values)
    if len(ordered) == 1:
        return round(float(ordered[0]), 1)
    rank = max(0, min(len(ordered) - 1, int(round((pct / 100.0) * (len(ordered) - 1)))))
    return round(float(ordered[rank]), 1)


def _safe_mean(values: List[float]) -> Optional[float]:
    return round(sum(values) / len(values), 4) if values else None


def _is_num(v: Any) -> bool:
    return isinstance(v, (int, float)) and not isinstance(v, bool)


def _window_stats(rows: List[Dict[str, Any]]) -> Dict[str, Any]:
    n = len(rows)
    if n == 0:
        return {"n": 0}
    statuses: Dict[str, int] = {}
    severities: Dict[str, int] = {}
    actions: Dict[str, int] = {}
    lats: List[float] = []
    drift = retrain = 0
    for r in rows:
        s = str(r.get("status", "?"))
        statuses[s] = statuses.get(s, 0) + 1
        sev = str(r.get("severity", "none"))
        severities[sev] = severities.get(sev, 0) + 1
        act = str(r.get("recommendation", "none"))
        actions[act] = actions.get(act, 0) + 1
        if bool(r.get("drift")):
            drift += 1
        if act == "retrain":
            retrain += 1
        metrics = r.get("metrics") or {}
        if isinstance(metrics, dict) and _is_num(metrics.get("latency_ms")):
            lats.append(float(metrics["latency_ms"]))

    def _rate(c: int) -> float:
        return round(c / n, 4)

    return {
        "n": n,
        "status_distribution": statuses,
        "severity_distribution": severities,
        "action_distribution": actions,
        "drift_rate": _rate(drift),
        "retrain_rate": _rate(retrain),
        "severe_rate": _rate(severities.get("severe", 0)),
        "mean_latency_ms": _safe_mean(lats),
        "p95_latency_ms": _percentile(lats, 95),
    }


def _delta(base: Dict[str, Any], recent: Dict[str, Any], key: str) -> Optional[float]:
    a, b = base.get(key), recent.get(key)
    if isinstance(a, (int, float)) and isinstance(b, (int, float)):
        return round(float(b) - float(a), 4)
    return None


def _meta_drift(rows: List[Dict[str, Any]]) -> Dict[str, Any]:
    """Compare an earlier baseline window of monitoring traffic with the recent one."""
    if len(rows) < 6:
        return {"available": False, "reason": "need >=6 events to split baseline/recent windows"}
    half = len(rows) // 2
    base = _window_stats(rows[:half])
    recent = _window_stats(rows[half:])
    d_drift = _delta(base, recent, "drift_rate")
    d_severe = _delta(base, recent, "severe_rate")
    d_retrain = _delta(base, recent, "retrain_rate")
    d_lat = _delta(base, recent, "mean_latency_ms")
    flags: List[str] = []
    if (d_drift or 0) > 0.15:
        flags.append("rising_drift_rate")
    if (d_severe or 0) > 0.10:
        flags.append("escalating_severity")
    if (d_retrain or 0) > 0.10:
        flags.append("rising_retrain_recommendations")
    if d_lat is not None and base.get("mean_latency_ms"):
        if d_lat / (base["mean_latency_ms"] or 1.0) > 0.50:
            flags.append("latency_regression")
    return {"available": True, "baseline_window": base, "recent_window": recent,
            "delta_drift_rate": d_drift, "delta_severe_rate": d_severe,
            "delta_retrain_rate": d_retrain, "delta_mean_latency_ms": d_lat,
            "flags": flags, "alert": bool(flags)}


def _recommendations(overall: Dict[str, Any], meta: Dict[str, Any]) -> List[str]:
    recs: List[str] = []
    drift = overall.get("drift_rate") or 0.0
    severe = overall.get("severe_rate") or 0.0
    retrain = overall.get("retrain_rate") or 0.0
    p95 = overall.get("p95_latency_ms")
    flags = meta.get("flags") or []
    if drift > 0.50:
        recs.append("High drift rate ({:.0%}): the current traffic is persistently off the reference; "
                    "consider re-baselining the reference window or triggering the continual-learning loop.".format(drift))
    if severe > 0.20:
        recs.append("Many severe windows ({:.0%}): confirm a real distribution change vs a data-pipeline bug "
                    "(check the root_cause attribution) before retraining.".format(severe))
    if retrain > 0.30:
        recs.append("Frequent retrain recommendations ({:.0%}): either the model is genuinely stale or the "
                    "thresholds are too sensitive (recalibrate alpha/severity on a no-drift control).".format(retrain))
    if _is_num(p95) and p95 > 5000:
        recs.append("p95 monitor latency is {:.0f} ms: cache reference embeddings, reduce mmd_n_permutations, "
                    "or downsample the window.".format(p95))
    if "rising_drift_rate" in flags or "escalating_severity" in flags:
        recs.append("Drift is escalating vs the baseline monitoring window: investigate the top drifted features "
                    "and prepare a labelled slice for shadow-eval.")
    if not recs:
        recs.append("No action needed: monitoring metrics within healthy operating ranges.")
    return recs


def monitoring_report(cfg: AppConfig, log_path: Optional[str] = None, save: bool = True) -> Dict[str, Any]:
    """Compute a production monitoring report from the drift-check request log."""
    path = Path(log_path) if log_path else cfg.serving.request_log_path
    rows = _read_logs(path)
    events = [r for r in rows if r.get("event", _EVENT) == _EVENT]

    if not events:
        logger.info("monitoring: no drift_check events at %s", path)
        result = {
            "status": "no_data", "log_path": str(path), "n_events": 0, "request_volume": 0,
            "overall": {"n": 0}, "drift": {"available": False, "reason": "no events"},
            "recommendations": ["No request logs yet: exercise the agent / API to populate the log."],
            "generated_at": utc_stamp(),
        }
    else:
        overall = _window_stats(events)
        meta = _meta_drift(events)
        result = {
            "status": "ok", "log_path": str(path), "n_events": len(events),
            "request_volume": len(events), "overall": overall, "drift": meta,
            "recommendations": _recommendations(overall, meta), "generated_at": utc_stamp(),
        }

    if save:
        try:
            out = run_dir() / "monitoring"
            out.mkdir(parents=True, exist_ok=True)
            payload = json.dumps(result, indent=2, ensure_ascii=False)
            (out / f"monitor-{utc_stamp()}.json").write_text(payload, encoding="utf-8")
            (out / "latest.json").write_text(payload, encoding="utf-8")
        except Exception as exc:
            logger.warning("monitoring: could not save report: %s", exc)

    logger.info("monitoring: %s events, drift_rate=%.0f%% severe=%.0f%% p95=%s ms, meta_alert=%s",
                result["n_events"], 100 * (result["overall"].get("drift_rate") or 0.0),
                100 * (result["overall"].get("severe_rate") or 0.0),
                result["overall"].get("p95_latency_ms"), result.get("drift", {}).get("alert", False))
    return result


__all__ = ["monitoring_report"]
