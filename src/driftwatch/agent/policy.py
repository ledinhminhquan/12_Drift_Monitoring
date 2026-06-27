"""Decision-point logic for the drift-monitoring agent (pure, testable).

Five explicit decision points act on the detector battery's own outputs:
* **D1** detector routing — which detector arms are valid for this window (covariate
  always; prediction always; concept only with labels); abstain if the window/ref is
  too small.
* **D2** drift-significance gate — is there significant drift after multiple-testing
  correction? If not → terminal OK (the primary alarm-fatigue defence).
* **D3** severity routing — none / low / moderate / severe from how many detectors
  fired + effect sizes (MMD distance, PSI, JS), escalated when the prediction arm fires.
* **D4** retrain-recommendation gate — severity × **sustained drift over K windows** ×
  **performance impact** → none / collect_labels / shadow_eval / retrain. Never auto-acts.
* **D5** root-cause attribution + insufficient-data abstain — real drift vs data-pipeline
  bug vs not-enough-data; ranks the drifted features and hypothesises the drift type.

Thresholds come from :class:`AgentConfig` / :class:`DriftConfig` so the policy is
explicit and auditable.
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional

from ..config import AgentConfig, DriftConfig

_SEV_ORDER = {"none": 0, "low": 1, "moderate": 2, "severe": 3}
_SEV_NAME = {v: k for k, v in _SEV_ORDER.items()}


# ── small extractors over the battery report ────────────────────────────────
def _det(report: Dict[str, Any], name: str) -> Dict[str, Any]:
    return (report.get("detectors") or {}).get(name) or {}


def _max_effect(report: Dict[str, Any]) -> float:
    """A normalised 'how big' proxy: max of MMD distance, JS, and any drifted-feature PSI."""
    eff = []
    emb = _det(report, "embedding")
    if emb.get("drift"):
        eff.append(float(emb.get("distance") or 0.0))
    pred = _det(report, "prediction")
    if pred.get("drift"):
        eff.append(float(pred.get("js_distance") or 0.0))
    feat = _det(report, "feature")
    for name in feat.get("drifted_features", []):
        psi = ((feat.get("per_feature") or {}).get(name) or {}).get("psi")
        if isinstance(psi, (int, float)):
            eff.append(min(1.0, float(psi)))
    return max(eff) if eff else 0.0


# ── D1 ───────────────────────────────────────────────────────────────────────
def route_detectors(report: Dict[str, Any], cfg: DriftConfig) -> Dict[str, Any]:
    """D1 — which arms ran / are valid; flag insufficient data."""
    if not report.get("available") or report.get("insufficient_data"):
        return {"branch": "insufficient_data", "active": [], "insufficient": True}
    active = list((report.get("detectors") or {}).keys())
    arms = {
        "covariate": any(a in active for a in ("feature", "embedding", "c2st")),
        "prediction": "prediction" in active,
        "concept": "concept" in active,
    }
    return {"branch": "routed", "active": active, "arms": arms, "insufficient": False}


# ── D2 ───────────────────────────────────────────────────────────────────────
def significance_gate(report: Dict[str, Any], cfg: AgentConfig) -> Dict[str, Any]:
    """D2 — significant drift after correction? (battery already corrects feature p-values)."""
    fired = report.get("fired") or []
    n_fired = len(fired)
    significant = bool(report.get("is_drift"))
    return {"branch": "drift" if significant else "ok", "significant": significant,
            "n_fired": n_fired, "fired": fired,
            "frac_features": float(report.get("frac_features_drifted") or 0.0)}


# ── D3 ───────────────────────────────────────────────────────────────────────
def severity_routing(report: Dict[str, Any], gate: Dict[str, Any],
                     dcfg: DriftConfig) -> Dict[str, Any]:
    """D3 — none / low / moderate / severe from breadth + effect size."""
    if not gate.get("significant"):
        return {"branch": "none", "severity": "none"}
    n_fired = gate["n_fired"]
    frac = gate["frac_features"]
    eff = _max_effect(report)
    emb_fired = bool(_det(report, "embedding").get("drift"))
    pred_fired = bool(_det(report, "prediction").get("drift"))

    if emb_fired and (frac >= 0.3 or eff >= 0.2):
        sev = "severe"
    elif n_fired >= 2 or frac >= 0.1 or eff >= 0.1:
        sev = "moderate"
    else:
        sev = "low"
    # escalator: output drift (prediction arm) means the model's behaviour moved, not
    # just its inputs -> bump one level.
    if pred_fired:
        sev = _SEV_NAME[min(3, _SEV_ORDER[sev] + 1)]
    return {"branch": sev, "severity": sev, "max_effect": round(eff, 4),
            "n_fired": n_fired, "frac_features": frac}


# ── D4 ───────────────────────────────────────────────────────────────────────
def _perf_breach(report: Dict[str, Any], dcfg: DriftConfig, acfg: AgentConfig) -> bool:
    c = _det(report, "concept")
    if not c.get("available"):
        return False
    if c.get("performance_severity") == "alert":
        return True
    d = c.get("delta_macro_f1")
    return bool(isinstance(d, (int, float)) and d <= -acfg.retrain_on_perf_drop)


def retrain_gate(report: Dict[str, Any], severity: str, drift_history: List[bool],
                 dcfg: DriftConfig, acfg: AgentConfig) -> Dict[str, Any]:
    """D4 — recommend an action; require sustained drift over K windows for retrain."""
    hist = list(drift_history or [])
    k = max(1, acfg.sustained_windows)
    recent = hist[-k:]
    need = (2 * k + 2) // 3  # ceil(K*2/3)
    sustained = sum(1 for x in recent if x) >= need and len(recent) >= k
    perf_breach = _perf_breach(report, dcfg, acfg)

    if perf_breach:
        rec = "retrain"
    elif severity == "severe":
        rec = "retrain" if sustained else "shadow_eval"
    elif severity == "moderate":
        rec = "shadow_eval" if sustained else "collect_labels"
    elif severity == "low":
        rec = "collect_labels" if sustained else "none"
    else:
        rec = "none"
    return {"branch": rec, "recommendation": rec, "sustained": bool(sustained),
            "perf_breach": bool(perf_breach), "k": k}


# ── D5 ───────────────────────────────────────────────────────────────────────
def root_cause(report: Dict[str, Any], gate: Dict[str, Any], acfg: AgentConfig) -> Dict[str, Any]:
    """D5 — insufficient-data abstain, then real-drift vs data-bug attribution + drift type."""
    if not report.get("available") or report.get("insufficient_data"):
        return {"branch": "insufficient_data", "root_cause": "insufficient_data",
                "drift_type": "", "top_features": [], "confidence": 0.3}

    feat = _det(report, "feature")
    emb = _det(report, "embedding")
    pred = _det(report, "prediction")
    concept = _det(report, "concept")
    fired = gate.get("fired") or []

    drifted_feats = feat.get("drifted_features", [])
    # data-bug heuristic: only the feature arm fired, on a single feature, with a
    # degenerate (extreme-PSI) distribution -> likely a pipeline/extraction bug, not real drift.
    cause = "real_drift"
    if fired == ["feature"] and len(drifted_feats) == 1:
        psi = ((feat.get("per_feature") or {}).get(drifted_feats[0]) or {}).get("psi", 0.0)
        if isinstance(psi, (int, float)) and psi >= 1.0:
            cause = "data_bug"

    # drift-type hypothesis
    concept_fired = bool(concept.get("drift"))
    label_drift = bool(pred.get("label_drift"))
    covariate_fired = bool(emb.get("drift")) or bool(feat.get("drift"))
    if concept_fired and not covariate_fired:
        dtype = "concept"
    elif label_drift and not (emb.get("drift")):
        dtype = "prior_shift"
    elif emb.get("drift"):
        dtype = "covariate_semantic"
    elif feat.get("drift"):
        dtype = "covariate_lexical"
    elif concept_fired:
        dtype = "concept"
    else:
        dtype = "none"

    conf = min(1.0, 0.5 + 0.15 * len(fired))
    return {"branch": cause, "root_cause": cause, "drift_type": dtype,
            "top_features": list(drifted_feats)[:5], "confidence": round(conf, 3)}


__all__ = ["route_detectors", "significance_gate", "severity_routing",
           "retrain_gate", "root_cause"]
