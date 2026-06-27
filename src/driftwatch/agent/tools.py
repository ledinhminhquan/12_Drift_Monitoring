"""Agent tools — each operates on the JobState and returns it.

Tools wrap the drift battery + the D1–D5 policy. They run against the offline stack
(TF-IDF model + hashing embedder + numpy detectors) so the whole monitor pipeline
runs offline for tests/CI. The orchestrator wraps each call with timing/trace; tools
never raise past it.
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional, Sequence

from ..config import AppConfig
from ..logging_utils import get_logger
from . import policy
from .state import Decision, JobState, JobStatus

logger = get_logger(__name__)


def tool_detect(job: JobState, cfg: AppConfig, *, battery, ref, cur_texts: Sequence[str],
                cur_labels: Optional[Sequence[int]] = None) -> JobState:
    """Run the detector battery + D1 routing."""
    report = battery.run(ref, cur_texts, cur_labels)
    job.report = report
    job.n_current = report.get("n_current", len(cur_texts))
    job.labels_available = bool(report.get("labels_available"))
    job.model_versions["reference_model"] = report.get("model_version", "?")
    job.model_versions["embedder"] = report.get("embedder", "?")
    route = policy.route_detectors(report, cfg.drift)
    job.active_detectors = route.get("active", [])
    job.add_decision(Decision("D1", "detector_routing", route["branch"],
                              detail=f"active={job.active_detectors}, n={job.n_current}"))
    return job


def tool_significance(job: JobState, cfg: AppConfig) -> JobState:
    """D2 — drift-significance gate."""
    gate = policy.significance_gate(job.report, cfg.agent)
    job._gate = gate  # type: ignore[attr-defined]
    job.drift_detected = gate["significant"]
    job.add_decision(Decision("D2", "significance_gate", gate["branch"], score=gate["n_fired"],
                              detail=f"fired={gate['fired']}, frac_feat={gate['frac_features']:.2f}"))
    return job


def tool_severity(job: JobState, cfg: AppConfig) -> JobState:
    """D3 — severity routing."""
    gate = getattr(job, "_gate", {"significant": job.drift_detected, "n_fired": job.report.get("n_fired", 0),
                                  "frac_features": job.report.get("frac_features_drifted", 0.0),
                                  "fired": job.report.get("fired", [])})
    sev = policy.severity_routing(job.report, gate, cfg.drift)
    job.severity = sev["severity"]
    job.add_decision(Decision("D3", "severity_routing", sev["branch"], score=sev.get("max_effect"),
                              detail=f"severity={job.severity}, max_effect={sev.get('max_effect')}"))
    return job


def tool_recommend(job: JobState, cfg: AppConfig, *, drift_history: List[bool]) -> JobState:
    """D4 — retrain-recommendation gate (sustained + performance impact)."""
    rec = policy.retrain_gate(job.report, job.severity, drift_history, cfg.drift, cfg.agent)
    job.recommendation = rec["recommendation"]
    job.sustained = rec["sustained"]
    job.perf_breach = rec["perf_breach"]
    job.add_decision(Decision("D4", "retrain_gate", rec["branch"],
                              detail=f"action={job.recommendation}, sustained={job.sustained}, "
                                     f"perf_breach={job.perf_breach}"))
    return job


def tool_attribute(job: JobState, cfg: AppConfig) -> JobState:
    """D5 — root-cause attribution + insufficient-data abstain + finalize."""
    gate = getattr(job, "_gate", {"fired": job.report.get("fired", [])})
    rc = policy.root_cause(job.report, gate, cfg.agent)
    job.root_cause = rc["root_cause"]
    job.drift_type_hypothesis = rc["drift_type"]
    job.top_features = rc["top_features"]
    job.confidence = rc["confidence"]
    job.add_decision(Decision("D5", "root_cause", rc["branch"], score=rc["confidence"],
                              detail=f"cause={job.root_cause}, type={job.drift_type_hypothesis}, "
                                     f"top={job.top_features}"))
    # finalize status
    if rc["root_cause"] == "insufficient_data":
        job.status = JobStatus.INSUFFICIENT_DATA
        job.drift_detected = False
    elif job.drift_detected:
        job.status = JobStatus.DRIFT
    else:
        job.status = JobStatus.OK
    return job


__all__ = ["tool_detect", "tool_significance", "tool_severity", "tool_recommend", "tool_attribute"]
