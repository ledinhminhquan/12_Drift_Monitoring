"""Shared state types for the drift-monitoring agent.

The agent is a deterministic finite-state machine; ``JobState`` is its context
object for one monitoring window: the inputs, the drift report from the battery, and
a full audit trail (``Decision`` records for D1–D5 + ``ToolTrace`` per tool call).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Dict, List, Optional


class JobStatus(str, Enum):
    PENDING = "pending"
    OK = "ok"                       # no significant drift
    DRIFT = "drift"                 # drift detected, incident emitted
    INSUFFICIENT_DATA = "insufficient_data"   # abstained: too little data to judge
    FAILED = "failed"


# severity / recommendation / root-cause vocabularies
SEVERITY = ("none", "low", "moderate", "severe")
RECOMMENDATIONS = ("none", "collect_labels", "shadow_eval", "retrain")
ROOT_CAUSES = ("insufficient_data", "data_bug", "real_drift")


@dataclass
class ToolTrace:
    tool: str
    ok: bool
    latency_ms: float
    summary: str = ""
    error: Optional[str] = None

    def to_dict(self) -> Dict[str, Any]:
        return {"tool": self.tool, "ok": self.ok, "latency_ms": self.latency_ms,
                "summary": self.summary, "error": self.error}


@dataclass
class Decision:
    id: str               # D1..D5
    name: str
    branch: str
    score: Optional[float] = None
    detail: str = ""
    llm_used: bool = False

    def to_dict(self) -> Dict[str, Any]:
        return {"id": self.id, "name": self.name, "branch": self.branch,
                "score": self.score, "detail": self.detail, "llm_used": self.llm_used}


@dataclass
class JobState:
    # ---- inputs --------------------------------------------------------------
    window_id: str = "w0"
    n_current: int = 0
    labels_available: bool = False
    # ---- detector report -----------------------------------------------------
    report: Dict[str, Any] = field(default_factory=dict)   # the DriftBattery output
    active_detectors: List[str] = field(default_factory=list)
    # ---- derived decisions ---------------------------------------------------
    status: JobStatus = JobStatus.PENDING
    drift_detected: bool = False
    severity: str = "none"
    recommendation: str = "none"
    root_cause: str = "real_drift"
    drift_type_hypothesis: str = ""
    top_features: List[str] = field(default_factory=list)
    sustained: bool = False
    perf_breach: bool = False
    # ---- outputs -------------------------------------------------------------
    incident: str = ""
    confidence: Optional[float] = None
    # ---- audit ---------------------------------------------------------------
    decisions: List[Decision] = field(default_factory=list)
    trace: List[ToolTrace] = field(default_factory=list)
    metrics: Dict[str, Any] = field(default_factory=dict)
    model_versions: Dict[str, str] = field(default_factory=dict)

    def add_trace(self, t: ToolTrace) -> None:
        self.trace.append(t)

    def add_decision(self, d: Decision) -> None:
        self.decisions.append(d)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "window_id": self.window_id, "n_current": self.n_current,
            "labels_available": self.labels_available, "status": self.status.value,
            "drift_detected": self.drift_detected, "severity": self.severity,
            "recommendation": self.recommendation, "root_cause": self.root_cause,
            "drift_type_hypothesis": self.drift_type_hypothesis, "top_features": self.top_features,
            "sustained": self.sustained, "perf_breach": self.perf_breach,
            "incident": self.incident, "confidence": self.confidence,
            "active_detectors": self.active_detectors,
            "report": self.report,
            "decisions": [d.to_dict() for d in self.decisions],
            "trace": [t.to_dict() for t in self.trace],
            "metrics": self.metrics, "model_versions": self.model_versions,
        }


__all__ = ["JobStatus", "SEVERITY", "RECOMMENDATIONS", "ROOT_CAUSES",
           "ToolTrace", "Decision", "JobState"]
