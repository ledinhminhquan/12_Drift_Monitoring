"""The drift-monitoring agent — a deterministic FSM over the detector battery.

    detect (D1 routing) -> significance (D2) -> severity (D3)
        -> recommend (D4 sustained+performance gate) -> attribute (D5 root-cause/abstain)
        -> incident summary (rule, or optional LLM brain)

Holds the battery (reference model + embedder), the cached reference window, and a
rolling **drift history** so D4 can require drift to persist over K windows before
recommending a retrain. Runs fully offline (TF-IDF model + hashing embedder + numpy
detectors) and upgrades when the trained transformer + sentence embedder are present.
Every step is timed and traced; the agent **recommends, it never auto-retrains.**
Same input + same models + brain disabled => identical output.
"""

from __future__ import annotations

import time
from collections import deque
from typing import Any, Callable, Dict, List, Optional, Sequence

from ..config import AppConfig, ensure_dirs
from ..logging_utils import JsonlLogger, get_logger
from . import tools
from .llm_orchestrator import LLMBrain, rule_incident
from .state import JobState, JobStatus, ToolTrace

logger = get_logger(__name__)


class DriftMonitorAgent:
    def __init__(self, cfg: Optional[AppConfig] = None, *, load_model: bool = True,
                 battery=None, reference=None):
        self.cfg = cfg or AppConfig()
        if battery is None:
            from ..drift.detectors import DriftBattery
            battery = DriftBattery(self.cfg, load_model=load_model)
        self.battery = battery
        if reference is None:
            reference = self._load_or_build_reference()
        self.reference = reference
        self.brain = LLMBrain(self.cfg.agent)
        self._history: deque = deque(maxlen=64)   # rolling drift booleans
        ensure_dirs()
        self._log = JsonlLogger(self.cfg.serving.request_log_path) if self.cfg.serving.log_requests else None

    def _load_or_build_reference(self):
        from ..drift.windows import ReferenceWindow, build_reference_window
        ref = ReferenceWindow.load()
        if ref is not None and ref.texts:
            return ref
        from ..data.dataset import load_reference_pool
        pool = load_reference_pool(self.cfg)
        return build_reference_window(self.cfg, [it.text for it in pool],
                                      [int(it.label) for it in pool],
                                      model=self.battery.model, embedder=self.battery.embedder)

    def _step(self, job: JobState, name: str, fn: Callable[[], JobState], summary: str = "") -> JobState:
        t0 = time.perf_counter()
        try:
            job = fn()
            ok, err = True, None
        except Exception as exc:
            logger.warning("tool %s failed: %s", name, exc)
            ok, err = False, str(exc)
        job.add_trace(ToolTrace(tool=name, ok=ok, latency_ms=round((time.perf_counter() - t0) * 1000, 2),
                                summary=summary or name, error=err))
        return job

    def run(self, cur_texts: Sequence[str], cur_labels: Optional[Sequence[int]] = None,
            *, window_id: str = "w", save: bool = True) -> JobState:
        job = JobState(window_id=window_id)
        if not cur_texts:
            job.status = JobStatus.FAILED
            return job
        t0 = time.perf_counter()
        job = self._step(job, "detect", lambda: tools.tool_detect(
            job, self.cfg, battery=self.battery, ref=self.reference,
            cur_texts=cur_texts, cur_labels=cur_labels), summary="battery + routing (D1)")
        job = self._step(job, "significance", lambda: tools.tool_significance(job, self.cfg),
                         summary="significance gate (D2)")
        job = self._step(job, "severity", lambda: tools.tool_severity(job, self.cfg),
                         summary="severity routing (D3)")
        # record this window's drift in history BEFORE the sustained check (D4 reads last K incl. current)
        if job.status != JobStatus.INSUFFICIENT_DATA and not job.report.get("insufficient_data"):
            self._history.append(bool(job.drift_detected))
        job = self._step(job, "recommend", lambda: tools.tool_recommend(
            job, self.cfg, drift_history=list(self._history)), summary="retrain gate (D4)")
        job = self._step(job, "attribute", lambda: tools.tool_attribute(job, self.cfg),
                         summary="root cause + abstain (D5)")

        # incident summary (rule default; optional LLM brain narrates only)
        verdict = job.to_dict()
        if self.brain.available():
            job.incident = self.brain.summarize(verdict)
            job.metrics["brain_used"] = True
        else:
            job.incident = rule_incident(verdict)
        job.metrics["latency_ms"] = round((time.perf_counter() - t0) * 1000, 1)

        if save and self._log is not None:
            try:
                self._log.log("drift_check", window_id=job.window_id, status=job.status.value,
                              drift=job.drift_detected, severity=job.severity,
                              recommendation=job.recommendation, root_cause=job.root_cause,
                              n_current=job.n_current, metrics=job.metrics)
            except Exception:
                pass
        return job

    def run_stream(self, windows: Sequence[Dict[str, Any]], *, save: bool = False) -> List[Dict[str, Any]]:
        """Process a sequence of windows (each {texts, labels?}); returns the verdicts."""
        out: List[Dict[str, Any]] = []
        for i, w in enumerate(windows):
            job = self.run(w.get("texts", []), w.get("labels"), window_id=f"w{i:03d}", save=save)
            out.append(job.to_dict())
        return out

    def reset_history(self) -> None:
        self._history.clear()


_AGENT: Optional[DriftMonitorAgent] = None


def get_agent(cfg: Optional[AppConfig] = None, **kwargs) -> DriftMonitorAgent:
    global _AGENT
    if _AGENT is None:
        _AGENT = DriftMonitorAgent(cfg, **kwargs)
    return _AGENT


__all__ = ["DriftMonitorAgent", "get_agent"]
